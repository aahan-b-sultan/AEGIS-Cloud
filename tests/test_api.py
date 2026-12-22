"""Integration tests for the authenticated FastAPI surface."""

from __future__ import annotations

import io

import numpy as np


def _session_headers(auth_headers, session_id: str) -> dict[str, str]:
    headers = dict(auth_headers)
    headers["X-Session-ID"] = session_id
    return headers


def test_health_is_public(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "aegis-rd-v2-3f"
    assert body["dataset_recordings"] == 110
    assert body["dataset_frames"] == 19_854
    assert response.headers.get("x-frame-options") is None
    assert (
        "frame-ancestors 'self' https://huggingface.co"
        in response.headers["content-security-policy"]
    )


def test_login_returns_token_and_me(client, auth_headers):
    response = client.post(
        "/api/v1/auth/token",
        data={"username": "admin", "password": "test-password"},
    )
    assert response.status_code == 200
    assert response.json()["token_type"] == "bearer"

    me = client.get("/api/v1/auth/me", headers=auth_headers)
    assert me.status_code == 200
    assert me.json()["username"] == "admin"


def test_bad_login_is_rejected(client):
    response = client.post(
        "/api/v1/auth/token",
        data={"username": "admin", "password": "wrong"},
    )
    assert response.status_code == 401


def test_protected_endpoints_require_auth(client):
    assert client.get("/api/v1/radar/scan").status_code == 401
    assert client.post("/api/v1/radar/load-scenario/drone").status_code == 401
    assert client.get("/api/v1/radar/history").status_code == 401
    assert client.get("/api/v1/radar/stats").status_code == 401


def test_scan_without_scenario_returns_conflict(client, auth_headers):
    headers = _session_headers(auth_headers, "empty-session")
    response = client.get("/api/v1/radar/scan", headers=headers)
    assert response.status_code == 409


def test_scenario_scan_eval_and_telemetry(client, auth_headers):
    headers = _session_headers(auth_headers, "eval-session")
    loaded = client.post("/api/v1/radar/load-scenario/human", headers=headers)
    assert loaded.status_code == 200
    scenario = loaded.json()
    assert scenario["scenario_class"] == "human"
    assert scenario["frame_count"] >= 90

    enabled = client.post(
        "/api/v1/radar/eval-mode", json={"enabled": True}, headers=headers
    )
    assert enabled.status_code == 200
    assert enabled.json()["eval_mode"] is True

    scan = client.get("/api/v1/radar/scan", headers=headers)
    assert scan.status_code == 200
    body = scan.json()
    assert body["target_class"] in {
        "car",
        "truck",
        "cyclist",
        "human",
        "drone",
        "bird",
        "uncertain",
    }
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["heatmap_data"]) == 11
    assert len(body["heatmap_data"][0]) == 61
    assert set(body["probabilities"]) == {
        "car",
        "truck",
        "cyclist",
        "human",
        "drone",
        "bird",
    }
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-4
    assert body["ground_truth"] == "human"
    assert body["eval_mode"] is True
    assert isinstance(body["is_correct"], bool)
    assert body["telemetry"]["range_m"] > 0
    assert body["inference_ms"] >= 0
    assert body["frame_interval_ms"] == 400


def test_random_scenario_is_blind_outside_eval(client, auth_headers):
    headers = _session_headers(auth_headers, "blind-session")
    response = client.post("/api/v1/radar/load-random", headers=headers)
    assert response.status_code == 200
    assert response.json()["scenario_class"] is None
    assert response.json()["recording_id"]

    session = client.get("/api/v1/radar/session", headers=headers)
    assert session.status_code == 200
    assert session.json()["scenario_class"] is None

    enabled = client.post(
        "/api/v1/radar/eval-mode", json={"enabled": True}, headers=headers
    )
    assert enabled.status_code == 200
    assert enabled.json()["scenario_class"] in {
        "car", "truck", "cyclist", "human", "drone", "bird",
    }

    disabled = client.post(
        "/api/v1/radar/eval-mode", json={"enabled": False}, headers=headers
    )
    assert disabled.status_code == 200
    assert disabled.json()["scenario_class"] is None
    assert (
        client.get("/api/v1/radar/session", headers=headers).json()["scenario_class"]
        is None
    )

    cleared = client.post("/api/v1/radar/session/clear", headers=headers)
    assert cleared.status_code == 200
    assert cleared.json()["active"] is False
    assert client.get("/api/v1/radar/scan", headers=headers).status_code == 409


def test_mixed_flow_streams_labeled_six_class_frames(client, auth_headers):
    headers = _session_headers(auth_headers, "mixed-session")
    response = client.post("/api/v1/radar/load-mixed", headers=headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source"] == "mixed"
    assert body["scenario_class"] == "mixed"
    assert body["frame_count"] >= 300
    assert body["segment_count"] >= 6
    assert body["loop"] is False

    session = client.get("/api/v1/radar/session", headers=headers)
    assert session.status_code == 200
    session_body = session.json()
    assert session_body["active"] is True
    assert session_body["source"] == "mixed"
    assert session_body["segment_count"] == body["segment_count"]

    enabled = client.post(
        "/api/v1/radar/eval-mode", json={"enabled": True}, headers=headers
    )
    assert enabled.status_code == 200
    assert enabled.json()["eval_mode"] is True

    scan = client.get("/api/v1/radar/scan", headers=headers)
    assert scan.status_code == 200, scan.text
    scan_body = scan.json()
    assert scan_body["source"] == "mixed"
    assert scan_body["eval_mode"] is True
    assert scan_body["ground_truth"] in {
        "car",
        "truck",
        "cyclist",
        "human",
        "drone",
        "bird",
    }
    assert isinstance(scan_body["is_correct"], bool)

    from app.services.playback import session_store

    mixed = session_store.get("admin:mixed-session")
    assert mixed is not None
    mixed.cursor = mixed.total_frames
    ended = client.get("/api/v1/radar/scan", headers=headers)
    assert ended.status_code == 409
    assert "Playback complete" in ended.json()["detail"]
    finished = client.get("/api/v1/radar/session", headers=headers).json()
    assert finished["complete"] is True


def test_upload_rejects_invalid_files(client, auth_headers):
    headers = _session_headers(auth_headers, "upload-session")
    wrong_type = client.post(
        "/api/v1/radar/upload",
        files={"file": ("frame.txt", b"hello", "text/plain")},
        headers=headers,
    )
    assert wrong_type.status_code == 400

    bad_shape = client.post(
        "/api/v1/radar/upload",
        files={"file": ("frame.csv", b"1,2,3\n4,5,6\n", "text/csv")},
        headers=headers,
    )
    assert bad_shape.status_code == 422


def test_upload_valid_frame_then_scan(client, auth_headers):
    headers = _session_headers(auth_headers, "valid-upload-session")
    rng = np.random.default_rng(4)
    frame = rng.normal(-110.0, 8.0, size=(11, 61)).astype(np.float32)
    buffer = io.StringIO()
    np.savetxt(buffer, frame, delimiter=",", fmt="%.3f")

    response = client.post(
        "/api/v1/radar/upload",
        files={"file": ("capture.csv", buffer.getvalue().encode(), "text/csv")},
        headers=headers,
    )
    assert response.status_code == 200
    assert response.json()["source"] == "upload"

    scan = client.get("/api/v1/radar/scan", headers=headers)
    assert scan.status_code == 200
    assert len(scan.json()["heatmap_data"]) == 11


def test_history_feedback_report_and_stats(client, auth_headers):
    headers = _session_headers(auth_headers, "audit-session")
    client.post("/api/v1/radar/load-scenario/drone", headers=headers)
    scan = client.get("/api/v1/radar/scan", headers=headers)
    assert scan.status_code == 200
    scan_id = scan.json()["scan_id"]
    assert scan_id is not None

    history = client.get("/api/v1/radar/history?limit=20", headers=headers)
    assert history.status_code == 200
    assert any(item["id"] == scan_id for item in history.json())

    feedback = client.put(
        "/api/v1/radar/feedback",
        json={"scan_id": scan_id, "corrected_label": "car"},
        headers=headers,
    )
    assert feedback.status_code == 200
    assert feedback.json()["corrected_label"] == "car"
    assert feedback.json()["is_threat"] is False

    report = client.get(f"/api/v1/radar/report/{scan_id}", headers=headers)
    assert report.status_code == 200
    assert report.headers["content-type"] == "application/pdf"
    assert report.content.startswith(b"%PDF")
    assert len(report.content) > 10_000

    stats = client.get("/api/v1/radar/stats", headers=headers)
    assert stats.status_code == 200
    stats_body = stats.json()
    assert stats_body["total_scans"] >= 1
    assert set(stats_body["by_class"]) == {
        "car",
        "truck",
        "cyclist",
        "human",
        "drone",
        "bird",
    }
    assert isinstance(stats_body["timeline"], list)


def test_feedback_rejects_unknown_scan_and_label(client, auth_headers):
    headers = _session_headers(auth_headers, "audit-session")
    unknown = client.put(
        "/api/v1/radar/feedback",
        json={"scan_id": 999_999, "corrected_label": "car"},
        headers=headers,
    )
    assert unknown.status_code == 404

    invalid = client.put(
        "/api/v1/radar/feedback",
        json={"scan_id": 1, "corrected_label": "ship"},
        headers=headers,
    )
    assert invalid.status_code == 422


def test_session_and_model_endpoints(client, auth_headers):
    headers = _session_headers(auth_headers, "metadata-session")
    client.post("/api/v1/radar/load-scenario/car", headers=headers)

    session = client.get("/api/v1/radar/session", headers=headers)
    assert session.status_code == 200
    assert session.json()["recording_id"]

    reset = client.post("/api/v1/radar/reset", headers=headers)
    assert reset.status_code == 200
    assert reset.json()["cursor"] == 0

    model = client.get("/api/v1/radar/model", headers=headers)
    assert model.status_code == 200
    assert model.json()["loaded"] is True

    recordings = client.get("/api/v1/radar/recordings", headers=headers)
    assert recordings.status_code == 200
    assert recordings.json()["recordings"] == 110


def test_invalid_session_id_is_rejected(client, auth_headers):
    headers = dict(auth_headers)
    headers["X-Session-ID"] = "bad session id!"
    response = client.get("/api/v1/radar/session", headers=headers)
    assert response.status_code == 400
