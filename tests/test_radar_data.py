"""Tests for dataset discovery, upload validation, splits, and telemetry."""

from __future__ import annotations

import io

import numpy as np
import pytest

from app.services.radar_data import (
    CLASSES,
    DOPPLER_BINS,
    EXPECTED_SHAPE,
    RANGE_BINS,
    discover_recordings,
    make_split,
    parse_uploaded_csv,
    read_csv_matrix,
    select_recording,
    session_group,
    split_leakage,
    telemetry,
)


@pytest.fixture(scope="module")
def recordings():
    return discover_recordings("data_lake")


def test_dataset_has_expected_recordings_and_frames(recordings):
    assert len(recordings) == 110
    assert sum(rec.frame_count for rec in recordings.values()) == 19_854
    counts = {name: 0 for name in CLASSES}
    for rec in recordings.values():
        counts[rec.class_name] += 1
    assert counts == {
        "car": 27,
        "truck": 18,
        "cyclist": 6,
        "human": 32,
        "drone": 21,
        "bird": 6,
    }


def test_session_group_strips_trailing_letters():
    assert session_group("15-55a") == "15-55"
    assert session_group("15-55m") == "15-55"
    assert session_group("17-09p") == "17-09"
    assert session_group("13-49") == "13-49"
    # Species names must not be truncated to their final letter.
    assert session_group("standrews-harris-hawk") == "standrews-harris-hawk"
    assert session_group("standrews-bald-eagle") == "standrews-bald-eagle"


def test_csv_reader_accepts_native_and_transposed(recordings):
    recording = next(iter(recordings.values()))
    frame = read_csv_matrix(recording.paths[0])
    assert frame.shape == EXPECTED_SHAPE
    assert np.isfinite(frame).all()

    transposed = frame.T
    buffer = io.StringIO()
    np.savetxt(buffer, transposed, delimiter=",", fmt="%.4f")
    parsed = parse_uploaded_csv(buffer.getvalue().encode("utf-8"))
    assert parsed.shape == EXPECTED_SHAPE


def test_upload_validation_rejects_bad_input():
    with pytest.raises(ValueError, match="empty"):
        parse_uploaded_csv(b"")

    with pytest.raises(ValueError, match="UTF-8"):
        parse_uploaded_csv(b"\xff\xfe\x00\x01")

    with pytest.raises(ValueError, match="Expected an 11 x 61"):
        parse_uploaded_csv(b"1,2,3\n4,5,6\n")

    constant = np.full((RANGE_BINS, DOPPLER_BINS), -100.0, dtype=np.float32)
    buffer = io.StringIO()
    np.savetxt(buffer, constant, delimiter=",", fmt="%.2f")
    with pytest.raises(ValueError, match="constant"):
        parse_uploaded_csv(buffer.getvalue().encode("utf-8"))

    out_of_range = np.full((RANGE_BINS, DOPPLER_BINS), 40.0, dtype=np.float32)
    buffer = io.StringIO()
    np.savetxt(buffer, out_of_range, delimiter=",", fmt="%.2f")
    with pytest.raises(ValueError, match="dBm"):
        parse_uploaded_csv(buffer.getvalue().encode("utf-8"))


def test_upload_validation_rejects_oversized_payload():
    with pytest.raises(ValueError, match="limit"):
        parse_uploaded_csv(b"x" * 64, max_bytes=16)


def test_split_is_stratified_and_leakage_free(recordings):
    split = make_split(recordings, val_fraction=0.15, test_fraction=0.15, seed=7)
    leakage = split_leakage(split)
    assert all(not items for items in leakage["recording_overlap"].values())
    assert all(not items for items in leakage["session_group_overlap"].values())
    for part in ("train", "val", "test"):
        assert split["class_counts"][part]["car"] > 0
        assert split["class_counts"][part]["truck"] > 0
        assert split["class_counts"][part]["cyclist"] > 0
        assert split["class_counts"][part]["drone"] > 0
        assert split["class_counts"][part]["human"] > 0
        assert split["class_counts"][part]["bird"] > 0


def test_select_recording_prefers_playable_length(recordings):
    recording = select_recording(recordings, category="drone")
    assert recording.class_name == "drone"
    assert 90 <= recording.frame_count <= 500
    with pytest.raises(ValueError, match="Unknown category"):
        select_recording(recordings, category="ship")


def test_telemetry_has_physical_units():
    frame = np.full(EXPECTED_SHAPE, -120.0, dtype=np.float32)
    frame[3, 40] = -70.0
    values = telemetry(frame)
    assert values["range_bin"] == 3
    assert values["doppler_bin"] == 40
    assert values["range_m"] > 0
    assert values["radial_velocity_kmh"] > 0
    assert values["snr_proxy_db"] > 40
    assert values["total_power_dbm"] > -120

    with pytest.raises(ValueError, match="Expected"):
        telemetry(np.zeros((2, 2), dtype=np.float32))
