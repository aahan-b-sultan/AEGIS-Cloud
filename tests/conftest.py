"""Shared pytest fixtures.

Environment variables are configured before the application package is
imported so the test run uses an isolated SQLite database and deterministic
CPU inference.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_RUNTIME = Path(tempfile.mkdtemp(prefix="aegis-tests-"))
TEST_DB = TEST_RUNTIME / "aegis-test.db"

os.environ.update(
    {
        "AEGIS_ENVIRONMENT": "development",
        "AEGIS_SECRET_KEY": "test-secret-key-not-for-production",
        "AEGIS_ADMIN_USERNAME": "admin",
        "AEGIS_ADMIN_PASSWORD": "test-password",
        "AEGIS_SHOW_DEMO_CREDENTIALS": "false",
        "AEGIS_DATA_DIR": str(PROJECT_ROOT / "data_lake"),
        "AEGIS_DB_PATH": str(TEST_DB),
        "AEGIS_RUNTIME_DIR": str(TEST_RUNTIME),
        "AEGIS_MODEL_PROVIDER": "cpu",
        "AEGIS_LOG_INTERVAL_SECONDS": "0",
    }
)
TEST_DB.parent.mkdir(parents=True, exist_ok=True)

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def auth_headers(client):
    response = client.post(
        "/api/v1/auth/token",
        data={"username": "admin", "password": "test-password"},
    )
    assert response.status_code == 200, response.text
    token = response.json()["access_token"]
    return {
        "Authorization": f"Bearer {token}",
        "X-Session-ID": "pytest-session",
    }
