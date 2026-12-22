"""Startup bootstrap: directories, data extraction, schema, and demo admin."""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path

from app.core.config import get_settings
from app.core.security import hash_password
from app.db.migrate import ensure_schema
from app.db.session import SessionLocal
from app.models.user import User

logger = logging.getLogger(__name__)
settings = get_settings()


def ensure_data_lake() -> None:
    if settings.data_dir.exists() and any(settings.data_dir.rglob("*.csv")):
        return
    if not settings.data_zip.exists():
        logger.warning(
            "No dataset found at %s and no archive at %s",
            settings.data_dir,
            settings.data_zip,
        )
        return
    logger.info("Extracting dataset archive %s", settings.data_zip)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(settings.data_zip) as archive:
        archive.extractall(settings.data_dir)


def ensure_admin() -> None:
    password = settings.resolved_admin_password
    with SessionLocal() as db:
        user = db.query(User).filter(User.username == settings.admin_username).first()
        if user is None:
            user = User(
                username=settings.admin_username,
                hashed_password=hash_password(password),
                is_active=True,
                is_superuser=True,
            )
            db.add(user)
            db.commit()
            logger.info("Created administrator '%s'", settings.admin_username)
            if settings.show_demo_credentials and not settings.is_production:
                logger.info(
                    "Local demo credentials: %s / %s",
                    settings.admin_username,
                    password,
                )
        elif settings.reset_admin_password:
            user.hashed_password = hash_password(password)
            user.is_active = True
            user.is_superuser = True
            db.commit()
            logger.info("Reset administrator password for '%s'", settings.admin_username)
        else:
            logger.info(
                "Administrator '%s' already exists; set "
                "AEGIS_RESET_ADMIN_PASSWORD=true to reset the password",
                settings.admin_username,
            )


def bootstrap() -> None:
    settings.ensure_directories()
    ensure_data_lake()
    ensure_schema()
    ensure_admin()


def dataset_path() -> Path:
    return settings.data_dir
