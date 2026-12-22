"""Password hashing, JWT creation, and authentication dependencies."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Annotated

import bcrypt
from fastapi import Depends, Header, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.session import get_db
from app.models.user import User

settings = get_settings()

ALGORITHM = "HS256"
oauth2_scheme = OAuth2PasswordBearer(tokenUrl=f"{settings.api_v1_str}/auth/token")


def _password_bytes(password: str) -> bytes:
    return password.encode("utf-8")[:72]


def hash_password(password: str) -> str:
    return bcrypt.hashpw(_password_bytes(password), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    try:
        return bcrypt.checkpw(
            _password_bytes(plain_password), hashed_password.encode("utf-8")
        )
    except (ValueError, TypeError):
        return False


def create_access_token(
    subject: str, expires_delta: timedelta | None = None
) -> str:
    now = datetime.now(timezone.utc)
    expire = now + (
        expires_delta or timedelta(minutes=settings.access_token_expire_minutes)
    )
    payload = {
        "sub": subject,
        "iat": now,
        "exp": expire,
        "iss": "aegis",
    }
    return jwt.encode(payload, settings.resolved_secret_key, algorithm=ALGORITHM)


def decode_access_token(token: str) -> dict:
    return jwt.decode(
        token,
        settings.resolved_secret_key,
        algorithms=[ALGORITHM],
        options={"require_sub": True, "require_exp": True},
    )


def _credentials_error(detail: str = "Could not validate credentials") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
    db: Annotated[Session, Depends(get_db)],
) -> User:
    try:
        payload = decode_access_token(token)
    except JWTError as exc:
        raise _credentials_error() from exc

    username = payload.get("sub")
    if not isinstance(username, str) or not username:
        raise _credentials_error()

    user = db.query(User).filter(User.username == username).first()
    if user is None or not user.is_active:
        raise _credentials_error("User is inactive or does not exist")
    return user


def require_admin(user: Annotated[User, Depends(get_current_user)]) -> User:
    if not user.is_superuser:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator access required",
        )
    return user


_SESSION_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def get_session_key(
    user: Annotated[User, Depends(get_current_user)],
    x_session_id: Annotated[str | None, Header(alias="X-Session-ID")] = None,
) -> str:
    raw = (x_session_id or "default").strip()
    if not _SESSION_RE.fullmatch(raw):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="X-Session-ID must be 1-64 alphanumeric, dot, dash, colon, or underscore characters",
        )
    return f"{user.username}:{raw}"
