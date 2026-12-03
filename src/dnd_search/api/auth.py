"""One shared password for the whole app, with a signed session cookie (PLAN.md §7.2).

The password itself is never stored: only its argon2id hash (APP_PASSWORD_HASH). After a correct
password the browser gets a signed, HttpOnly cookie with a random session id. It expires after
SESSION_MAX_AGE_S, and bumping PASSWORD_VERSION logs everyone out.
"""

import logging
import secrets
from typing import Any

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from fastapi import HTTPException, Request
from itsdangerous import BadSignature, URLSafeTimedSerializer

from dnd_search.config import DEV_PASSWORD_HASH, Settings

log = logging.getLogger(__name__)

COOKIE_NAME = "dnd_session"


class Auth:
    def __init__(self, settings: Settings):
        local = settings.env == "local"
        if not settings.auth_enabled and not local:
            raise RuntimeError("AUTH_ENABLED=false is only allowed with ENV=local")
        self.enabled = settings.auth_enabled

        if settings.app_password_hash is not None:
            self.password_hash = settings.app_password_hash.get_secret_value()
        elif local:
            log.warning("APP_PASSWORD_HASH is not set: the login password is 'dev' (ENV=local only)")
            self.password_hash = DEV_PASSWORD_HASH
        elif self.enabled:
            raise RuntimeError("APP_PASSWORD_HASH must be set (make one with `dnd auth hash-password`)")
        else:
            self.password_hash = ""

        if settings.session_secret is not None:
            secret = settings.session_secret.get_secret_value()
        elif local:
            secret = secrets.token_urlsafe(32)  # sessions end when the process restarts
        else:
            raise RuntimeError("SESSION_SECRET must be set (a long random string)")
        self._serializer = URLSafeTimedSerializer(secret, salt="dnd-session")
        self._hasher = PasswordHasher()
        self.max_age = settings.session_max_age_s
        self.version = settings.password_version
        self.secure = settings.cookie_secure if settings.cookie_secure is not None else not local

    def check_password(self, password: str) -> bool:
        try:
            return self._hasher.verify(self.password_hash, password)
        except VerifyMismatchError, VerificationError, InvalidHashError:
            return False

    def new_session_cookie(self) -> str:
        return self._serializer.dumps({"sid": secrets.token_urlsafe(16), "v": self.version})

    def session_id(self, request: Request) -> str | None:
        """The session id from a valid cookie, or None. With auth turned off, every request is 'local'."""
        if not self.enabled:
            return "local"
        raw = request.cookies.get(COOKIE_NAME)
        if not raw:
            return None
        try:
            data: dict[str, Any] = self._serializer.loads(raw, max_age=self.max_age)
        except BadSignature:  # also covers expired cookies (SignatureExpired)
            return None
        if data.get("v") != self.version:
            return None
        sid = data.get("sid")
        return sid if isinstance(sid, str) else None

    def cookie_kwargs(self) -> dict[str, Any]:
        return {
            "key": COOKIE_NAME,
            "max_age": self.max_age,
            "httponly": True,
            "secure": self.secure,
            "samesite": "strict",
            "path": "/",
        }


def require_session(request: Request) -> str:
    """FastAPI dependency for API routes: the session id, or 401."""
    sid = request.app.state.auth.session_id(request)
    if sid is None:
        raise HTTPException(401, "log in first")
    return sid


def hash_password(password: str) -> str:
    return PasswordHasher().hash(password)
