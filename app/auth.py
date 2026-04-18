from __future__ import annotations

import hashlib
import hmac
import secrets
from typing import Any

from fastapi import Header, HTTPException, status

from .storage import create_session, delete_session, get_session, get_user_by_id


PBKDF2_ROUNDS = 240_000


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt.encode('utf-8'), PBKDF2_ROUNDS)
    return f'{salt}${digest.hex()}'



def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt, digest_hex = stored_hash.split('$', 1)
    except ValueError:
        return False
    digest = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt.encode('utf-8'), PBKDF2_ROUNDS)
    return hmac.compare_digest(digest.hex(), digest_hex)



def create_login_session(user_id: str) -> dict[str, Any]:
    token = secrets.token_urlsafe(32)
    return create_session(user_id=user_id, token=token)



def get_user_from_token(token: str) -> dict[str, Any] | None:
    session = get_session(token)
    if not session:
        return None
    return get_user_by_id(session['user_id'])



def parse_bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    prefix = 'bearer '
    if authorization.lower().startswith(prefix):
        return authorization[len(prefix):].strip()
    return None



def require_current_user(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    token = parse_bearer_token(authorization)
    user = get_user_from_token(token or '') if token else None
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail='请先登录。')
    return user



def optional_current_user(authorization: str | None = Header(default=None)) -> dict[str, Any] | None:
    token = parse_bearer_token(authorization)
    if not token:
        return None
    return get_user_from_token(token)



def logout_token(authorization: str | None) -> None:
    token = parse_bearer_token(authorization)
    if token:
        delete_session(token)
