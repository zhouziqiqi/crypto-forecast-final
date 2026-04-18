from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

BASE_DIR = Path(__file__).resolve().parent.parent
RUNTIME_DIR = BASE_DIR / 'runtime'
UPLOADS_DIR = BASE_DIR / 'uploads'
DB_PATH = RUNTIME_DIR / 'app.db'

RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    return utc_now().replace(microsecond=0).isoformat()


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    email TEXT UNIQUE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    token TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE IF NOT EXISTS uploaded_datasets (
    dataset_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    saved_path TEXT NOT NULL,
    symbol_hint TEXT,
    row_count INTEGER NOT NULL,
    start_date TEXT,
    end_date TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE IF NOT EXISTS prediction_runs (
    run_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    source_type TEXT NOT NULL,
    symbol TEXT,
    dataset_id TEXT,
    provider TEXT,
    model TEXT NOT NULL,
    lookback_days INTEGER,
    sequence_length INTEGER,
    created_at TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(user_id),
    FOREIGN KEY (dataset_id) REFERENCES uploaded_datasets(dataset_id)
);
"""


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(SCHEMA)


init_db()


def create_user(*, username: str, email: str | None, password_hash: str) -> dict[str, Any]:
    user_id = uuid.uuid4().hex[:16]
    created_at = utc_now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO users (user_id, username, email, password_hash, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (user_id, username, email, password_hash, created_at),
        )
    return {
        'user_id': user_id,
        'username': username,
        'email': email,
        'created_at': created_at,
    }



def get_user_by_username(username: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
    return dict(row) if row else None



def get_user_by_id(user_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute('SELECT * FROM users WHERE user_id = ?', (user_id,)).fetchone()
    return dict(row) if row else None



def create_session(*, user_id: str, token: str, days_valid: int = 7) -> dict[str, Any]:
    created_at = utc_now()
    expires_at = created_at + timedelta(days=days_valid)
    with get_conn() as conn:
        conn.execute(
            'INSERT INTO sessions (token, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)',
            (token, user_id, expires_at.replace(microsecond=0).isoformat(), created_at.replace(microsecond=0).isoformat()),
        )
    return {
        'token': token,
        'user_id': user_id,
        'expires_at': expires_at.replace(microsecond=0).isoformat(),
    }



def get_session(token: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute('SELECT * FROM sessions WHERE token = ?', (token,)).fetchone()
    if not row:
        return None
    record = dict(row)
    if datetime.fromisoformat(record['expires_at']) <= utc_now():
        delete_session(token)
        return None
    return record



def delete_session(token: str) -> None:
    with get_conn() as conn:
        conn.execute('DELETE FROM sessions WHERE token = ?', (token,))



def save_uploaded_dataset(
    *,
    user_id: str,
    original_filename: str,
    saved_path: Path,
    row_count: int,
    start_date: str | None,
    end_date: str | None,
    symbol_hint: str | None,
) -> dict[str, Any]:
    dataset_id = uuid.uuid4().hex[:12]
    created_at = utc_now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO uploaded_datasets(dataset_id, user_id, original_filename, saved_path, symbol_hint, row_count, start_date, end_date, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_id,
                user_id,
                original_filename,
                str(saved_path),
                symbol_hint,
                row_count,
                start_date,
                end_date,
                created_at,
            ),
        )
    return {
        'dataset_id': dataset_id,
        'user_id': user_id,
        'original_filename': original_filename,
        'saved_path': str(saved_path),
        'symbol_hint': symbol_hint,
        'row_count': row_count,
        'start_date': start_date,
        'end_date': end_date,
        'created_at': created_at,
    }



def get_uploaded_dataset(dataset_id: str, user_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            'SELECT * FROM uploaded_datasets WHERE dataset_id = ? AND user_id = ?',
            (dataset_id, user_id),
        ).fetchone()
    return dict(row) if row else None



def list_uploaded_datasets(user_id: str, limit: int = 50) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            'SELECT * FROM uploaded_datasets WHERE user_id = ? ORDER BY created_at DESC LIMIT ?',
            (user_id, limit),
        ).fetchall()
    return [dict(row) for row in rows]



def save_prediction_run(
    *,
    user_id: str,
    source_type: str,
    symbol: str | None,
    dataset_id: str | None,
    provider: str | None,
    model: str,
    lookback_days: int | None,
    sequence_length: int | None,
    payload: dict[str, Any],
) -> str:
    run_id = uuid.uuid4().hex[:12]
    created_at = utc_now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO prediction_runs(run_id, user_id, source_type, symbol, dataset_id, provider, model, lookback_days, sequence_length, created_at, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                user_id,
                source_type,
                symbol,
                dataset_id,
                provider,
                model,
                lookback_days,
                sequence_length,
                created_at,
                json.dumps(payload, ensure_ascii=False),
            ),
        )
    return run_id



def list_prediction_runs(user_id: str, limit: int = 50) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            'SELECT * FROM prediction_runs WHERE user_id = ? ORDER BY created_at DESC LIMIT ?',
            (user_id, limit),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        record = dict(row)
        record['payload'] = json.loads(record.pop('payload_json'))
        out.append(record)
    return out



def get_prediction_run(run_id: str, user_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            'SELECT * FROM prediction_runs WHERE run_id = ? AND user_id = ?',
            (run_id, user_id),
        ).fetchone()
    if not row:
        return None
    record = dict(row)
    record['payload'] = json.loads(record.pop('payload_json'))
    return record
