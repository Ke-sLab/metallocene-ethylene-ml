"""Persistent, bounded, single-node SQLite job queue for screening tasks.

Web and worker are separate OS processes; multiple WSGI threads share the same DB.
This is not an internet-facing identity provider: callers must possess the random
per-job token. Put the HTTP service behind HTTPS and an access-control gateway.
"""
import hashlib
import contextlib
import hmac
import json
import os
from pathlib import Path
import sqlite3
import time
import uuid
from threading import Lock
from config import JOB_DIR,PROJECT_ROOT

DB_PATH = Path(os.getenv('JOB_DB_PATH', str(JOB_DIR / 'jobs.sqlite3')))
if not DB_PATH.is_absolute():
    DB_PATH = PROJECT_ROOT / DB_PATH
MAX_PENDING = max(1, int(os.getenv('MAX_PENDING_JOBS', '30')))
RETENTION_SECONDS = max(1, int(os.getenv('JOB_RETENTION_HOURS', '48'))) * 3600
_init_done = False
_init_lock = Lock()


def _connect():
    global _init_done
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(DB_PATH), timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute('PRAGMA busy_timeout=30000')
    if not _init_done:
        with _init_lock:
            if not _init_done:
                connection.execute('PRAGMA journal_mode=WAL')
                connection.execute('''CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, token_hash TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('queued','running','completed','failed')),
                    payload TEXT NOT NULL, result TEXT, error TEXT,
                    created REAL NOT NULL, started REAL, finished REAL
                )''')
                connection.execute('CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs(status, created)')
                connection.commit()
                _init_done = True
    return connection


@contextlib.contextmanager
def _db():
    conn = _connect()
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _hash(token):
    return hashlib.sha256(token.encode('ascii')).hexdigest()


def enqueue(payload):
    job_id = uuid.uuid4().hex
    token = uuid.uuid4().hex + uuid.uuid4().hex
    payload_json = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    if len(payload_json.encode('utf-8')) > 64 * 1024:
        raise ValueError('Condition-space request is too large (64 KiB maximum).')
    with _db() as conn:
        conn.execute('BEGIN IMMEDIATE')
        active = conn.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]
        if active >= MAX_PENDING:
            raise OverflowError(f'Screening queue full ({MAX_PENDING} active/queued jobs). Please retry later.')
        conn.execute('INSERT INTO jobs(id,token_hash,status,payload,created) VALUES (?,?,?,?,?)',
                     (job_id, _hash(token), 'queued', payload_json, time.time()))
    return job_id, token


def _lookup_authorized(conn, job_id, token):
    if not isinstance(job_id, str) or len(job_id) != 32 or any(c not in '0123456789abcdef' for c in job_id):
        return None
    if not isinstance(token, str) or len(token) != 64 or any(c not in '0123456789abcdef' for c in token):
        return None
    row = conn.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
    if row is None or not hmac.compare_digest(row['token_hash'], _hash(token)):
        return None
    return row


def status_for_user(job_id, token):
    with _db() as conn:
        row = _lookup_authorized(conn, job_id, token)
        if row is None:
            return None
        answer = {'job_id': job_id, 'status': row['status'], 'error': row['error'],
                  'created': row['created'], 'started': row['started'], 'finished': row['finished']}
        if row['status'] == 'queued':
            answer['queue_position'] = conn.execute("SELECT COUNT(*) FROM jobs WHERE status='queued' AND created<=?", (row['created'],)).fetchone()[0]
        if row['status'] == 'completed':
            result = json.loads(row['result'])
            result_id = result.get('result_id')
            if result_id:
                result['download_url'] = f'/api/download/condition_explore/{result_id}?job={job_id}&token={token}'
            answer['result'] = result
        return answer


def authorize_download(job_id, token, result_id):
    with _db() as conn:
        row = _lookup_authorized(conn, job_id, token)
        if row is None or row['status'] != 'completed' or not row['result']:
            return False
        try:
            return hmac.compare_digest(str(json.loads(row['result']).get('result_id', '')), str(result_id))
        except (ValueError, TypeError):
            return False


def claim_next():
    with _db() as conn:
        conn.execute('BEGIN IMMEDIATE')
        row = conn.execute("SELECT id,payload FROM jobs WHERE status='queued' ORDER BY created,id LIMIT 1").fetchone()
        if row is None:
            return None
        updated = conn.execute("UPDATE jobs SET status='running',started=? WHERE id=? AND status='queued'", (time.time(), row['id']))
        if updated.rowcount != 1:
            return None
        return row['id'], json.loads(row['payload'])


def finish(job_id, result=None, error=None):
    status = 'failed' if error is not None else 'completed'
    serialized = json.dumps(result, ensure_ascii=False, allow_nan=False) if result is not None else None
    with _db() as conn:
        conn.execute("UPDATE jobs SET status=?, result=?, error=?, finished=? WHERE id=? AND status='running'",
                     (status, serialized, str(error)[:1200] if error is not None else None, time.time(), job_id))


def fail_orphaned_running():
    """Only call on exclusive worker startup; don't start multiple workers against one DB."""
    with _db() as conn:
        conn.execute("UPDATE jobs SET status='failed',error=?,finished=? WHERE status='running'",
                     ('Worker restarted during calculation; please submit this screening again.', time.time()))


def cleanup_expired():
    expiry = time.time() - RETENTION_SECONDS
    with _db() as conn:
        conn.execute('BEGIN IMMEDIATE')
        rows = conn.execute("SELECT result FROM jobs WHERE status IN ('completed','failed') AND finished < ?", (expiry,)).fetchall()
        conn.execute("DELETE FROM jobs WHERE status IN ('completed','failed') AND finished < ?", (expiry,))
    from .exploration import CONDITION_RESULTS_DIR
    for row in rows:
        if not row['result']:
            continue
        try:
            result_id = json.loads(row['result']).get('result_id', '')
            if len(result_id) == 32 and all(c in '0123456789abcdef' for c in result_id):
                (CONDITION_RESULTS_DIR / f'{result_id}.csv').unlink(missing_ok=True)
        except (ValueError, OSError, TypeError):
            pass
