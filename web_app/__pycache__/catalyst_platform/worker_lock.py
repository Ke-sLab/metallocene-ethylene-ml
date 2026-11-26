"""Cross-platform exclusive worker lock; reject duplicate workers for one SQLite DB."""
import contextlib
import os
from pathlib import Path
from .jobs import DB_PATH

@contextlib.contextmanager
def exclusive_worker_lock():
    lock_file = Path(str(DB_PATH) + '.worker.lock')
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with lock_file.open('a+b') as handle:
        try:
            if os.name == 'nt':
                import msvcrt
                handle.seek(0)
                if not handle.read(1):
                    handle.write(b'1')
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('Another screening worker is already running with this job database.') from exc
        try:
            yield
        finally:
            if os.name == 'nt':
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
