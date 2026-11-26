"""Unit tests for indexed library access, bounded jobs and ownership tokens."""
import pandas as pd
import pytest
import importlib.util
import sys
import types
from pathlib import Path
if importlib.util.find_spec('flask') is None:
    pkg = types.ModuleType('catalyst_platform')
    pkg.__path__ = [str(Path(__file__).resolve().parents[1] / 'catalyst_platform')]
    sys.modules.setdefault('catalyst_platform', pkg)
from catalyst_platform import data, exploration, jobs


def test_exact_lookup_normalization_and_cache(monkeypatch):
    df = pd.DataFrame({'Structure': ['bh-Cr-Alpha', 'bm-Ti-Beta'], 'value': [4, 5]})
    first, name = data.find_descriptor_row(df, 'BH-CR-ALPHA.xyz')
    assert name == 'bh-Cr-Alpha' and first['value'] == 4
    original = data._structure_lookup
    second, _ = data.find_descriptor_row(df, 'bh-cr-alpha')
    assert second['value'] == 4 and data._structure_lookup is original
    assert len(data.get_exact_scope_row(df, 'bm-Ti-Beta')) == 1
    with pytest.raises(ValueError, match='Duplicate'):
        data.find_descriptor_row(pd.DataFrame({'Structure': ['C.xyz', 'c']}), 'c')


def test_xyz_index_no_glob_on_each_request(tmp_path, monkeypatch):
    xyz = tmp_path / 'XYZ_all'
    xyz.mkdir()
    (xyz / 'MyCat.xyz').write_text('1\ncomment\nTi 0 0 0\n', encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    index_path = tmp_path / 'xyz_library_parsed.csv'
    pd.DataFrame({'Filename': ['MyCat.xyz']}).to_csv(index_path, index=False)
    monkeypatch.setattr(data, 'XYZ_FOLDER', str(xyz))
    monkeypatch.setattr(data, 'XYZ_INDEX_PATH', index_path)
    monkeypatch.setattr(data, '_xyz_path_lookup', None)
    name, content = data.read_xyz_file('mycat')
    assert name == 'MyCat.xyz' and 'Ti' in content
    # A second read must use the index, not scan the filesystem.
    monkeypatch.setattr(data.Path, 'glob', lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError('glob called')))
    assert data.read_xyz_file('MYCAT.xyz')[0] == 'MyCat.xyz'


def test_bounded_sqlite_queue_and_result_owner(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, 'DB_PATH', tmp_path / 'queue.sqlite3')
    monkeypatch.setattr(jobs, '_init_done', False)
    monkeypatch.setattr(jobs, 'MAX_PENDING', 2)
    job1, token1 = jobs.enqueue({'condition_specs': {}})
    job2, token2 = jobs.enqueue({'condition_specs': {}})
    with pytest.raises(OverflowError):
        jobs.enqueue({'condition_specs': {}})
    assert jobs.status_for_user(job1, token1)['status'] == 'queued'
    assert jobs.status_for_user(job1, token2) is None
    claimed_id, payload = jobs.claim_next()
    assert claimed_id == job1 and payload == {'condition_specs': {}}
    assert jobs.status_for_user(job1, token1)['status'] == 'running'
    result_id = '1' * 32
    jobs.finish(job1, result={'ok': True, 'result_id': result_id, 'top_rows': []})
    status = jobs.status_for_user(job1, token1)
    assert status['status'] == 'completed'
    assert 'job=' + job1 in status['result']['download_url']
    assert jobs.authorize_download(job1, token1, result_id)
    assert not jobs.authorize_download(job1, token2, result_id)
    assert not jobs.authorize_download(job1, token1, '2' * 32)
    assert jobs.claim_next()[0] == job2
    jobs.finish(job2, error='expected failure')
    assert jobs.status_for_user(job2, token2)['status'] == 'failed'


def test_worker_lock_exclusive(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, 'DB_PATH', tmp_path / 'queue.sqlite3')
    # worker_lock imports DB_PATH at module import; replace that local reference.
    from catalyst_platform import worker_lock
    monkeypatch.setattr(worker_lock, 'DB_PATH', jobs.DB_PATH)
    with worker_lock.exclusive_worker_lock():
        with pytest.raises(RuntimeError, match='already running'):
            with worker_lock.exclusive_worker_lock():
                pass
