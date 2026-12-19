import asyncio
import hashlib
from pathlib import Path
import wave

import numpy as np

from deepft8.dashboard import monitor, monitor_archive, onboard, traffic


def row(epoch=15):
    return dict(epoch=epoch, dial=14074000, x=[dict(text='<K1ABC> VP2MET 73', hz=402, snr=2)],
                w=[[400, .5, '<...> VP2MET 73'], [1200, .4, 'CQ W1ABC FN20']],
                d=[[400, .5, '<...> VP2MET 73']], sha256='a'*64, lag=7,
                trial=dict(extra=[[1201, .4, 'CQ W1ABC FN20'], [800, .3, 'CQ N2XYZ FN31']],
                           levels={}, seconds=.4, removed=1))


def test_resolution_and_evidence():
    trial = monitor.trial
    r = row()
    m = trial.matrix(r)
    assert [h['source'] for h in m] == ['XWDE', 'E', 'WE']
    assert m[0]['alias'] == '<...> VP2MET 73'
    assert r['d'][0][2].startswith('<...>')
    r['x'][0]['hz'] = 405
    assert len(trial.matrix(r)) == 4
    r['x'][0]['hz'] = 402
    r['x'].append(dict(text='<K2ABC> VP2MET 73', hz=401, snr=1))
    assert len(trial.matrix(r)) == 5
    r['x'] = [dict(text='<K1ABC> VP2MET RR73', hz=402, snr=1)]
    assert len(trial.matrix(r)) == 4


def test_isolation_and_archive(tmp_path, monkeypatch):
    trial = monitor.trial
    monkeypatch.setattr(monitor_archive, 'ROOT', tmp_path)
    db = monitor_archive.connect(tmp_path/'results.sqlite3')
    rows = [row(), row(45), dict(row(60), x=None), dict(row(75), trial=None)]
    data = onboard.summarize(rows)
    stats = data['four']
    assert stats['slots'] == 2 and stats['counts'] == [2, 4, 2, 6]
    assert stats['only'] == [0, 0, 0, 2] and stats['repeat'] == [0, 2, 0, 4]
    assert stats['aliases'] == 2 and stats['recovered'] == 2
    assert data['d'] == 4 and data['three']['slots'] == 3
    data.update(started=1, now=100, last=75, dial=14074000)
    monitor_archive.save(db, data)
    monitor_archive.save(db, data)
    assert db.execute('select count(*) from experiments').fetchone() == (3,)
    assert traffic.search('N2XYZ', 0, None)['total'] == 3
    report = trial.report(db, 1)
    assert report['matched'] == 2 and report['longest'] == 1
    assert report['d3_misses'] == 3 and report['d4_misses'] == 0
    assert report['holdout_slots'] == 0 and report['p95'] == 7
    assert report['rescued'] == 3 and report['unconfirmed'] == 1
    db.close()


def test_capture(tmp_path):
    trial = monitor.trial
    pcm = np.arange(180000, dtype='<i2')
    r = dict(row(), sha256=hashlib.sha256(pcm).hexdigest())
    store = trial.Store(tmp_path, limit=2, reserve=1)
    assert store.save(r, pcm, False) == 'dev-15.wav'
    assert trial.Store(tmp_path, limit=2, reserve=1).save(dict(r, epoch=30), pcm, False) is None
    assert store.save(dict(r, epoch=45), pcm, True) == 'holdout-45.wav'
    assert store.save(dict(r, epoch=60), pcm, True) is None
    with wave.open(str(tmp_path/'holdout-45.wav')) as f:
        assert f.getframerate() == 12000 and f.readframes(180000) == pcm.tobytes()
    assert len(list(tmp_path.glob('*.wav'))) == 2
    assert not (tmp_path/'holdout-45.wav').stat().st_mode & 0o077


def test_retry_failure_preserves_pair(monkeypatch):
    monkeypatch.setattr(monitor, 'prepare', lambda _: np.zeros(180000, dtype='<i2'))
    monkeypatch.setattr(monitor.integrity, 'baseline', lambda _, **kwargs: [])
    monkeypatch.setattr(monitor.tracking, 'stable', lambda x, snr: [])
    monkeypatch.setattr(monitor.trial, 'recover', lambda *_: 1/0)
    result = asyncio.run(monitor.pair(15, b'', 14074000))
    assert result['trial'] is None and result['d'] == result['w'] == []


def test_ui():
    html = Path(monitor.__file__).with_name('monitor.html').read_text()
    assert 'D4' in html and 'data.four' in html and 'slot.trial' in html

def test_control_integrity(tmp_path):
    from deepft8.research.d4_session import controls
    import json
    import pytest
    path = tmp_path/'test.jsonl'
    entry = dict(i=0, seed=99120, sha256='a'*64, d=[], extra=[])
    path.write_text(json.dumps(entry)+'\n')
    assert controls(path)['complete'] is False
    path.write_text((json.dumps(entry)+'\n')*2)
    with pytest.raises(ValueError):
        controls(path)


def test_crowded_and_repeat():
    trial = monitor.trial
    r = row(45)
    r['experiment'] = trial.record(r)
    earlier = row()
    earlier['trial']['extra'] = []
    earlier['experiment'] = trial.record(earlier)
    assert 'repeat disagreement' in trial.reasons(r, [earlier])
    assert 'D3 miss' in trial.reasons(r, [])


def test_audit_inputs_exclude_holdout_and_resolved_aliases(tmp_path):
    from deepft8.research.d4_session import audit_case
    r = row()
    item = monitor.trial.record(r)
    item['file'] = 'holdout-15.wav'
    assert audit_case(tmp_path, 15, item) is None
    item['file'] = 'dev-15.wav'
    case = audit_case(tmp_path, 15, item)
    assert case['expected'] == {'<...> VP2MET 73'}
    assert case['misses'] == [[1200, .4, 'CQ W1ABC FN20']]
