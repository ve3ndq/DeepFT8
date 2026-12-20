import asyncio
import json
from pathlib import Path

import pytest

from deepft8.dashboard import monitor, trial
from deepft8.decoder import bench, integrity, tracking
from deepft8.research import controls


def test_verified_matrix_not_superset():
    row = dict(x=[], w=[], d=[[400, .5, 'CQ K1ABC FN42']],
               trial=dict(version='D4.1', verified=[], extra=[[600, .4, 'CQ W1ABC EM20']], levels={}))
    assert [h['source'] for h in trial.matrix(row)] == ['D', 'E']
    html = Path(monitor.__file__).with_name('monitor.html').read_text()
    assert 'D6.3' in html and 'h.version' in html and 'D5' in html


def test_live_rejects_known_false_but_keeps_d3(monkeypatch):
    path = Path('data/d4-sprint-controls.jsonl')
    if not path.exists():
        pytest.skip('private controls')
    row = json.loads(path.read_text().splitlines()[151])
    x = controls.scramble(bench.prepare(row['path']), row['seed'])
    monkeypatch.setattr(monitor, 'prepare', lambda _: x)
    monkeypatch.setattr(tracking, 'stable', lambda x, snr: [])
    pair = asyncio.run(monitor.pair(15, b'', 14074000))
    assert pair['d'] == row['d']
    assert pair['trial']['version'] == 'D6.3'
    assert pair['trial']['verified'] == pair['trial']['extra'] == []


def test_shared_pass_matches_standalone():
    path = Path('vendor/ft8_lib/test/wav/20m_busy/test_07.wav')
    x = bench.prepare(path)
    raw = {}
    verified = integrity.baseline(x, original=raw)
    from deepft8.decoder import refine
    assert list(raw.values()) == sum(refine.decode(x), [])
    assert verified == integrity.decode(x)[0]


def test_live_d63_matches_standalone(monkeypatch):
    from deepft8.research import d63
    x = bench.prepare(Path('vendor/ft8_lib/test/wav/20m_busy/test_07.wav'))
    baseline, edges, checks, doubles = d63.decode(x)
    monkeypatch.setattr(monitor, 'prepare', lambda _: x)
    monkeypatch.setattr(tracking, 'stable', lambda x, snr: [])
    pair = asyncio.run(monitor.pair(15, b'', 14074000))
    result = pair['trial']
    assert result['version'] == 'D6.3'
    assert result['d41'] + result['limited'] == list(map(list, baseline))
    assert result['verified'] + result['extra'] == list(map(list, baseline + edges + checks + doubles))


def test_d5_comparison_without_radio():
    a, b = [400, .5, 'CQ K1ABC FN42'], [600, .4, 'CQ W1ABC EM20']
    row = dict(epoch=15, x=None, w=[], d=[], lag=5, sha256='a'*64,
               trial=dict(version='D5', d41=[a], verified=[a], extra=[b], limited=[b],
                          levels={}, seconds=1))
    summary = trial.summarize([row, dict(row, trial=None)], {})
    assert summary['slots'] == 0
    assert summary['comparison'] == dict(slots=1, d41=1, d5=2)
    assert isinstance(row['trial'], dict)
    row['trial'].update(version='D6.3', limited=[], extra=[b])
    summary = trial.summarize([row, dict(row, trial=None)], {})
    assert summary['comparison'] == dict(slots=1, d41=1, d5=1, d63=2, gained=1, lost=0)
