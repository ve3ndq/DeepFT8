import asyncio
import pytest
import numpy as np
from deepft8.decoder import bench
from deepft8.decoder import deep
from deepft8.dashboard import cqstats
from deepft8.dashboard import monitor
from deepft8.decoder import waveform


def test_actual_jt9_report_not_payload():
    snr = {}
    hits = bench.rows('180000   0  0.1  900 ~ K1ABC W9XYZ -17\n180000 -11  0.1 1000 ~ K1ABC W9XYZ -17', snr=snr)
    assert hits[0] == (900, .6, 'K1ABC W9XYZ -17')
    assert snr == {'K1ABC W9XYZ -17': 0}


@pytest.mark.parametrize('db', [-22, -15, -5, 3])
def test_signal_level(db):
    from deepft8.decoder import reception
    text = 'CQ K1ABC FN20'
    frame = waveform.Frame(text, deep.encode(text))
    levels = [reception.estimate(deep.simulate(text, 1250.4, .55, db, seed), 1250.4, .55, frame) for seed in range(4)]
    assert abs(np.mean(levels)-db) < 1.2
    assert reception.estimate(deep.simulate(text, 1250.4, .55, db, 0), 1250.4, .55, text) == levels[0]
    assert reception.estimate(np.zeros(180000), 1250, .5, frame) is None


def test_pair_to_detail(monkeypatch):
    text = 'CQ K1ABC FN20'
    x = deep.simulate(text, 1250, .5, -17, 4)
    def reference(x, *, snr):
        snr.update({'CQ W1ABC FN20': 0, 'K1ABC W9XYZ -17': 3})
        return [(500,.5,'CQ W1ABC FN20'),(800,.5,'K1ABC W9XYZ -17')]
    monkeypatch.setattr(monitor, 'prepare', lambda _: x)
    monkeypatch.setattr(monitor.tracking, 'stable', reference)
    def baseline(_, *, original, rejected=None):
        hits = [(801, .5, 'K1ABC W9XYZ -17'), (1250, .5, waveform.Frame(text, deep.encode(text)))]
        original.update((hit[2], hit) for hit in hits)
        return hits
    monkeypatch.setattr(monitor.integrity, 'baseline', baseline)
    row = asyncio.run(monitor.pair(15,b'',14074000))
    w,b,d = cqstats.summarize([row])['recent'][0]['hits']
    assert w['snr'] == 0 and b['snr'] == 3 and b['hz'] == 800
    assert d['snr'] == pytest.approx(-17, abs=2)
    assert d['estimated'] and not b.get('estimated')
