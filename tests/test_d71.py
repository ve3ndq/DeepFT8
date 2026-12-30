import numpy as np
import pytest

from deepft8.decoder import deep, tracking


def test_carrier_recovery():
    from deepft8.research import d71
    text = 'W1ABC K1XYZ -17'
    z = np.eye(8)[deep.encode(text)] * np.exp(1j*(.22*np.arange(79)+1.2))[:, None]
    scores = d71.metrics(z)
    assert scores.shape == (58, 8)
    assert deep.joint(scores) == text
    assert np.allclose(scores, d71.metrics(3j*z))
    assert not d71.metrics(np.zeros_like(z)).any()
    with pytest.raises(ValueError):
        d71.metrics(z[:-1])


def test_blind_retry_and_trace():
    from deepft8.research import d71
    text = 'W1ABC K1XYZ -17'
    x = deep.simulate(text, 1345.3, .72, -19, 42)
    before = x.copy()
    log = []
    hits = d71.extra(x, [], trace=log)
    assert tracking.texts(hits) == {text}
    assert any(r['status'] == 'accepted' and r['text'] == text for r in log)
    assert len(log) <= 64
    assert not d71.extra(x, hits)
    assert np.array_equal(x, before)
    for bad in [x[:-1], np.full_like(x, np.nan)]:
        with pytest.raises(ValueError):
            d71.extra(bad, [])


def test_complete_silent_slot():
    from deepft8.research import d71
    assert d71.decode(np.zeros(180000, dtype='<i2')) == ([], [])


@pytest.mark.parametrize('epoch', [1797794475, 1797794505])
def test_offset_retry(epoch):
    import json
    from pathlib import Path
    from deepft8.research import d41, d71
    from deepft8.decoder import bench
    root = Path('data/d71-rx-01')
    audio = root/f'miss-{epoch}.wav'
    if not audio.exists():
        pytest.skip('private diagnostic recording')
    row = json.loads((root/f'{epoch}.json').read_text())
    x = d41.verified(audio, row['sha256'])
    baseline = row['trial']['verified'] + row['trial']['extra']
    log = []
    added = d71.extra(x, baseline, trace=log)
    assert any(bench.match(h, row['w']) for h in added)
    assert any(r['status'] == 'accepted' and r['offset'] for r in log)
    assert not tracking.texts(added) & tracking.texts(baseline)
