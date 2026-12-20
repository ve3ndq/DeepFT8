from pathlib import Path

import numpy as np
import pytest

from deepft8.decoder import deep, integrity, tracking, waveform
from deepft8.research import d41, d61


def test_short_phase_track_requires_data_and_sync():
    from deepft8.research import d62
    text = 'CQ W1ABC FN42'
    frame = waveform.Frame(text, deep.encode(text))
    z = np.zeros((79, 8), complex)
    phase = np.random.default_rng(5).normal(0, 1.1, 79).cumsum()
    z[np.arange(79), frame.tones] = np.exp(1j*phase)
    assert not integrity.score(z, frame).accept
    assert d62.recheck(z, frame)
    assert not d62.recheck(z, waveform.Frame('CQ', frame.tones))
    for indices in (deep.PILOTS, deep.DATA[10:]):
        damaged = z.copy()
        damaged[indices] = 0
        assert not d62.recheck(damaged, frame)
    with pytest.raises(ValueError):
        d62.recheck(z[:78], frame)


def test_historical_false_candidates():
    from deepft8.research import d62
    root = Path('data/d41-diag')
    if not root.exists():
        pytest.skip('private scrambled-slot diagnostics')
    rows = [r for r in d41.load('data/d4-sprint-controls.jsonl') if r['d']]
    assert len(rows) == 12
    for r in rows:
        with np.load(root/f"{r['i']}.npz") as d:
            assert not d62.recheck(d['z'], waveform.Frame(r['d'][0][2], d['tones']))


def test_corroborated_field_loss():
    from deepft8.research import d62
    path = Path('data/d41-v1/field.jsonl')
    if not path.exists():
        pytest.skip('private field regression')
    row = d41.load(path)[81]
    x = d41.verified(row['key'], row['sha256']).copy()
    target = 'KD5QJQ KK7WAG DM44'
    assert target in row['supported'] and target not in row['after']
    baseline, edges, verified = d62.decode(x)
    assert (baseline, edges) == d61.decode(x)
    # D4.1 lost it, but the D5 suppression pass already brought it back.
    assert target in tracking.texts(baseline)
    assert not tracking.texts(verified) & tracking.texts(baseline + edges)
    assert x.flags.writeable


def test_recheck_is_additive_and_blind():
    from deepft8.research import d62
    path = Path('data/d41-v1/holdout.jsonl')
    if not path.exists():
        pytest.skip('private receiver recordings')
    row = d41.load(path)[9]
    x = d41.verified(d41.ROOT/row['key'], row['sha256'])
    baseline, edges, verified = d62.decode(x)
    assert tracking.texts(verified) == {'KP4EK OZ3TT RR73'}
    assert not tracking.texts(verified) & tracking.texts(baseline + edges)


def test_guard_rejects_incomplete_audio():
    from deepft8.research import d62
    for x in (np.zeros(179999), np.full(180000, np.nan)):
        with pytest.raises(ValueError):
            d62.decode(x)
