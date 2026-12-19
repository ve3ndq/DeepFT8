import numpy as np
import pytest
from deepft8.decoder import deep, integrity, waveform


def test_coherent_and_scrambled():
    text = 'CQ N0BTN EM28'
    tones = deep.encode(text)
    z = np.zeros((79, 8), complex)
    z[np.arange(79), tones] = np.exp(.07j*np.arange(79))
    result = integrity.score(z, waveform.Frame(text, tones))
    assert result.accept and result.data == 48 and result.sync == 21
    # Strong data alone cannot substitute for the known sync sequence.
    z[deep.PILOTS] = 0
    assert not integrity.score(z, waveform.Frame(text, tones)).accept
    with pytest.raises(ValueError):
        integrity.score(z[:60], waveform.Frame(text, tones))


def test_no_station_list():
    for text in ('CQ DX VP2MET FK86', '<...> W1ABC 73', 'CQ TEST VE3NDQ/P', 'TNX 73'):
        assert integrity.structure(text)
    for text in ('', 'CQ', 'CQ /Z/841JF ZG', 'CQ X//P', 'CQ A<BC', 'A\nB'):
        assert not integrity.structure(text)


def test_noise_and_prefix_not_evidence():
    tones = deep.encode('CQ N0BTN EM28')
    frame = waveform.Frame('CQ N0BTN EM28', tones)
    z = np.zeros((79, 8), complex)
    z[deep.PILOTS, tones[deep.PILOTS]] = 1
    z[deep.DATA[:10], tones[deep.DATA[:10]]] = 1
    assert not integrity.score(z, frame).accept


def test_frozen_controls():
    from pathlib import Path
    root = Path('data/d41-diag')
    if not root.exists():
        pytest.skip('local candidate observations')
    import json
    failed = [r for r in map(json.loads, Path('data/d4-sprint-controls.jsonl').read_text().splitlines()) if r['d']]
    assert len(failed) == 12
    for row in failed:
        with np.load(root/f"{row['i']}.npz") as d:
            assert not integrity.score(d['z'], waveform.Frame(row['d'][0][2], d['tones'])).accept


def test_offline_d41_keeps_default_and_passes_readonly_pcm(monkeypatch):
    from deepft8.decoder import refine, discovery, tracking
    from deepft8.research import residual_pass
    seen = []
    monkeypatch.setattr(tracking, 'search', lambda *a, **kw: [])
    def record(*args, **kwargs):
        seen.append(kwargs.get('verify'))
        return []
    monkeypatch.setattr(refine, 'recover', record)
    monkeypatch.setattr(discovery, 'rescue', record)
    monkeypatch.setattr(residual_pass, 'extra', lambda x, d, limit: ([(500, .4, 'CQ K1ABC FN42')], 0))
    x = np.zeros(180000, dtype='<i2')
    x.flags.writeable = False
    refine.decode(x)
    assert seen == [None, None]
    hits, added = integrity.decode(x)
    assert not hits and len(added) == 1 and all(callable(v) for v in seen[2:])


def test_real_failures_both_paths():
    import json, hashlib
    from pathlib import Path
    from deepft8.decoder import bench
    from deepft8.research import controls
    path = Path('data/d4-sprint-controls.jsonl')
    if not path.exists():
        pytest.skip('local archive')
    for row in map(json.loads, path.read_text().splitlines()):
        if row['i'] not in (151, 395):
            continue
        x = controls.scramble(bench.prepare(row['path']), row['seed'])
        assert hashlib.sha256(x).hexdigest() == row['sha256']
        log = []
        assert integrity.decode(x, log) == ([], [])
        assert any(v['text'] == row['d'][0][2] and not v['accepted'] for v in log)
