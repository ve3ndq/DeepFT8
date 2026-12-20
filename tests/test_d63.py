import numpy as np
import pytest

from deepft8.decoder import deep
from deepft8.research import d63

# WSJT-X ft8code: K1ABC RR73; W9XYZ <KH1/KH7Z> -12
TONES = np.array(list('3140652032247523515133264021133316323140652050534605032470522305052701743140652'), dtype=np.uint8)


def test_wsjt_vector_and_unresolved_identifier():
    scores = np.eye(8)[TONES[deep.DATA]]
    frame = d63.unpack(scores)
    assert frame == 'K1ABC RR73; W9XYZ <...> -12'
    assert frame.hash10 == 201
    assert np.array_equal(frame.tones, TONES)
    assert not frame.tones.flags.writeable


def test_no_ordinary_or_empty_payloads():
    assert not d63.unpack(np.eye(8)[deep.encode('CQ W1ABC FN42')[deep.DATA]])
    assert not d63.unpack(np.zeros((58, 8)))
    assert not d63.search(np.zeros(180000))
    for x in (np.zeros(179999), np.full(180000, np.nan)):
        with pytest.raises(ValueError):
            d63.search(x)


def test_blind_audio():
    from scipy.ndimage import gaussian_filter1d
    y = np.random.default_rng(771).normal(size=180000)
    tones = gaussian_filter1d(np.repeat(TONES.astype(float), 1920), 127, mode='nearest')
    phase = np.cumsum(2*np.pi*(1478+6.25*tones)/12000)
    y[9000:9000+len(phase)] += .35*np.cos(phase)
    y.flags.writeable = False
    (f, t, msg), = d63.search(y)
    assert abs(f-1478) < 2 and abs(t-.75) < .05
    assert msg == 'K1ABC RR73; W9XYZ <...> -12'


def test_reject_damaged_codeword_and_bad_metrics():
    bits = deep.BITS[np.argsort(deep.GRAY)[TONES[deep.DATA]]].astype(np.uint8).ravel()
    for i in (70, 71, 77, 173):
        damaged = bits.copy()
        damaged[i] ^= 1
        assert not d63._frame(damaged)
    with pytest.raises(ValueError):
        d63.unpack(np.zeros((57, 8)))


def test_real_double_after_subtraction():
    from deepft8.research import d41
    if not d41.ROOT.is_dir():
        pytest.skip('private receiver recordings')
    row = d41.captured('dev', 400)[212]
    x = d41.verified(d41.ROOT/row['file'], row['sha256'])
    base, edges, checks, dx = d63.decode(x)
    assert not any('RR73;' in m for _, _, m in base+edges+checks)
    (f, t, msg), = dx
    assert msg == 'N7MPD RR73; VE2FYZ <...> -06'
    assert abs(f-1744) < 3
