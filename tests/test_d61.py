import numpy as np
import pytest

from deepft8.decoder import deep
from deepft8.research import controls


@pytest.mark.parametrize('start,db', [(-1.3, -8), (-1.4, -16), (-1.3, -19), (3.7, -12)])
def test_blind_edge_recovery(start, db):
    from deepft8.research import d61
    msg = 'CQ KP4Z FK68'
    x = np.rint(3500*deep.simulate(msg, 2007, .5, db, 91)).astype('<i2')
    y = controls.translate(x, start-.5)
    n = round(abs(start-.5)*12000)
    noise = np.rint(3500*np.random.default_rng(42).normal(size=n))
    y[slice(-n, None) if start < 0 else slice(n)] = noise
    y.flags.writeable = False
    (f, t, text), = d61.extra(y, [])
    assert text == msg and abs(f-2007) < 2 and abs(t-start) < .05
    assert not d61.extra(y, [(f, t, text)])


def test_no_interior_or_invalid_slots():
    from deepft8.research import d61
    assert not d61.extra(deep.simulate('CQ W1ABC FN42', 850, .5, -8, 17), [])
    assert not d61.extra(np.zeros(180000), [])
    for x in (np.zeros(179999), np.full(180000, np.nan)):
        with pytest.raises(ValueError):
            d61.extra(x, [])


def test_full_decoder_keeps_normal_and_adds_early():
    from deepft8.research import d61
    from deepft8.decoder import tracking
    normal = 'CQ W1ABC FN42'
    early = 'CQ KP4Z FK68'
    a = deep.simulate(normal, 840, .5, -6, 35)
    b = controls.translate(deep.simulate(early, 2007, .5, -8, 91), -1.8)
    x = np.rint(1800*(a+b)).astype('<i2')
    before = x.copy()
    baseline, additions = d61.decode(x)
    assert tracking.texts(baseline) == {normal}
    assert tracking.texts(additions) == {early}
    assert x.flags.writeable and np.array_equal(x, before)
