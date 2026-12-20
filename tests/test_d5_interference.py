import numpy as np
import pytest
from deepft8.decoder import deep
from deepft8.research import d5_interference as pilot


def test_suppress_carrier_without_changing_quiet_band():
    t = np.arange(180000)/12000
    x = 100*np.sin(2*np.pi*800*t) + np.random.default_rng(4).normal(size=t.size)
    before = x.copy()
    y = pilot.suppress(x)
    assert np.array_equal(before, x)
    assert y.shape == x.shape and np.isfinite(y).all()
    a, b = (abs(np.fft.rfft(v)) for v in (x, y))
    assert b[12000] < .1*a[12000]
    assert .85 < np.mean(b[30000:40000])/np.mean(a[30000:40000]) < 1.1
    assert not pilot.suppress(np.zeros_like(x)).any()
    with pytest.raises(ValueError):
        pilot.suppress(x[:-1])


def test_blind_retry_and_deduplication():
    msg = 'CQ K1ABC FN20'
    x = deep.simulate(msg, 1250, .5, -10, 4)
    for arm in (x, pilot.suppress(x)):
        hits = pilot.retry(arm, set(), 8)
        assert [h[2] for h in hits] == [msg]
        assert not pilot.retry(arm, {msg}, 8)


def test_selection_and_missing_replay():
    rows = [dict(sha256=str(i), misses=[1,2]) for i in range(4)]
    assert pilot.select(rows, 2) == rows[:2]
    with pytest.raises(ValueError):
        pilot.select([rows[0]]*2, 2)
    with pytest.raises(ValueError):
        pilot.select(rows, 5)


def test_sequential_window_bypasses_miss_filter():
    rows = [dict(sha256=str(i), misses=[]) for i in range(4)]
    assert pilot.select(rows, 2, start=1) == rows[1:3]
    with pytest.raises(ValueError):
        pilot.select(rows, 2, start=3)
    assert pilot.control_seed(1, None) != pilot.control_seed(1, 200)
