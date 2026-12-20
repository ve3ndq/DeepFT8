import numpy as np
import pytest
from deepft8.decoder import deep
from deepft8.research import d5


def test_novel_budget():
    assert d5.novel([(501,.55),(502,.8),(601,.4),(601,.42),(700,.5)], [(500,.5)], 2) == [(502,.8),(601,.4)]


def test_half_grid_returns_original_coordinates():
    x = deep.simulate('CQ K1ABC FN20', 1251.55, .5, -10, 4)
    before = x.copy()
    assert any(abs(f-1251.55)<1 and abs(t-.5)<.1 for f,t in d5.shifted(x, 10))
    assert np.array_equal(x, before)
    assert d5.shifted(np.zeros(180000), 10) == []
    with pytest.raises(ValueError):
        d5.shifted(x[:-1], 10)
