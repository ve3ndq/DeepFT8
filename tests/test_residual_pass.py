import numpy as np
import pytest
from deepft8.decoder import deep
from deepft8.research import residual_pass as rp


def test_empty():
    assert rp.extra(np.zeros(180000),[],10)[0]==[]


def test_neighbour():
    weak='CQ N0BTN EM28'
    loud='CQ W4VPK FM02'
    x=deep.simulate(loud,1200,.5,2,10)+deep.simulate(weak,1203,.59,-12,111)
    raw=x.copy()
    added,removed=rp.extra(x,[(1200,.5,loud)],10)
    np.testing.assert_array_equal(raw,x)
    assert removed==1
    assert {m for f,t,m in added}=={weak}


def test_exclude_hash():
    assert not rp.templates([(1800,.5,'CQ <...>')])


def test_invalid_pcm():
    with pytest.raises(ValueError):
        rp.extra(np.zeros(100),[],10)
