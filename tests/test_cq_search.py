import numpy as np
from deepft8.decoder import deep
from deepft8.research import cq_search as cq


def test_callsign_free():
    m='CQ K1ABC FN20'
    x=deep.simulate(m,1040.25,.94,-17,733)
    peaks=cq.candidates(x,16)
    assert any(abs(f-1040.25)<.6 and abs(t-.94)<.08 for f,t in peaks)
    assert m in [h[2] for h in cq.decode(x,16)]


def test_silence():
    assert not cq.decode(np.zeros(180000),8)


def test_non_cq():
    assert not cq.decode(deep.simulate('K1ABC G3XYZ -07',1275,.47,-9,754),10)
