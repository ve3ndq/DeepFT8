import numpy as np
import pytest
from deepft8.research import d5_bench as b


def test_deadline():
    assert b.eligible(15, 30, 60)
    assert not b.eligible(45, 60, 60)
    assert not b.eligible(15, 51, 60)


def test_same_slot_complement():
    row = dict(base=[[100,.5,'A']], limited=[[200,.5,'B']], plain=[[200,.5,'B'],[300,.5,'C']])
    assert b.counts(row) == (1,2,3,3)


def test_silence():
    r = b.decode(np.zeros(180000, dtype='<i2'), True)
    assert b.counts(r) == (0,0,0,0)
    assert 0 < r['seconds'] <= r['combined_seconds']
