import pytest
import numpy as np
from deepft8.research import d4_replay as replay


def test_clean_admission():
    hits=[(500,.6,'CQ K1AAA FN20')]
    assert replay.novel(hits, hits+[(999,.5,hits[0][2]),(500,.6,'CQ <...>'),(50,1,'bad')])==[]
    assert replay.novel(hits, [(503,.6,'CQ K1BBB FN20')]*2)==[(503,.6,'CQ K1BBB FN20')]


def test_null():
    row=replay.evaluate(np.zeros(180000),[])
    assert row['added']==[] and row['second']==[]
    assert row['matched']==0


def test_frozen_mismatch():
    with pytest.raises(ValueError,match='Frozen'):
        replay.evaluate(np.zeros(180000),[(500,.6,'CQ K1AAA FN20')])
