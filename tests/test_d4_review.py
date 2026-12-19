import pytest
from deepft8.research import d4_review as review


def test_priority():
    h=(1200,.5,'CQ W1ABC EM02')
    assert review.classify(h,[h],[],[h],[])=='MT'
    assert review.classify(h,[],[],[h],[])=='Contest'
    assert review.classify(h,[],[],[],[h])=='repeat'
    assert review.classify(h,[],[],[],[(1208,.5,h[2])])=='unverified'
    assert review.classify(h,[],[],[],[h],offset=[h])=='offset'


def test_mixed():
    with pytest.raises(ValueError):
        review.merge(dict(path='a',sha256='x',added=[],second=[]),dict(path='a',sha256='y',extra=[]))
    h=(1200,.5,'CQ W1ABC EM02')
    assert review.merge(dict(path='a',sha256='x',added=[h],second=[]),dict(path='a',sha256='x',extra=[h]))==[h]
