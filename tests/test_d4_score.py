import pytest
from deepft8.research import d4_score as score


def test_matching():
    hit=(500,.2,'CQ K1ABC FN20')
    assert score.evidence(hit,[hit],[])=='mt'
    assert score.evidence(hit,[(504,.2,hit[2])],[hit])=='standard'
    assert score.evidence(hit,[(503,.2,hit[2])],[])=='unverified'


def test_coverage():
    a=dict(path='a',sha256='abc')
    assert score.validate([a],{'a':'abc'})==1
    for rows in ([],[a,a],[dict(a,sha256='bad')]):
        with pytest.raises(ValueError):
            score.validate(rows,{'a':'abc'})


def test_cq():
    text='CQ K1ABC FN20'
    slots=[dict(epoch=i*30,dial=14074000,w=[(1000,.5,text)],d=[] if i else [(1000,.5,text)],new=[(1000,.5,text)] if i else []) for i in range(2)]
    assert score.fixed_cq(slots)==(2,1,2)
    slots[1]['new']=[(1007,.5,text)]
    assert score.fixed_cq(slots)==(2,1,1)
