import pytest
from deepft8.research import miss_audit as audit
from pathlib import Path


def test_rank():
    assert audit.rank([(10,0),(500,.62)], (502,.5,'a')) == 2
    assert audit.rank([(500,.621)], (502,.5,'a')) is None
    assert audit.rank([(499,.5)], (502,.5,'a')) is None


def test_classification():
    assert audit.category([None,80],False,False) == 'nearby but not tried'
    assert audit.category([None,None],False,True) == 'no nearby peak'
    assert audit.category([2],True,True) == 'nearby tried; seeded recovery'
    assert audit.category([2],True,False) == 'nearby tried; unresolved'


@pytest.mark.skipif(not Path('data/evening-mt.jsonl').exists(), reason='private field corpus')
def test_cases():
    for name,total in [('evening',24),('busy',47)]:
        cases=list(audit.cases(name))
        assert sum(len(c['misses']) for c in cases)==total
        assert len(set(c['sha256'] for c in cases))==len(cases)


def test_bad_audio(monkeypatch):
    monkeypatch.setattr(audit.bench, 'prepare', lambda path: bytes(360000))
    case={'path': 'test.wav'}
    with pytest.raises(ValueError,match='PCM'):
        audit.inspect_slot(dict(case,sha256='bad'))
