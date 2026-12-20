import pytest
from deepft8.research import d5_validation as v


def test_validate_keys():
    expected = dict(index=0, key='a', sha256='abc', after=['K1ABC'])
    row = dict(index=0, key='a', sha256='abc', base=[[500,.5,'K1ABC']])
    v.validate(row, expected)
    for k,value in [('index',1),('sha256','bad'),('key','b'),('base',[])]:
        with pytest.raises(ValueError):
            v.validate(dict(row, **{k:value}), expected)


def test_scores():
    row = dict(base=[[500,.5,'A']],limited=[[600,.5,'B']],plain=[[700,.5,'C']], supported=['B'], seconds=7, combined_seconds=8)
    out = v.summary([row])
    assert out['counts'] == [1,2,2,3]
    assert out['limited_supported'] == 1 and out['plain_only'] == 1
