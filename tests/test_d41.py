import pytest
from deepft8.research import d41


def test_summary_rejects_missing_or_duplicate_inputs():
    rows = [dict(index=i, sha256=str(i), before=['a','b'], after=['b','c'],
                 supported=['a'], audit=[]) for i in range(2)]
    assert d41.summarize(rows, 2)['lost_supported'] == 2
    for bad in (rows[:1], rows*2, [rows[0], dict(rows[1], sha256='0')]):
        with pytest.raises(ValueError):
            d41.summarize(bad, 2)
