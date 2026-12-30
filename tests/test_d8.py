import json
from pathlib import Path

import numpy as np
import pytest

from deepft8.decoder import deep, tracking
from deepft8.dashboard import monitor, trial


TEXT = 'CQ W1ABC FN42'
DIAL = 14074000


def signal(seed, msg=TEXT, db=-21):
    return deep.simulate(msg, 1270.3, .68, db, seed)


def test_repeat_only_with_fresh_evidence():
    from deepft8.research import d8
    state = d8.Combiner()
    assert not state.add(0, DIAL, signal(1), [])
    assert not state.add(15, DIAL, signal(2), [])
    assert tracking.texts(state.add(30, DIAL, signal(3), [])) == {TEXT}
    assert not state.add(45, DIAL, np.zeros(180000), [])
    assert not state.add(60, DIAL, signal(4, 'CQ W1ABC FN43', -12), [])
    assert not state.add(75, DIAL, signal(5), [])
    assert not state.add(105, DIAL, signal(6), [])
    assert not state.add(120, DIAL+100, signal(7), [])
    with pytest.raises(ValueError):
        state.add(135, DIAL, np.zeros(500), [])


def test_two_failed_soft_decisions_combine_but_no_stale_message():
    from deepft8.research import d8
    first, second = [d8.observations(signal(i, db=-22), []) for i in (5, 7)]
    for candidates in (first, second):
        assert not any(deep.joint(s) for f, t, z, s in candidates)
    assert tracking.texts(d8.combine(first, second, [])) == {TEXT}
    assert not d8.combine(first, second, [(1270, .68, TEXT)])
    assert not d8.combine(first, d8.observations(signal(100, 'CQ W1ABC FN43'), []), [])
    assert not d8.combine(first, d8.observations(np.random.default_rng(8).normal(size=180000), []), [])


def test_dashboard_versions_and_gains():
    a, b, c = [[500+i*100, .5, f'CQ W{i}ABC FN42'] for i in range(3)]
    row = dict(epoch=15, dial=DIAL, x=None, w=[c], d=[a,b], lag=6, sha256='a'*64,
               trial=dict(version='D8', d63=[a], verified=[a,b], extra=[c], levels={}, seconds=1))
    item = json.loads(json.dumps(trial.record(row)))
    assert item['baseline_version'] == 'D7.1'
    assert [h['source'] for h in item['matrix']] == ['DE','DE','WE']
    assert all(h['baseline_version'] == 'D7.1' for h in item['matrix'])
    result = trial.summarize([row], {})['comparison']
    assert [result[k] for k in ('slots','d63','d71','d8','gained','lost')] == [1,1,2,3,1,0]
    html = Path(monitor.__file__).with_name('monitor.html').read_text()
    assert 'D8' in html and 'D7.1' in html and 'D6.3' in html and 'D5' not in html
