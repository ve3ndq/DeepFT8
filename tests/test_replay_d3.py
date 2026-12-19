import glob
import json
import pytest
from deepft8.research import replay_d3
from pathlib import Path

requires_probes = pytest.mark.skipif(not Path('data/probes.jsonl').exists(), reason='private probe corpus')


def test_crossing_skips_flat_plateau():
    assert replay_d3.crossing([-18,-19,-20,-21], [1,.5,.5,0], .5) == -19


@requires_probes
def test_saved_checkpoints_are_paired_and_have_reference_only_union():
    mt=replay_d3.read('data/probes.jsonl')
    std=replay_d3.read('data/probes-std.jsonl')
    files=sorted(glob.glob('data/probe-d3-*.jsonl'))
    result=replay_d3.summarize(files,mt,std)
    assert result['stable',-20] == (100,97,91,32,72,72,92,98)
    assert result['flutter',-20] == (100,93,88,28,70,72,91,95)


@requires_probes
def test_checkpoint_rejects_duplicate_key():
    mt=replay_d3.read('data/probes.jsonl')
    std=replay_d3.read('data/probes-std.jsonl')
    files=sorted(glob.glob('data/probe-d3-*.jsonl'))
    files[1]=files[0]
    with pytest.raises(ValueError,match='duplicate'):
        replay_d3.summarize(files,mt,std)


@requires_probes
def test_checkpoint_requires_single_row(tmp_path):
    path=tmp_path/'double.jsonl'
    row=json.loads(open('data/probe-d3-00.jsonl').readline())
    path.write_text(json.dumps(row)+'\n'+json.dumps(row)+'\n')
    mt=replay_d3.read('data/probes.jsonl')
    std=replay_d3.read('data/probes-std.jsonl')
    files=sorted(glob.glob('data/probe-d3-*.jsonl'))
    files[0]=str(path)
    with pytest.raises(ValueError,match='exactly one row'):
        replay_d3.summarize(files,mt,std)
