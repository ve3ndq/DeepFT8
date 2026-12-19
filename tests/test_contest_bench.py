import json
from pathlib import Path

from deepft8.research import contest_bench as cb
import pytest

requires_field = pytest.mark.skipif(not Path('data/evening-mt.jsonl').exists(), reason='private field corpus')


@requires_field
def test_field_manifest_pairs_every_unique_slot_and_probe_inputs():
    jobs = cb.build_jobs(root=Path(__file__).resolve().parents[1])
    field = [j for j in jobs if j['kind'] == 'field']
    probes = [j for j in jobs if j['kind'] == 'probe']
    assert len(field) == 99
    assert len({j['slot_id'] for j in field}) == 99
    assert len(probes) == 50
    assert all(Path(j['wav']).is_file() for j in jobs)
    assert all(j['truth'] and j['truth_source'] for j in probes)


def test_slot_scoring_is_unique_message_text_and_counts_pairwise():
    got = cb.score_messages(['A','A','B'], ['A','C','C'])
    assert got == {'baseline': 2, 'contest': 2, 'overlap': 1,
                   'misses': ['B'], 'wins': ['C'], 'ties': 1,
                   'losses': 0, 'baseline_wins': 1, 'contest_wins': 1}


def test_exclusive_checkpoint_is_resumable_and_summary_does_not_decode(tmp_path):
    job = {'kind':'field','slot_id':'slot-x','wav':'x.wav','wav_sha256':'hash',
           'truth':['A'], 'truth_source':'truth.jsonl','pcm':b'\0\0'*180000}
    calls=[]
    decode=lambda p: calls.append(p) or {'messages':[{'text':'A','hz':1000,'start':1.0}], 'seconds':2.0, 'raw':'A'}
    out=tmp_path/'slot-x.jsonl'
    row=cb.run_job(job,out,decode=decode)
    assert row['messages'][0]['text']=='A' and Path(calls[0]).name=='x.wav'
    assert cb.read_checkpoint(out,job)['slot_id']=='slot-x'
    assert len(calls)==1
    try:
        cb.run_job(job,out,decode=decode)
    except FileExistsError:
        pass
    else:
        assert False, 'must not overwrite an existing slot result'
    assert len(calls)==1


def test_summary_detects_changed_source_or_truth_before_decode(tmp_path):
    job={'kind':'field','slot_id':'s','wav':'w','wav_sha256':'expected','truth':['A'],'truth_source':'ref'}
    path=tmp_path/'s.jsonl'
    path.write_text(json.dumps({'slot_id':'s','wav':'w','wav_sha256':'changed','truth':['A'],'truth_source':'ref'})+'\n')
    try:
        cb.read_checkpoint(path,job)
    except ValueError:
        pass
    else:
        assert False, 'changed source hash must invalidate checkpoint'


def test_probe_job_decodes_exact_verified_mixed_pcm_and_atomic_output(tmp_path, monkeypatch):
    import hashlib
    import wave
    pcm=b'\x01\x00'*180000
    truth=[{'hit':(500.0, .5, 'CALL CALL -10'), 'mode':'stable','db':-18}]
    job={'kind':'probe','slot_id':'probe-00','wav':'ignored.wav','wav_sha256':'source',
         'mixed_sha256':hashlib.sha256(pcm).hexdigest(),'truth':truth,'truth_source':'probes.jsonl',
         'baseline':[],'seed':7,'pcm':pcm,'probe_source':'1797448200.wav','mt':[]}
    monkeypatch.setattr(cb,'_probe_pcm',lambda *a:(pcm,truth))
    seen=[]
    def decode(path):
        seen.append(path)
        with wave.open(path,'rb') as f:
            assert f.getframerate()==12000 and f.getnchannels()==1 and f.readframes(180000)==pcm
        return {'messages':[],'seconds':1.0,'raw':''}
    out=tmp_path/'probe-00.jsonl'
    cb.run_job(job,out,decode=decode,tmpdir=tmp_path)
    assert len(seen)==1 and Path(seen[0]).name=='1797448200.wav'
    assert list(tmp_path.glob('*.tmp'))==[]


@requires_field
def test_dry_run_recreates_all_probes_and_field_summary_checks_expected_totals():
    jobs=cb.build_jobs(Path(__file__).resolve().parents[1])
    probes=[j for j in jobs if j['kind']=='probe']
    assert len(probes)==50 and all(j['seed'] is not None for j in probes)
    report=cb.summarize_field(Path(__file__).resolve().parents[1])
    assert (report['d3'],report['mt'],report['standard'],report['union'])==(2763,2553,2498,2634)
