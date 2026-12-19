import json
import pytest

from deepft8.research import contest_report as cr


def test_field_text_union_deduplicates_and_flattened_d3():
    rows = [
        {'d3': [[(1000, 0, 'A')], [(1100, 0, 'B')]],
         'stable': [(1000, 0, 'A')], 'standard': [(1200, 0, 'C')]},
        {'d3': [(1000, 0, 'D')], 'stable': [(1200, 0, 'C')], 'standard': []},
    ]
    got = cr.field_metrics(rows)
    assert got == {'d3': 3, 'mt': 2, 'standard': 1, 'reference_union': 2,
                   'd3_exclusive': 2, 'mt_exclusive': 1, 'standard_exclusive': 0,
                   'd3_vs_reference_overlap': 1}


def test_decode_checkpoint_validates_raw_by_reparse_and_profile(monkeypatch, tmp_path):
    job = {'slot_id': 'probe-00', 'kind': 'probe', 'wav': 'a.wav',
           'wav_sha256': 'src', 'mixed_sha256': 'mix', 'truth_source': 'ref', 'truth': []}
    raw = '123456  -5  0.1  1000 ~ CALL CALL -10\n<DecodeFinished>\n'
    expected = {'messages': [{'text': 'CALL CALL -10', 'hz': 1000, 'start': .6}], 'seconds': 2., 'raw': raw}
    monkeypatch.setattr('deepft8.research.contest_cli.parse_output', lambda value, seconds: expected)
    row = {**job, 'raw': raw, 'seconds': 2, 'messages': expected['messages'], 'elapsed_s': 16}
    path = tmp_path/'x.jsonl'
    path.write_text(json.dumps(row)+'\n')
    assert cr.validate_checkpoint(path, job)['messages'] == expected['messages']
    assert cr.profile_text()  # sourced from contest_cli constant


def test_crossing_boundary_and_p95():
    assert cr.crossing([-18, -19, -20], [1, .5, 0]) == -19
    assert cr.percentile([1, 2, 3, 4], .95) == pytest.approx(3.85)


def test_paired_counts_per_slot_not_global():
    a = [900, .6, 'A']
    b = [910, .65, 'B']
    j = dict(d3=[[], [a, a, b]], baseline=[a], standard=[b])
    rec = dict(messages=[dict(hz=f,start=t,text=m) for f,t,m in [a,a,[40,0,'C']]])
    got = cr.paired_field([(j,rec)]*2)
    assert [got[k] for k in ('slots','d3','mt','standard','union','contest','both','d3_only','contest_only')] == [2,4,2,2,4,2,2,2,0]


def test_labelled_scores_use_contest_not_saved_d3():
    a = [912,.51,'A']
    job = dict(d3_saved=[a], baseline=[], mt=[a], truth=[dict(hit=a,mode='stable',db=-20)])
    wrong = dict(messages=[dict(text='A',hz=940,start=.51)])
    assert cr.probe_cells([(job,wrong)])[('stable',-20)] == [1,1,1,0]


def test_inactive_profile_rejected():
    with pytest.raises(ValueError):
        cr.verify_output(dict(raw='<DecodeFinished><rxm>  1',messages=[],seconds=1))


def test_threshold_interval_and_no_extrapolation():
    from deepft8.research.paired_rc13 import threshold
    assert threshold([1,.75,.5,.5,.2,0]) == (-21,-20)
    assert threshold([1,.75,.25,.2,.1,0]) == (-19.5,-19.5)
    assert threshold([1,1,1,1,.8,.7]) is None
    assert threshold([1,.3,.7,.3,.1,0]) is None


def test_paired_gain_preserves_slot_correlations():
    from deepft8.research.paired_rc13 import gain_summary
    one = [[2,2,2,2],[2,2,1,1],[2,1,0,0],[2,0,0,0],[2,0,0,0],[2,0,0,0]]
    result = gain_summary([one]*5)
    assert result['gain'] == (1,1)
    assert result['interval'] == [1,1]
    assert result['valid'] == 2000


def test_profile_cannot_invent_matched_control():
    from deepft8.research.paired_rc13 import verify_output
    with pytest.raises(ValueError):
        verify_output(dict(raw='<DecodeFinished><rxm>  5',messages=[{}],seconds=1))


def test_evidence_rejects_same_receiver_and_unresolved():
    from deepft8.research.paired_rc13 import evidence
    slot = dict(baseline=[],standard=[],d3=[[[900,.6,'A'],[950,.6,'<...> B 73']]],slot_id='slot')
    alt = dict(messages=[])
    second = dict(slot,slot_id='other',standard=[[950,.6,'<...> B 73']])
    got = evidence([(slot,alt),(second,alt)],{})
    assert [r['support'] for r in got[:2]] == ['unverified','unresolved']
    second = dict(second,standard=[[950,.6,'<...> B 73'],[901,.6,'A']])
    assert evidence([(slot,alt),(second,alt)],{})[0]['support']=='other slot'
    assert evidence([(slot,alt),(second,alt)],{'slot':[[900,.6,'A']]})[0]['support']=='residual'


def test_probe_partition_and_duplicates():
    from deepft8.research.paired_rc13 import partition
    t = dict(hit=[1100,.65,'A'],mode='flutter',db=-20)
    job = dict(truth=[t],d3_saved=[t['hit']],baseline=[],mt=[],wav_sha256='1')
    row = dict(messages=[dict(hz=1100,start=.65,text='A')]*2)
    assert partition([(job,row)])['flutter']==[1,1,0,0,0]
    with pytest.raises(ValueError): partition([(job,row)]*2)
