from deepft8.dashboard import cqstats


def row(epoch, w=(), d=(), dial=14074000):
    return {"epoch": epoch, "dial": dial, "w": list(w), "d": list(d)}


def test_paired_counts_payload_and_recent_hits():
    rows = [row(0, [(500, 1, " CQ K1ABC FN20  "), (800, 1, "CQ K1ABC FN20  ?")],
                [(502, 2, "CQ K1ABC FN20"), (1200, 1, "K1ABC W9XYZ -10")])]
    out = cqstats.summarize(rows)
    # The benchmark counts a payload once, even if an image appears at 800 Hz.
    assert (out["slots"], out["w"], out["d"], out["both"], out["wOnly"], out["dOnly"]) == (1, 1, 2, 1, 0, 1)
    assert not out['cqs']
    assert out["recent"] == [{"epoch": 0, "w": 1, "d": 2, "both": 1, "hits": [
        {"text": "CQ K1ABC FN20", "hz": 500, "source": "B"},

        {"text": "K1ABC W9XYZ -10", "hz": 1200, "source": "D"}]}]


def test_repeat_groups_directed_cq_parity_gap_and_trail():
    rows = [row(i * 30, [(500, 1, "CQ K1ABC FN20")] if i != 1 else [],
                 [(503, 1, "CQ K1ABC FN20")] if i == 1 else []) for i in range(3)]
    out = cqstats.summarize(rows)
    assert out["repeat"] == {"n": 3, "w": 2, "d": 1, "both": 0}
    assert out["cqs"] == [{"text": "CQ K1ABC FN20", "hz": 500, "dial": 14074000,
                            "last": 60, "n": 3, "w": 2, "d": 1, "both": 0,
                            "trail": "WDW"}]


def test_shared_coverage_and_boundaries():
    def hits(f):
        return [(f, .5, 'CQ DX VE3ABC FN03'), (200, 1, 'CQ <...>'), (99.9, 1, 'CQ K1ABC')]
    out = cqstats.summarize([row(0,hits(500),hits(501)),row(15,hits(500)),
        row(30,hits(500),dial=7074000),row(60,hits(511)),row(120,[],hits(505)),row(270,hits(500))])
    assert out['repeat'] == {'n':2,'both':1,'w':1,'d':2}
    assert out['cqs'][0]['trail'] == 'BD'
    assert out['w'] == 10


def test_empty_and_recent_window():
    assert cqstats.summarize([])["recent"] == []
    out = cqstats.summarize([row(i * 15) for i in range(25)])
    assert out["slots"] == 25
    assert len(out["recent"]) == 20
    assert out["recent"][0]["epoch"] == 360
