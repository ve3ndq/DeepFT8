from pathlib import Path

from deepft8.dashboard import monitor, monitor_archive, traffic


def test_feed_boundaries():
    feed = monitor.onboard.Feed()
    feed.event('state', dict(freq=14074000, tx=0), 86380)
    feed.event('ft8', dict(open=1, slot=15000, sending=0, tx=1), 86380)
    def row(i, t, text, now):
        feed.event('ft8r', dict(id=i, t=t, x=text, snr=-12, f=950), now)
    row(1, 0, 'RX FT8 20m 23:59:30', 86381)
    row(2, 0, 'RX FT8 20m 23:59:45', 86385)
    row(3, 2, '23:59:45 K1ABC VP2MET 73', 86398)
    row(4, 0, 'RX FT8 20m 00:00:00', 86400)
    assert feed.take(86370, 14074000) is None
    assert feed.take(86385, 14074000)[0]['snr'] == -12
    row(5, 0, 'RX FT8 20m 00:00:15', 86415)
    assert feed.take(86400, 14074000) == []
    row(7, 0, 'RX FT8 20m 00:00:30', 86430)
    assert feed.take(86415, 14074000) is None
    feed.event('state', dict(tx=1), 86435)
    feed.event('state', dict(tx=0), 86442)
    row(8, 0, 'RX FT8 20m 00:00:45', 86445)
    assert feed.take(86430, 14074000) is None
    row(9, 0, 'RX FT8 20m 00:01:00', 86460)
    assert feed.take(86445, 7074000) is None


def test_matching_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor_archive, 'ROOT', tmp_path)
    text = 'CQ VP2MET FK86'
    hit = dict(text=text, hz=900, snr=-8)
    slot = dict(dial=14074000, w=[[900, 0, text]], d=[], x=[hit, hit], snr={text: -10})
    rows = [dict(slot, epoch=15), dict(slot, epoch=45, w=[]), dict(slot, epoch=60, x=None)]
    data = monitor.onboard.summarize(rows)
    assert data['three']['slots'] == 2
    assert data['three']['counts'] == [2, 1, 0]
    assert data['three']['only'] == [1, 0, 0]
    assert data['three']['repeat'] == [2, 1, 0]
    assert data['w'] == 2
    data.update(started=1, now=90, last=60, dial=14074000)
    db = monitor_archive.connect(tmp_path / 'results.sqlite3')
    monitor_archive.save(db, data)
    monitor_archive.save(db, data)
    assert db.execute('select count(*) from onboard').fetchone() == (2,)
    hits = traffic.search('VP2MET', 0, None)['rows']
    assert len(hits) == 3 and hits[1]['source'] == 'X' and hits[2]['source'] == 'XW'
    db.close()


def test_three_ui():
    html = Path(monitor.__file__).with_name('monitor.html').read_text()
    assert 'id="threeStats"' in html and 'slot.matrix' in html
