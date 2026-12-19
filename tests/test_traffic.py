import asyncio
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer
from deepft8.dashboard import monitor, monitor_archive


def test_traffic_form():
    html = Path(monitor.__file__).with_name('monitor.html').read_text()
    assert 'id="trafficForm"' in html and '/api/traffic?' in html


def test_sender_history(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor_archive, 'ROOT', tmp_path)
    app = monitor.application()
    app.cleanup_ctx.clear()  # offline: never start the radio

    async def check():
        async with TestClient(TestServer(app)) as client:
            url = '/api/traffic?call=vp2met'
            assert (await client.get(url)).status == 503
            assert (await client.get('/api/traffic?call=%25')).status == 400
            path = tmp_path / 'results.sqlite3'
            db = monitor_archive.connect(path)
            def add(t, text):
                hits = [dict(text=text, source='B', hz=1100, snr=-14)]
                db.execute('INSERT INTO slots VALUES (?,?,?,?,?,?,?)',
                           (t, t, 14074000, 1, 1, 1, monitor_archive.encode(hits)))
                db.commit()
            for i in range(51):
                add(i, 'CQ VP2MET FK86')
            add(51, 'CQ DX VP2MET FK86')
            add(52, '<...> VP2MET RR73')
            add(53, 'VP2MET HK3AB -13')
            add(54, 'CQ VP2METX FK86')
            add(55, 'K1ABC <VP2MET> 73')
            add(56, 'CQ VP2MET/P FK86')
            page = await (await client.get(url)).json()
            assert page['total'] == 54 and len(page['rows']) == 50
            assert [r['epoch'] for r in page['rows'][:3]] == [55, 52, 51]
            assert page['rows'][0]['snr'] == -14
            add(57, 'CQ VP2MET FK86')
            older = await (await client.get(url + '&offset=50&until=' + str(page['until']))).json()
            assert [r['epoch'] for r in older['rows']] == [3, 2, 1, 0]
            assert (await (await client.get('/api/traffic?call=W1ZZZ')).json())['total'] == 0
            db.close()
    asyncio.run(check())
