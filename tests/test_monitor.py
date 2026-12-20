import asyncio
import hashlib
import wave
from pathlib import Path
import pytest
from deepft8.decoder import bench


def test_receive_gate():
    from deepft8.dashboard import monitor
    r = monitor.Radio()
    assert not r.update('vfo:0,0,14074000;modulation:0,digu;ready;')
    assert r.update('trx:0,false;')
    assert not r.update('TRX:0, TRUE;')
    assert not r.update('ready;')
    assert r.update('trx:0,false;')
    with pytest.raises(monitor.Halt):
        r.update('trx:0,unknown;')
    with pytest.raises(monitor.Halt):
        r.update('vfo:0,0,14076000;')


@pytest.mark.parametrize('initial', [True, False])
def test_tx_pause_and_resume(monkeypatch, initial):
    from deepft8.dashboard import monitor
    monkeypatch.setattr(monitor.rx, 'URL', 'wss://radio.invalid')
    monkeypatch.setattr(monitor.rx, 'PIN', bytes(32))
    from unittest.mock import MagicMock, AsyncMock
    from types import SimpleNamespace
    state = monitor.Monitor()
    state.history.append({'epoch': 15})
    state.offer(15, b'old', 14074000)
    state.queue.get_nowait()
    client = MagicMock()
    start = 'vfo:0,0,14074000;modulation:0,digu;ready;trx:0,'
    def text(value):
        return SimpleNamespace(type=monitor.aiohttp.WSMsgType.TEXT, data=value)
    audio = SimpleNamespace(type=monitor.aiohttp.WSMsgType.BINARY, data=b'frame')
    events = [text(start+'true;')] if initial else [text(start+'false;'), audio, text('trx:0,true;')]
    events += [audio, text('trx:0,false;')]
    first, second = AsyncMock(), AsyncMock()
    first.receive.side_effect = events
    second.receive.side_effect = [text(start+'false;'), audio, text('modulation:0,am;')]
    sockets = [MagicMock(), MagicMock()]
    for ctx, ws in zip(sockets, [first, second]):
        ctx.__aenter__.return_value = ws
    client.ws_connect.side_effect = sockets
    session = MagicMock()
    session.__aenter__.return_value = client
    monkeypatch.setattr(monitor.aiohttp, 'ClientSession', MagicMock(return_value=session))
    pcm = MagicMock(return_value=bytes(1024))
    monkeypatch.setattr(monitor.rx, 'pcm', pcm)
    asyncio.run(state.receive())
    assert second.send_str.await_count == 1
    second.send_str.assert_awaited_once_with(monitor.rx.START)
    assert first.send_str.await_count == int(not initial)
    assert pcm.call_count == 1 + int(not initial)
    assert state.status == 'Not USB/DIGU · stopped'
    assert len(state.history) == 1 and state.queue.empty() and not state.errors
    state.offer(45, b'new', 14074000)
    assert state.dropped == 0


def test_pair(monkeypatch):
    from deepft8.dashboard import monitor
    path = Path('data/1797460500.wav')
    if not path.exists():
        pytest.skip('private recording')
    with wave.open(str(path)) as wav:
        audio = wav.readframes(wav.getnframes())
    hashes = []
    def check(x, *, snr=None, original=None, rejected=None):
        hashes.append(hashlib.sha256(x).hexdigest())
        assert not x.flags.writeable
        return []
    monkeypatch.setattr(monitor.tracking, 'stable', check)
    monkeypatch.setattr(monitor.integrity, 'baseline', check)
    row = asyncio.run(monitor.pair(1797460500, audio, 14074000))
    assert row['sha256'] == hashlib.sha256(bench.prepare(path)).hexdigest()
    assert hashes == [row['sha256']]*2
    assert row['w'] == row['d'] == []
    with pytest.raises(ValueError):
        asyncio.run(monitor.pair(0, audio[:-2], 14074000))


def test_backpressure():
    from deepft8.dashboard import monitor
    state = monitor.Monitor()
    for epoch in [15, 15, 30, 45]:
        state.offer(epoch, b'', 14074000)
    assert state.queue.qsize() == 1
    assert state.queue.get_nowait()[0] == 45
    assert state.dropped == 2
