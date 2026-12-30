"""Transient, read-only FT8 comparison. Selective RX recording requires explicit local opt-in."""
import asyncio
from collections import deque
import hashlib
import secrets
from functools import partial

from pathlib import Path
import subprocess
import time

import aiohttp
from aiohttp import web
import numpy as np
from . import onboard, trial, monitor_archive
from deepft8.x6200 import listen
from deepft8.decoder import integrity
from deepft8.decoder import reception
from deepft8.x6200 import rx
from deepft8.decoder import tracking
from deepft8.research import d62, d8


class Halt(Exception):
    """Do not reopen on a safety stop."""


class Radio:
    dial = mode = None
    ready = receiving = saw_tx = False

    def update(self, text):
        for line in ''.join(text.lower().split()).split(';'):
            if line.startswith('trx:0,'):
                if line not in ('trx:0,false', 'trx:0,true'):
                    raise Halt('Unknown TX state · stopped')
                self.receiving = line == 'trx:0,false'
                self.saw_tx |= not self.receiving
            elif line.startswith('vfo:0,0,'):
                dial = int(line.split(',')[2])
                if self.dial and self.dial != dial:
                    raise Halt('Dial changed · stopped')
                self.dial = dial
            elif line.startswith('modulation:0,'):
                self.mode = line.split(',')[1]
                if self.mode not in ('digu', 'usb'):
                    raise Halt('Not USB/DIGU · stopped')
            elif line == 'ready':
                self.ready = True
        return bool(self.ready and self.receiving and self.dial and self.mode)


def prepare(audio):
    if len(audio) != 30*rx.RATE:
        raise ValueError('Incomplete slot')
    data = subprocess.check_output(['ffmpeg', '-loglevel', 'error', '-f', 's16le',
        '-ar', str(rx.RATE), '-ac', '1', '-i', 'pipe:0', '-ar', '12000', '-ac', '1',
        '-f', 's16le', 'pipe:1'], input=audio, timeout=4)
    if len(data) != 360000:
        raise ValueError('Incomplete conversion')
    return np.frombuffer(data, '<i2')


def timed(fn, x):
    start = time.monotonic()
    hits = fn(x)
    return hits, round(time.monotonic()-start, 3)


async def pair(epoch, audio, dial):
    holdout = secrets.randbelow(4) == 0
    x = await asyncio.to_thread(prepare, audio)
    snr = {}
    original = {}
    checks = d62.Rechecks()
    jobs = [asyncio.to_thread(timed, fn, x) for fn in (
        partial(tracking.stable, snr=snr),
        partial(integrity.baseline, original=original, rejected=checks.observe))]
    results = await asyncio.gather(*jobs, return_exceptions=True)
    def checked(result):
        if isinstance(result, BaseException):
            raise result
        return result
    w, ws = checked(results[0])
    verified, ds = checked(results[1])
    d = list(original.values())
    def estimates():
        return {msg: reception.estimate(x, f, t, msg) for f, t, msg in d}
    # Share D3 work, never reference callsigns. Overlap independent SNR work.
    deep_snr, experiment = await asyncio.gather(
        asyncio.to_thread(estimates), asyncio.to_thread(trial.recover, x, verified, checks, original),
        return_exceptions=True)
    if isinstance(deep_snr, BaseException):
        raise deep_snr
    if isinstance(experiment, BaseException):
        print('D6.3 excluded', type(experiment).__name__, flush=True)
        experiment = None
    snr = deep_snr | snr
    def clean(hits):
        return [[float(f), float(t), m] for f, t, m in hits]
    if experiment is not None:
        experiment.update(version='D6.3', verified=clean(verified))
        for f, t, msg in verified:
            if original.get(msg) != (f, t, msg):
                experiment['levels'][msg] = reception.estimate(x, f, t, msg)
    return dict(epoch=epoch, dial=dial, w=clean(w), d=clean(d), snr=snr, deep_snr=deep_snr,
                trial=experiment, _pcm=x, _holdout=holdout,
                ws=ws, ds=ds, sha256=hashlib.sha256(x).hexdigest())


async def live_pair(epoch, audio, dial, combiner):
    holdout = secrets.randbelow(4) == 0
    x = await asyncio.to_thread(prepare, audio)
    snr = {}

    def software():
        start = time.monotonic()
        base, retry, extra = combiner.decode(epoch, dial, x)
        elapsed = time.monotonic() - start
        levels = {m: reception.estimate(x, f, t, m) for f, t, m in base + retry + extra}
        return base, retry, extra, levels, elapsed

    # Wait for both threads even on failure: never overlap updates to the
    # rolling two-slot state or score a failed trial as a silent slot.
    results = await asyncio.gather(
        asyncio.to_thread(timed, partial(tracking.stable, snr=snr), x),
        asyncio.to_thread(software), return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            combiner.reset()
            raise result
    w, ws = results[0]
    base, retry, extra, levels, ds = results[1]
    single = base + retry
    experiment = dict(version='D8', baseline_version='D7.1', d63=base,
                      verified=single, extra=extra, levels=levels, seconds=round(ds, 3),
                      fox=[m.hash10 for _, _, m in base if hasattr(m, 'hash10')])
    return dict(epoch=epoch, dial=dial, w=w, d=single, snr=levels | snr,
                deep_snr=levels, trial=experiment, ws=ws, ds=round(ds, 3),
                _pcm=x, _holdout=holdout,
                sha256=hashlib.sha256(x).hexdigest())


class Monitor:
    def __init__(self):
        self.started = int(time.time())
        self.status = 'Connecting'
        self.queue = asyncio.Queue(1)
        self.history = deque(maxlen=5760)
        self.errors = self.dropped = self.last_offer = 0
        self.tx_gap = False
        self.dial = None
        self.combiner = d8.Combiner()
        self.store = trial.Store(monitor_archive.ROOT / 'd4')
        self.capture_errors = 0
        self.feed = onboard.Feed()
        self.cache = {}
        self.lock = asyncio.Lock()

    def offer(self, epoch, audio, dial):
        if epoch <= self.last_offer:
            return
        if self.last_offer and not self.tx_gap:
            self.dropped += (epoch-self.last_offer)//15 - 1
        self.tx_gap = False
        self.last_offer = epoch
        if self.queue.full():
            self.queue.get_nowait()
            self.queue.task_done()
            self.dropped += 1
        self.queue.put_nowait((epoch, audio, dial))

    async def stream(self, client):
        radio = Radio()
        active = False
        frame = None
        async with client.ws_connect(rx.URL, ssl=rx.fingerprint()) as ws:
            deadline = time.monotonic()+10
            while True:
                try:
                    msg = await ws.receive(timeout=max(.01, deadline-time.monotonic()))
                except TimeoutError:
                    if radio.saw_tx:
                        return  # Refresh status during prolonged TX without requesting audio.
                    raise
                if time.monotonic() > deadline:
                    if radio.saw_tx:
                        return
                    raise TimeoutError
                if msg.type == aiohttp.WSMsgType.TEXT:
                    paused = radio.saw_tx
                    ready = radio.update(msg.data)
                    if radio.saw_tx:
                        frame = None
                        self.combiner = d8.Combiner()
                        self.tx_gap = True
                        self.status = 'TX · waiting for RX'
                        if radio.receiving:
                            self.status = 'RX · realigning'
                            return  # Reconfirm RX on a fresh socket, never reuse buffered audio.
                        if not paused:
                            deadline = time.monotonic()+30
                        continue
                    if ready and not active:
                        if self.dial and radio.dial != self.dial:
                            raise Halt('Dial changed · stopped')
                        self.dial = radio.dial
                        await ws.send_str(rx.START)
                        active = True
                    continue
                if msg.type != aiohttp.WSMsgType.BINARY:
                    raise ConnectionError
                if radio.saw_tx:
                    continue
                if not active:
                    raise Halt('Unexpected audio · stopped')
                pcm = rx.pcm(msg.data)
                deadline = time.monotonic()+4
                now = time.time()
                if frame is None:
                    frame = listen.Framer(now-512/rx.RATE)
                    self.status = 'Receiving'
                for epoch, audio in frame.feed(pcm):
                    if abs(now-epoch-15) > .6:
                        raise ConnectionError('Clock slip')
                    self.offer(epoch, audio, self.dial)

    async def receive(self):
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(sock_connect=8)) as client:
            while True:
                try:
                    await self.stream(client)
                except Halt as exc:
                    self.status = str(exc)
                    return
                except (ValueError, IndexError, aiohttp.ServerFingerprintMismatch):
                    self.status = 'Invalid stream · stopped'
                    return
                except (aiohttp.ClientError, OSError, TimeoutError) as exc:
                    self.combiner = d8.Combiner()
                    self.errors += 1
                    self.status = 'Reconnecting · '+type(exc).__name__
                    await asyncio.sleep(5)

    async def decode(self):
        while True:
            item = await self.queue.get()
            try:
                row = await live_pair(*item, self.combiner)
                row['lag'] = round(time.time()-row['epoch']-15, 3)
                row['x'] = self.feed.take(row['epoch'], row['dial'])
                if row['x'] is not None:
                    row['matrix'] = onboard.matrix(row)
                row['experiment'] = trial.record(row)
                pcm = row.pop('_pcm')
                holdout = row.pop('_holdout')
                if (self.store.root / 'enable').is_file():
                    try:
                        tags = [] if holdout else trial.reasons(row, list(self.history)[-8:])
                        if holdout or tags:
                            saved = await asyncio.to_thread(self.store.save, row, pcm, holdout)
                            if saved:
                                row['experiment'].update(file=saved, reasons=tags)
                    except (OSError, ValueError) as exc:
                        self.capture_errors += 1
                        print('Recording skipped', type(exc).__name__, flush=True)
                self.history.append(row)
                print(row['epoch'], len(row['w']), len(row['d']), row['lag'], flush=True)
            except Exception as exc:
                self.combiner.reset()
                self.errors += 1
                print('Pair excluded', item[0], type(exc).__name__, flush=True)
            finally:
                self.queue.task_done()

    async def api(self, request):
        value = request.query.get('minutes', '0')
        if value not in ('0', '15', '60'):
            raise web.HTTPBadRequest()
        async with self.lock:
            now = int(time.time())
            cutoff = now-(int(value) or 1440)*60
            last = self.history[-1] if self.history else {}
            key = (last.get('epoch'), cutoff//15)
            if self.cache.get(value, (None,))[0] != key:
                rows = [r for r in self.history if r['epoch']+15 > cutoff]
                self.cache[value] = key, await asyncio.to_thread(onboard.summarize, rows)
            payload = dict(self.cache[value][1], now=now, decoder='D8', baseline='D7.1', started=self.started, onboard=self.feed.status,
                           captureErrors=self.capture_errors,
                           last=last.get('epoch'), dial=self.dial, status=self.status,
                           errors=self.errors, dropped=self.dropped, queue=self.queue.qsize(),
                           ws=last.get('ws'), ds=last.get('ds'), lag=last.get('lag'))
        return web.json_response(payload, headers={'Cache-Control': 'no-store'})

    async def run(self, app):
        tasks = [asyncio.create_task(fn()) for fn in (self.receive, self.decode)]
        radio_feed = asyncio.create_task(self.feed.run())
        def failed(task):
            if not task.cancelled() and task.exception() is not None:
                self.status = 'Worker failed · stopped'
                self.errors += 1
                for other in tasks:
                    other.cancel()
        for task in tasks:
            task.add_done_callback(failed)
        try:
            yield
        finally:
            radio_feed.cancel()
            for task in tasks:
                task.cancel()
            await asyncio.gather(radio_feed, *tasks, return_exceptions=True)


def application():
    from deepft8.dashboard import cqstats, traffic
    monitor = Monitor()
    html = Path(__file__).with_name('monitor.html').read_text()
    async def index(request):
        return web.Response(text=html, content_type='text/html', headers={
            'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
            'Content-Security-Policy': "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src data:; frame-ancestors 'none'; base-uri 'none'"})
    app = web.Application()
    app.router.add_get('/', index)
    app.router.add_get('/api', monitor.api)
    app.router.add_get('/api/traffic', traffic.handler())
    app.cleanup_ctx.append(monitor.run)
    return app


def main():
    rx.fingerprint()
    web.run_app(application(), host=rx.HOST, port=8798, access_log=None)


if __name__ == '__main__':
    main()
