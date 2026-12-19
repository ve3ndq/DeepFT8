"""View-only OpenX6X00 rows. Never use a replay or partial slot as a zero."""
import asyncio
from collections import defaultdict
import json
import time

import aiohttp

from deepft8.x6200 import rx
from . import cqstats


class Feed:
    def __init__(self):
        self.done = {}
        self.status = 'Connecting'
        self.reset()

    def reset(self):
        self.dial = self.current = self.last_id = None
        self.active = self.receiving = False
        self.hits = {}

    def event(self, kind, data, now):
        if kind == 'state':
            dial = data.get('freq', self.dial)
            if dial != self.dial:
                self.current = None
            self.dial = dial
            if 'tx' in data:
                self.receiving = data['tx'] == 0
        elif kind == 'ft8':
            # tx is the armed button, not the on-air indicator.
            self.active = (data.get('open') == 1 and data.get('slot') == 15000
                           and data.get('sending') == 0)
        if not (self.active and self.receiving and self.dial):
            self.current = None
            self.status = 'Waiting for FT8 RX'
            return
        if self.current is None or now - self.current > 19:
            self.status = 'Waiting for RX boundary'
        if kind != 'ft8r':
            return
        serial = data['id']
        if self.last_id is not None and serial != self.last_id + 1:
            self.current = None
        self.last_id = serial
        text = data['x']
        if data['t'] == 0 and text.startswith('RX FT8 '):
            epoch = round(now / 15) * 15
            if abs(now - epoch) > 3 or not text.endswith(time.strftime('%T', time.gmtime(epoch))):
                self.current = None
                return
            if self.current == epoch - 15:
                self.done[self.current, self.dial] = list(self.hits.values())
                while len(self.done) > 20:
                    del self.done[next(iter(self.done))]
            self.current = epoch
            self.hits = {}
            self.status = 'Receiving'
        elif data['t'] == 5:
            self.current = None
        elif self.current is not None and data['t'] in (2, 3, 4):
            stamp, _, message = text.partition(' ')
            if stamp != time.strftime('%T', time.gmtime(self.current)) or not message:
                self.current = None
                return
            message = cqstats._payload(message)
            self.hits.setdefault(message, dict(text=message, hz=data['f'], snr=data['snr']))

    def take(self, epoch, dial):
        return self.done.pop((epoch, dial), None)

    async def run(self):
        while True:
            self.reset()
            try:
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(sock_connect=6)) as client:
                    async with client.ws_connect(rx.URL.rsplit('/', 1)[0] + '/remote',
                                                 ssl=rx.fingerprint()) as ws:
                        await ws.send_str('screen 0')
                        await ws.send_str('panel 1')
                        joined = time.time()
                        while True:
                            msg = await ws.receive(timeout=8)
                            if msg.type == aiohttp.WSMsgType.BINARY:
                                continue
                            if msg.type != aiohttp.WSMsgType.TEXT:
                                break
                            kind, _, body = msg.data.partition(' ')
                            now = time.time()
                            if kind not in ('state', 'ft8', 'ft8r'):
                                continue
                            if kind == 'ft8r' and (now < joined + 2 or now // 15 == joined // 15):
                                continue  # retained rows and the partial join slot
                            self.event(kind, json.loads(body), now)
            except Exception as exc:
                print('Onboard retry', type(exc).__name__, flush=True)
            self.status = 'Disconnected · retrying'
            await asyncio.sleep(5)


def matrix(row):
    levels = row.get('snr', {})
    channels = [{h['text']: (h['hz'], h['snr']) for h in row['x'] if 100 <= h['hz'] <= 3000}]
    for name, snr in [('w', levels), ('d', row.get('deep_snr', {}))]:
        channels.append({text: (hz, snr.get(text)) for text, hz in cqstats._hits(row[name]).items()})
    result = []
    for text in set().union(*channels):
        values = {k: c[text] for k, c in zip('XWD', channels) if text in c}
        hz, snr = next(iter(values.values()))
        result.append(dict(text=text, source=''.join(values), hz=hz, snr=snr, values=values))
    return sorted(result, key=lambda h: (h['hz'], h['text']))


def summarize(rows):
    summary = cqstats.summarize(rows)
    recent = {s['epoch']: s for s in summary['recent']}
    groups = []
    active = defaultdict(list)
    counts, only = [0]*3, [0]*3
    slots = shared = 0
    for row in rows:
        if row.get('x') is None:
            continue
        slots += 1
        hits = row['matrix'] if 'matrix' in row else matrix(row)
        if row['epoch'] in recent:
            recent[row['epoch']].update(matrix=hits, x=sum('X' in h['source'] for h in hits))
        for hit in hits:
            source = hit['source']
            shared += source == 'XWD'
            for i, key in enumerate('XWD'):
                counts[i] += key in source
                only[i] += key == source
            cqstats.add_cq(active, groups, row, hit['text'], hit['hz'], source)
    trails = [g for g in groups if len(g['trail']) > 1]
    observed = [s for g in trails for s in g['trail']]
    summary['three'] = dict(slots=slots, counts=counts, only=only, shared=shared,
                            n=len(observed), repeat=[sum(k in s for s in observed) for k in 'XWD'],
                            groups=sorted(trails, key=lambda g: -g['last'])[:50])
    from . import trial
    summary['four'] = trial.summarize(rows, recent)
    return summary
