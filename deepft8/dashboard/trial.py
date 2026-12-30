"""Blind residual trial; reference data is used only for scoring and sampling."""
from collections import defaultdict
import fcntl
import hashlib
import json
import os
import re
import statistics
import tempfile
import time
import wave

from deepft8.decoder import reception
from deepft8.research import d5_interference, d61, d63, residual_pass
from . import cqstats


def recover(x, baseline, checks, original):
    start = time.monotonic()
    added, removed = residual_pass.extra(x, baseline, 25)
    # Keep the complete D4.1 pass for subtraction, just as in the frozen benchmark.
    base = baseline + added
    residual, _ = d5_interference.peel.subtract(x, residual_pass.templates(base))
    limited = d5_interference.retry(d5_interference.suppress(residual),
                                    d5_interference.tracking.texts(base), 32)

    def clean(hits):
        return [[float(f), float(t), m] for f, t, m in hits]

    d5 = base + limited
    edges = d61.extra(x, d5)
    rechecked = checks.extra(original, d5 + edges)
    dx = d63.search(x, d5)
    extra = added + limited + edges + rechecked + dx
    levels = {m: reception.estimate(x, f, t, m) for f, t, m in extra}
    return dict(d41=clean(base), limited=clean(limited), extra=clean(extra),
                edges=clean(edges), rechecked=clean(rechecked), dx=clean(dx),
                fox=[m.hash10 for _, _, m in dx],
                levels=levels, removed=removed,
                seconds=round(time.monotonic() - start, 4))


def reconcile(hits):
    """Only pair a single resolved token with a mutually unique nearby placeholder."""
    unresolved = [h for h in hits if h['text'].count('<...>') == 1]
    pairs = defaultdict(list)
    for h in hits:
        if '<' not in h['text'] or '<...>' in h['text']:
            continue
        form = re.sub(r'<[A-Z0-9/]+>', '<...>', h['text'])
        for u in unresolved:
            if (form == u['text'] and not set(h['values']) & set(u['values'])
                    and abs(h['hz'] - u['hz']) <= 4):
                pairs[h['text']].append(u)
                pairs[u['text']].append(h)
    skip = set()
    for u in unresolved:
        matches = pairs[u['text']]
        if len(matches) == 1 and len(pairs[matches[0]['text']]) == 1:
            h = matches[0]
            h['alias'] = u['text']
            h['values'].update(u['values'])
            h['source'] = ''.join(k for k in 'XWDE' if k in h['values'])
            skip.add(u['text'])
    return [h for h in hits if h['text'] not in skip]


def matrix(row):
    from .onboard import matrix as original
    hits = original(dict(row, x=row.get('x') or []))
    trial = row['trial']
    for h in hits:
        if 'version' not in trial and 'D' in h['values']:
            h['values']['E'] = h['values']['D']
            h['source'] += 'E'
    known = {h['text']: h for h in hits}
    verified = trial['verified'] if 'version' in trial else []
    for text, hz in cqstats._hits(verified + trial['extra']).items():
        level = trial['levels'].get(text, row.get('deep_snr', {}).get(text))
        if text not in known:
            known[text] = dict(text=text, hz=hz, snr=level, source='', values={})
            hits.append(known[text])
        h = known[text]
        if 'E' not in h['source']:
            h['values']['E'] = (hz, level)
            h['source'] += 'E'
    hits = reconcile(hits)
    for h in hits:
        h['baseline_version'] = trial.get('baseline_version', 'D7.1' if trial.get('version') == 'D8' else 'D3')
        if 'E' in h['source']:
            h['version'] = trial.get('version', 'D4')
    return sorted(hits, key=lambda h: (h['hz'], h['text']))


def record(row):
    hits = matrix(row)
    missed = {h['text'] for h in hits if 'W' in h['source'] and 'D' not in h['source']
              and 'alias' not in h and '<' not in h['text']}
    return dict(row['trial'], matrix=hits, matched=row.get('x') is not None,
                baseline_version='D7.1' if row['trial'].get('version') == 'D8' else 'D3',
                baseline=sorted(cqstats._hits(row['d'])),
                misses=[h for h in row['w'] if cqstats._payload(h[2]) in missed and 100 <= h[0] <= 3000],
                sha256=row['sha256'], lag=row['lag'])


def summarize(rows, recent):
    counts, only = [0]*4, [0]*4
    active, groups = defaultdict(list), []
    slots = shared = aliases = recovered = failed = 0
    comparison = dict(slots=0, d41=0, d5=0)
    durations = []
    for row in rows:
        if row.get('trial') is None:
            failed += 'trial' in row
            continue
        item = row.get('experiment') or record(row)
        if row['epoch'] in recent:
            recent[row['epoch']]['trial'] = item
        durations.append(item['seconds'])
        if item.get('version') == 'D8':
            if 'd8' not in comparison:
                comparison = dict(slots=0, d63=0, d71=0, d8=0, gained=0, lost=0)
            previous = cqstats._hits(item['verified']).keys()
            current = cqstats._hits(item['verified'] + item['extra']).keys()
            comparison['slots'] += 1
            comparison['d63'] += len(cqstats._hits(item['d63']))
            comparison['d71'] += len(previous)
            comparison['d8'] += len(current)
            comparison['gained'] += len(current - previous)
            comparison['lost'] += len(previous - current)
        if item.get('version') in ('D5', 'D6.3'):
            comparison['slots'] += 1
            comparison['d41'] += len(cqstats._hits(item['d41']))
            previous = cqstats._hits(item['d41'] + item['limited']).keys()
            comparison['d5'] += len(previous)
            if item['version'] == 'D6.3':
                current = cqstats._hits(item['verified'] + item['extra']).keys()
                for key, hits in [('d63', current), ('gained', current - previous),
                                  ('lost', previous - current)]:
                    comparison[key] = comparison.get(key, 0) + len(hits)
        if not item['matched']:
            continue
        slots += 1
        for h in item['matrix']:
            source = h['source']
            aliases += 'alias' in h
            shared += source == 'XWDE'
            recovered += 'D' not in source and 'W' in source and 'E' in source
            for i, key in enumerate('XWDE'):
                counts[i] += key in source
                only[i] += source == key
            cqstats.add_cq(active, groups, row, h['text'], h['hz'], source)
    trails = [g for g in groups if len(g['trail']) > 1]
    observed = [s for g in trails for s in g['trail']]
    return dict(slots=slots, counts=counts, only=only, shared=shared, aliases=aliases,
                recovered=recovered, failed=failed, n=len(observed), comparison=comparison,
                seconds=round(statistics.median(durations), 3) if durations else None,
                repeat=[sum(k in s for s in observed) for k in 'XWDE'],
                groups=sorted(trails, key=lambda g: -g['last'])[:50])


class Store:
    """Private, capped, no eviction. Only a completed RX slot can reach this writer."""
    def __init__(self, root, limit=500, reserve=100):
        self.root = root
        self.limit = limit
        self.reserve = reserve

    def save(self, row, pcm, holdout):
        if pcm.shape != (180000,) or pcm.dtype != '<i2' or hashlib.sha256(pcm).hexdigest() != row['sha256']:
            raise ValueError('Invalid receive slot')
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        kind = 'holdout' if holdout else 'dev'
        target = self.root / f"{kind}-{row['epoch']}.wav"
        with (self.root / '.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (len(list(self.root.glob('*.wav'))) >= self.limit or target.exists()
                    or len(list(self.root.glob(kind + '-*.wav'))) >= (
                        self.reserve if holdout else self.limit - self.reserve)):
                return None
            with tempfile.NamedTemporaryFile(dir=self.root) as tmp:
                with wave.open(tmp, 'wb') as wav:
                    wav.setparams((1, 2, 12000, 180000, 'NONE', 'not compressed'))
                    wav.writeframes(pcm.tobytes())
                tmp.flush()
                os.fsync(tmp.fileno())
                os.link(tmp.name, target)
        return target.name


def reasons(row, history):
    hits = row['experiment']['matrix']
    tags = set()
    if len(hits) >= 30:
        tags.add('crowded')
    for h in hits:
        s = h['source']
        if 'W' in s and 'D' not in s:
            tags.add(row['experiment'].get('baseline_version', 'D3') + ' miss')
        if s == 'X':
            tags.add('radio only')
        if s in ('DE', 'E') and row['experiment']['matched']:
            tags.add('Deep only')
        if 'E' in s and 'D' not in s:
            tags.add('retry')
        if cqstats._cq(h['text']) and any(
                prev['dial'] == row['dial'] and 0 < row['epoch'] - prev['epoch'] <= 120
                and (row['epoch'] - prev['epoch']) % 30 == 0
                and any(o['text'] == h['text'] and abs(o['hz'] - h['hz']) <= 5
                        and o['source'] != s for o in prev.get('experiment', {}).get('matrix', []))
                for prev in history):
            tags.add('repeat disagreement')
    return sorted(tags)


def report(db, started):
    records = db.execute('SELECT epoch,details FROM experiments WHERE started=? ORDER BY epoch', (started,))
    rows = [(e, json.loads(raw)) for e, raw in records]
    longest = streak = previous = matched = rescued = 0
    evidence = defaultdict(list)
    candidates = []
    misses = remaining = aliases = holdout = gain = verified = 0
    lags = []
    categories = defaultdict(int)
    for epoch, item in rows:
        reserved = item.get('file', '').startswith('holdout-')
        holdout += reserved
        lags.append(item['lag'])
        if item['matched']:
            matched += 1
            streak = streak + 1 if epoch == previous + 15 else 1
            longest = max(streak, longest)
            previous = epoch
        for h in item['matrix']:
            s = h['source']
            aliases += 'alias' in h
            if 'W' in s and 'D' not in s:
                misses += 1
                hz, snr = h['values']['W']
                near = any(o is not h and abs(o['hz'] - hz) <= 10 for o in item['matrix'])
                category = ('resolution' if '<' in h['text'] else 'nearby signal' if near else
                            'weak (WSJT-X <= -18 dB)' if snr is not None and snr <= -18 else 'other')
                categories[category] += 1
            remaining += 'W' in s and 'E' not in s
            if reserved and 'D' in s and 'E' not in s:
                gain -= 1
            if reserved and 'E' in s and 'D' not in s:
                gain += 1
                verified += any(k in s and abs(h['values'][k][0] - h['values']['E'][0]) <= 4 for k in 'XW')
            evidence[h['text']].append((epoch, h['hz']))
            if 'E' in s and 'D' not in s:
                if 'W' in s:
                    rescued += 1
                elif s == 'E':
                    candidates.append((epoch, h))
    repeated = sum(any(0 < abs(e-t) <= 120 and (e-t) % 30 == 0 and abs(f-h['hz']) <= 5
                       for t, f in evidence[h['text']]) for e, h in candidates)
    return dict(matched=matched, longest=longest, rescued=rescued, aliases=aliases,
                holdout_slots=holdout, holdout_gain=gain, holdout_supported=verified,
                d3_misses=misses, d4_misses=remaining, miss_context=dict(categories),
                p95=sorted(lags)[(95*len(lags)-1)//100] if lags else None,
                repeated=repeated, unconfirmed=len(candidates)-repeated)
