"""Offline D4.1 replay on locked inputs. No radio, callsign hints or live writes."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
from deepft8.decoder import bench, integrity, tracking
from deepft8.research import controls, d4_score, residual_pass


COUNTS = dict(failures=12, field=99, holdout=100, original=1000, fresh=1000)
ROOT = Path('data/monitor/d4')


def load(path):
    with open(path) as source:
        return list(map(json.loads, source))


def verified(path, digest):
    x = bench.prepare(path)
    if hashlib.sha256(x).hexdigest() != digest:
        raise ValueError(f'PCM changed: {path}')
    return x


def captured(kind, count):
    with closing(sqlite3.connect('file:data/monitor/results.sqlite3?mode=ro', uri=True)) as db:
        rows = db.execute('SELECT epoch, details FROM experiments ORDER BY epoch').fetchall()
    found = []
    for epoch, raw in rows:
        r = json.loads(raw)
        if r.get('file') == f'{kind}-{epoch}.wav':
            found.append(r)
    if len(found) < count:
        raise ValueError('Incomplete capture set')
    return found[:count]


def inputs(group):
    if group in ('original', 'failures'):
        sources = load('data/d3-shuffle.jsonl')
        raw = [verified(r['path'], r['sha256']) for r in sources]
        rows = load('data/d4-sprint-controls.jsonl')
        if len(rows) != 1000 or len(raw) != 50:
            raise ValueError('Incomplete original controls')
        for i, r in enumerate(rows):
            if group == 'failures' and not (r['d'] or r['extra']):
                continue
            if (i, 99120+i, sources[i % 50]['path']) != (r['i'], r['seed'], r['path']):
                raise ValueError('Control manifest mismatch')
            x = controls.scramble(raw[i % 50], r['seed'])
            if hashlib.sha256(x).hexdigest() != r['sha256']:
                raise ValueError('Control PCM changed')
            yield i, x, tracking.texts(r['d']+r['extra']), set()
    elif group == 'fresh':
        # Separate development captures, never the positive holdout. Two different
        # shuffles per capture, plus independent noise without an RF source.
        sources = captured('dev', 250)
        excluded = {r['sha256'] for r in load('data/d3-shuffle.jsonl') + captured('holdout', 100)}
        if len({r['sha256'] for r in sources} - excluded) != 250:
            raise ValueError('Overlapping negative backgrounds')
        for i, r in enumerate(sources):
            x = verified(ROOT/r['file'], r['sha256'])
            for j in range(2):
                seed = 410000 + 2*i+j
                yield seed, controls.scramble(x, seed), set(), set()
            for j in range(2):
                seed = 510000 + 2*i+j
                noise = np.random.default_rng(seed).normal(0, 3500, 180000)
                yield seed, np.clip(np.rint(noise), -32768, 32767).astype('<i2'), set(), set()
    elif group == 'holdout':
        for r in captured('holdout', 100):
            baseline = set(r['baseline']) | tracking.texts(r['extra'])
            supported = {h['text'] for h in r['matrix'] if 'W' in h['source'] or 'X' in h['source']}
            supported.update(h['alias'] for h in r['matrix'] if 'alias' in h)
            yield r['file'], verified(ROOT/r['file'], r['sha256']), baseline, supported
    elif group == 'field':
        retry = {r['sha256']: r for r in load('data/d4-sprint-25.jsonl') if r['corpus'] != 'null'}
        for corpus, (mt, std) in d4_score.REFS.items():
            reference = {r['sha256']: tracking.texts(r['stable']) for r in load(f'data/{mt}.jsonl')}
            for r in load(f'data/{std}.jsonl'):
                reference[r['sha256']].update(tracking.texts(r['standard']))
            for r in load(f'data/{residual_pass.SETS[corpus]}.jsonl'):
                key = r['sha256']
                before = tracking.texts(sum(r['d3'], []) + retry[key]['extra'])
                yield r['path'], verified(r['path'], key), before, reference[key]


def summarize(rows, expected):
    if (len(rows) != expected or len({r['sha256'] for r in rows}) != expected
            or [r['index'] for r in rows] != list(range(expected))):
        raise ValueError('Incomplete, duplicated or reordered replay')
    counts = Counter()
    for r in rows:
        before, after, supported = (set(r[k]) for k in ('before', 'after', 'supported'))
        counts.update(slots=1, before=len(before), after=len(after), lost=len(before-after),
                      gained=len(after-before), lost_supported=len((before-after) & supported),
                      nonempty=int(bool(after)), supported=len(before & supported))
    return dict(counts)


def run(group, path):
    with path.open('x') as out:
        for index, (key, x, before, supported) in enumerate(inputs(group)):
            audit = []
            x.flags.writeable = False
            hits, retry = integrity.decode(x, audit)
            after = tracking.texts(hits+retry)
            row = dict(index=index, key=key, sha256=hashlib.sha256(x).hexdigest(), audit=audit,
                       before=sorted(before), after=sorted(after), supported=sorted(supported))
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
    return summarize(load(path), COUNTS[group])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('groups', nargs='+', choices=list(COUNTS))
    args = cli.parse_args()
    args.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    for group in args.groups:
        print(group, run(group, args.folder / f'{group}.jsonl'), flush=True)
