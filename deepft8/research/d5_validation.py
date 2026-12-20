"""Checkpointed offline D5 validation against locked D4.1 manifests."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from . import d41, d5_bench as bench


def validate(row, expected):
    if (any(row[k] != expected[k] for k in ('index', 'key', 'sha256')) or
            d41.tracking.texts(row['base']) != set(expected['after'])):
        raise ValueError('D4.1 replay or manifest mismatch')


def summary(rows):
    totals = np.sum([bench.counts(r) for r in rows], axis=0).tolist()
    supported = sum(len(({h[2] for h in r['limited']} - {h[2] for h in r['base']})
                        & set(r['supported'])) for r in rows)
    return dict(slots=len(rows), counts=totals, limited_supported=supported,
                plain_only=totals[3]-totals[1], nonempty=sum(bool(bench.counts(r)[3]) for r in rows),
                p95=float(np.percentile([r['seconds'] for r in rows], 95)),
                combined_p95=float(np.percentile([r['combined_seconds'] for r in rows], 95)))


def replay(folder, groups):
    seen = set()
    for group in groups:
        out = folder / group
        out.mkdir(exist_ok=True, mode=0o700)
        expected = d41.load(Path('data/d41-v1') / (group+'.jsonl'))
        d41.summarize(expected, d41.COUNTS[group])
        rows = []
        for i, (item, ref) in enumerate(zip(d41.inputs(group), expected, strict=True)):
            key, x, _, supported = item
            digest = hashlib.sha256(x).hexdigest()
            if digest in seen or digest != ref['sha256'] or key != ref['key']:
                raise ValueError('Changed or duplicate input')
            seen.add(digest)
            path = out / f'{i}.json'
            if not path.exists():
                row = bench.decode(x, both=True)
                row.update(index=i, key=key, supported=sorted(supported))
                bench.save(out, i, row)
            row = json.loads(path.read_text())
            validate(row, ref)
            if row['supported'] != sorted(supported):
                raise ValueError('Reference mismatch')
            rows.append(row)
            if len(rows) == 1 or len(rows) % 100 == 0:
                print(group, summary(rows), flush=True)
        if len(rows) != d41.COUNTS[group]:
            raise ValueError('Incomplete replay')
        print(group, 'complete', summary(rows), flush=True)


if __name__ == '__main__':
    replay(Path(sys.argv[1]), sys.argv[2:])
