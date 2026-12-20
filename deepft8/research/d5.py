"""Offline D5 pilot: interleaved synchronization grid vs deeper ordinary search."""
import json
import sys
import time
from typing import Any
import numpy as np
from scipy.signal import hilbert
from deepft8.decoder import bench, discovery, integrity, peel, tracking
from . import controls, d41, residual_pass


def shifted(x, limit):
    if x.shape != (180000,):
        raise ValueError('Expected a single 12 kHz slot')
    delta = 3.125 / 2
    # Shift only the detector; demodulate the original residual samples.
    y = hilbert(x.astype(np.float32)) * np.exp(-2j*np.pi*delta*np.arange(len(x))/12000)
    return [(f + delta, t) for f, t in discovery.peaks(y.real, limit)]


def novel(points, used, limit):
    chosen = []
    for f, t in points:
        if 100 <= f <= 3000 and not any(abs(f-g) < 2 and abs(t-u) < .12
                                       for g, u in used + chosen):
            chosen.append((f, t))
            if len(chosen) == limit:
                break
    return chosen


def compare(x, limit=25):
    primary, retry = integrity.decode(x)
    residual, _ = peel.subtract(x, residual_pass.templates(primary))
    regular = list(discovery.peaks(residual, 4*limit + 25))
    used = regular[:25]
    start = time.monotonic()
    alternate = novel(shifted(residual, 4*limit), used, limit)
    grid_seconds = time.monotonic() - start
    standard = novel(regular[25:], used, limit)
    n = min(len(alternate), len(standard))
    known = tracking.texts(primary + retry)
    result: dict[str, Any] = dict(baseline=len(known), attempts=n, grid_seconds=grid_seconds)
    for name, points in [('ordinary', standard), ('half', alternate)]:
        start = time.monotonic()
        hits = tracking.search(residual, n, finder=lambda _, count: points[:count])
        unique = {}
        for f, t, message in hits:
            if 100 <= f <= 3000 and '<' not in message and message not in known:
                unique.setdefault(message, (f, t, message))
        result[name] = list(unique.values())
        result[name+'_seconds'] = time.monotonic() - start
    return result


def pilot(path, count=12):
    with open(path, 'x') as out:
        for i, row in enumerate(d41.captured('dev', count)):
            x = d41.verified(d41.ROOT / row['file'], row['sha256'])
            for kind, pcm in [('dev', x), ('shuffle', controls.scramble(x, 520000+i))]:
                result = compare(pcm)
                # Archived WSJT-X coordinates are scoring evidence only.
                for arm in ('ordinary', 'half'):
                    result[arm+'_supported'] = sum(bench.match(h, row['misses'])
                                                  for h in result[arm]) if kind == 'dev' else 0
                print(json.dumps(dict(result, kind=kind, index=i, file=row['file'],
                                      source=row['sha256'])), file=out, flush=True)


if __name__ == '__main__':
    pilot(sys.argv[1])
