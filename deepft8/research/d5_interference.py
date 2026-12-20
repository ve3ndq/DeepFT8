"""Offline paired discovery/recovery trial. References never enter the decoder."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import ndimage, signal
from deepft8.decoder import bench, discovery, integrity, peel, refine, tracking
from . import controls, d41, residual_pass


def suppress(x):
    """Soft-limit time-frequency outliers using the surrounding 150 Hz."""
    if x.shape != (180000,) or not np.isfinite(x).all():
        raise ValueError('Expected a complete 12 kHz slot')
    options = dict(fs=12000, nperseg=1920, noverlap=1440)
    _, _, z = signal.stft(x.astype(np.float32), **options)
    amp = abs(z)
    floor = ndimage.median_filter(amp, size=(25, 1))
    z *= np.minimum(1., 2.6*floor/np.maximum(amp, 1e-12))
    return signal.istft(z, **options)[1][:len(x)]


def retry(x, known, limit):
    def verify(stage, z, frame, cq):
        return integrity.score(z, frame).accept

    found = {}
    for f, t, msg in refine.recover(x, limit, verify=verify):
        if '<' not in msg and bench.payload(msg) not in known:
            found.setdefault(bench.payload(msg), (f, t, str(msg)))
    return list(found.values())


def control_seed(index, start):
    return 530000 + index if start is None else 540000 + start + index


def select(rows, count, start=None):
    if count <= 0 or (start is not None and start < 0):
        raise ValueError('Invalid development window')
    chosen = ([r for r in rows if len(r['misses']) >= 2][:count]
              if start is None else rows[start:start+count])
    if len({r['sha256'] for r in chosen}) != count:
        raise ValueError('Duplicate or missing development inputs')
    return chosen


def compare(x, limit=32):
    start = time.monotonic()
    primary, extra = integrity.decode(x)
    known = tracking.texts(primary + extra)
    elapsed = time.monotonic()-start
    residual, _ = peel.subtract(x, residual_pass.templates(primary + extra))
    result = dict(sha256=hashlib.sha256(x).hexdigest(), baseline=primary+extra,
                  seconds=elapsed, limit=limit)
    for name, transform in [('plain', np.asarray), ('limited', suppress)]:
        start = time.monotonic()
        audio = transform(residual)
        result[name] = retry(audio, known, limit)
        result[name+'_seconds'] = time.monotonic()-start
        result[name+'_peaks'] = list(discovery.peaks(audio, limit))
    return result


def pilot(folder, count=16, start=None):
    folder = Path(folder)
    folder.mkdir(mode=0o700, exist_ok=False)
    rows = select(d41.captured('dev', 400), count, start)
    seen = set()
    for i, row in enumerate(rows):
        x = d41.verified(d41.ROOT/row['file'], row['sha256'])
        seed = control_seed(i, start)
        control = (controls.scramble(x, seed) if i%2 == 0 else
                   np.random.default_rng(seed).normal(0, 3500, len(x)).round().clip(-32768,32767).astype('<i2'))
        for kind, audio in [('dev', x), ('shuffle' if i%2 == 0 else 'noise', control)]:
            r = compare(audio)
            if r['sha256'] in seen:
                raise ValueError('Repeated PCM')
            seen.add(r['sha256'])
            r.update(file=row['file'], source=row['sha256'], kind=kind, index=i, seed=seed)
            if kind == 'dev':
                r['misses'] = [h for h in row['misses'] if not bench.match(h, r['baseline'])]
                for arm in ('plain', 'limited'):
                    r[arm+'_supported'] = [h for h in r[arm] if any(
                        'W' in m['values'] and abs(m['values']['W'][0]-h[0]) < 3
                        and bench.payload(m['text']) == bench.payload(h[2]) for m in row['matrix'])]
            path = folder/f'{i:03}-{kind}.json'
            tmp = path.with_suffix('.partial')
            with tmp.open('x') as out:
                json.dump(r, out, allow_nan=False)
            tmp.rename(path)
            print(i, kind, len(r['baseline']), r['plain'], r['limited'], flush=True)


if __name__ == '__main__':
    pilot(sys.argv[1], start=int(sys.argv[2]) if len(sys.argv) > 2 else None)
