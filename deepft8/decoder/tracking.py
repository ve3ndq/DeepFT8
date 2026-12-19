"""Paired off-air comparison with the WSJT-X 3.0.2 multithread decoder."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import fft, ndimage, special
from scipy.io import wavfile

from deepft8.decoder import bench
from deepft8.decoder import deep

STABLE = Path(__file__).resolve().parents[2] / 'vendor/stable/usr'
FLAGS = '-8 -M -C 3 -E 3 -R 3 -N 3 -U -w 0 -d 3 -L 100 -H 3000'.split()


def stable(x, multithread=True, *, snr=None):
    flags = FLAGS if multithread else '-8 -w 0 -d 3 -L 100 -H 3000'.split()
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(STABLE/'share/wsjtx/ALLCALL7.TXT', tmp)
        wavfile.write(Path(tmp)/'261216_180000.wav', 12000, x)
        env = dict(os.environ, LD_LIBRARY_PATH=str(bench.REF/'lib/x86_64-linux-gnu'))
        result = subprocess.run([STABLE/'bin/jt9', *flags, '261216_180000.wav'],
                                cwd=tmp, env=env, capture_output=True, text=True,
                                timeout=60, check=True)
        if '<DecodeFinished>' not in result.stdout or 'ALLCALL7' in result.stdout+result.stderr:
            raise RuntimeError(result.stdout+result.stderr)
        return bench.rows(result.stdout, snr=snr)


def texts(hits):
    return {bench.payload(m) for f,_,m in hits if 100 <= f <= 3000}


def metrics(z, phase=True):
    # Estimate the local complex gain without a hard decision on data tones.
    # Known sync symbols anchor the circular smoother. Weak phase evidence
    # favours magnitude; a reliable estimate favours coherent projection.
    size = abs(z)
    scale = np.maximum(np.sqrt(np.mean(size**2,axis=1,keepdims=True)),1e-12)
    y = z/scale
    energy = abs(y)
    if not phase:
        return energy[deep.DATA]
    score = energy
    for width in (2.5, 1.25):
        weights = special.softmax(4*score,axis=1)
        observations = (weights*y).sum(axis=1)
        observations[deep.PILOTS] = 2*y[deep.PILOTS,np.tile(deep.SYNC,3)]
        avg = ndimage.gaussian_filter1d(observations,width,mode='nearest')
        norm = ndimage.gaussian_filter1d(abs(observations),width,mode='nearest')
        gain = avg/np.maximum(norm,1e-12)
        score = (y*gain.conj()[:,None]).real + (1-abs(gain[:,None]))*energy
    return score[deep.DATA]


def search(x, limit=80, mode='adaptive', finder=deep.candidates, raw=False):
    x = np.asarray(x,dtype=np.float32)
    spec = fft.fft(x)
    hits = []
    for f,t in finder(x,limit):
        options = list(deep.hypotheses(spec,f,t))
        for hz,dt,z in options:
            text = deep.joint(z[deep.DATA].real) or deep.unpack(z[deep.DATA].real)
            if text:
                break
        else:
            for hz,dt,z in options:
                scores = metrics(z, phase=mode=='adaptive')
                text = deep.joint(scores) or deep.unpack(scores)
                if text:
                    break
            else:
                continue
        if not any(text==m and abs(hz-g)<3 for g,_,m in hits):
            if raw:
                from deepft8.decoder.waveform import decoded
                text=decoded(text)
            hits.append((float(hz),float(dt),text))
    return hits


def summary(records):
    from collections import Counter
    total = Counter()
    for r in records:
        w,f,m,a = (texts(r[k]) for k in ('stable','fixed','magnitude','adaptive'))
        total.update(slots=1,stable=len(w),fixed=len(f),magnitude=len(m),adaptive=len(a),
                     shared=len(w&a),adaptive_only=len(a-w),stable_only=len(w-a),
                     phase_only_vs_magnitude=len(a-m),magnitude_only=len(m-a),
                     gained_vs_fixed=len(a-f),lost_vs_fixed=len(f-a),
                     improved_slots=int(len(a)>len(f)))
    return dict(total)


def compare(row,x):
    if hashlib.sha256(x).hexdigest() != row['sha256']:
        raise ValueError('Mismatched recording')
    result = dict(row)
    for mode in ('fixed','magnitude','adaptive'):
        start = time.perf_counter()
        result[mode] = deep.search(x,80) if mode=='fixed' else search(x,mode=mode)
        result[mode+'_s'] = time.perf_counter()-start
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files',nargs='+')
    parser.add_argument('--out',required=True)
    parser.add_argument('--compare',action='store_true',help='Read cached reference JSONL instead of WAVs')
    with_args = parser.parse_args()
    with open(with_args.out,'x') as out:
        for path in with_args.files:
            if with_args.compare:
                with open(path) as cache:
                    for line in cache:
                        record = json.loads(line)
                        result = compare(record,bench.prepare(record['path']))
                        print(json.dumps(result),file=out,flush=True)
                        print(record['path'],*(len(texts(result[k])) for k in
                              ('stable','fixed','magnitude','adaptive')),flush=True)
                continue
            x = bench.prepare(path)
            start = time.perf_counter()
            hits = stable(x)
            row = dict(path=path,sha256=hashlib.sha256(x).hexdigest(),stable=hits,
                       seconds=time.perf_counter()-start)
            print(json.dumps(row),file=out,flush=True)
            print(path,len(texts(hits)),flush=True)
