"""Offline D3 trace. Reference coordinates are used only AFTER blind replay."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
from deepft8.decoder import bench
from deepft8.decoder import discovery
from deepft8.decoder import peel
from deepft8.decoder import refine
from deepft8.decoder import tracking


def rank(peaks, hit):
    f,t,_ = hit
    return next((i for i,(hz,dt) in enumerate(peaks,1)
                 if abs(f-hz)<=2 and abs(t-dt)<=.1200001),None)


def category(ranks,tried,seeded):
    if not any(ranks):
        return 'no nearby peak'
    if not tried:
        return 'nearby but not tried'
    return 'nearby tried; seeded recovery' if seeded else 'nearby tried; unresolved'


def load(name):
    with open('data/'+name+'.jsonl') as source:
        return list(map(json.loads,source))


def cases(name):
    base,d3={'evening':('evening-mt','evening-pair'),'busy':('busy302','d3-b')}[name]
    rows=load(base)
    saved=load(d3)
    lookup={r['sha256']:r for r in saved}
    if len(lookup)!=len(saved) or len(rows)!=len(set(r['sha256'] for r in rows)) or set(lookup)!={r['sha256'] for r in rows}:
        raise ValueError('Unpaired inputs')
    for r in rows:
        check=lookup[r['sha256']]
        if check['path']!=r['path']:
            raise ValueError('Path mismatch')
        expected=tracking.texts(sum(check['d3'],[]))
        missing=tracking.texts(r['stable'])-expected
        if missing:
            unique={bench.payload(h[2]):h for h in r['stable'] if 100<=h[0]<=3000 and bench.payload(h[2]) in missing}
            yield dict(path=r['path'],sha256=r['sha256'],expected=expected,misses=list(unique.values()),corpus=name)


def inspect_slot(case):
    x=bench.prepare(case['path'])
    if hashlib.sha256(x).hexdigest()!=case['sha256']:
        raise ValueError('PCM mismatch')
    # These patches are restricted to a single-thread offline worker, never monitor.py.
    original=discovery.peaks
    subtract=peel.subtract
    plots=[]
    residuals=[x]
    removed=[]
    def trace(signal,limit):
        points=list(original(signal,10000))
        plots.append((limit,points))
        yield from points[:limit]
    def strip(signal,hits):
        residual,accepted=subtract(signal,hits)
        residuals.append(residual)
        removed.append(len(accepted))
        return residual,accepted
    with patch.object(discovery,'peaks',trace),patch.object(peel,'subtract',strip):
        rounds=refine.decode(x)
    actual=tracking.texts(sum(rounds,[]))
    if actual!=case['expected']:
        raise ValueError(('Replay diverged',case['path'],sorted(actual^case['expected'])))
    main=len(plots)-6
    if [n for n,_ in plots] != [60]*main+[200]*3+[480]*3:
        raise ValueError('D3 search schedule changed')
    # Mirror the generator filters used by discovery.rescue and refine.recover.
    views=[]
    for (limit,points),shift,cap in zip(plots,[0]*main+[0,.8,-.64,0,-1,1],
                                        [60]*main+[40,20,20,80,40,26],strict=True):
        def eligible(t):
            if shift==.8: return t<=.8+.04
            if shift==-.64: return t>=2.32-.64
            if shift==-1: return t>=2.30
            if shift==1: return t<=.06
            return True
        all_points=[(f,t-shift) for f,t in points]
        tried=[p for p in all_points[:limit] if eligible(p[1])][:cap]
        views.append((all_points,tried))
    result=[]
    for hit in case['misses']:
        f,t,text=hit
        ranks=[rank(all_points,hit) for all_points,_ in views]
        attempts=[rank(tried,hit) for _,tried in views]
        seeded=[]
        # Reference-assisted diagnostic only. No callsigns or data bits supplied.
        for signal in (x,residuals[-1]):
            shift=1 if t<0 else -1 if t>2.36 else 0
            if not 0<=t+shift<=2.36:
                seeded.append(None)
                continue
            shifted=refine.shifted(signal,shift*12000) if shift else signal
            hits=tracking.search(shifted,1,finder=lambda *_:[(f,t+shift)])
            seeded.append(bench.match(hit,[(a,b-shift,m) for a,b,m in hits]))
        result.append(dict(hit=hit,ranks=ranks,attempts=attempts,seeded=seeded,
                           category=category(ranks,any(attempts),any(seeded))))
    return dict(path=case['path'],sha256=case['sha256'],corpus=case['corpus'],
                matched=len(actual),main=main,removed=removed,results=result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus',choices=['evening','busy'])
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for case in cases(args.corpus):
        path=args.out/(case['sha256']+'.json')
        if path.exists():
            raise FileExistsError(path)
        row=inspect_slot(case)
        with path.open('x') as file:
            print(json.dumps(row),file=file)
        print(row['path'],row['matched'],len(row['results']),flush=True)
