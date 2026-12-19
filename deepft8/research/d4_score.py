"""Offline paired scoring: reject incomplete sets and keep the CQ denominator fixed."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from deepft8.decoder import bench
from deepft8.dashboard import cqstats
from deepft8.research import miss_audit
from deepft8.research import residual_pass
from deepft8.decoder import tracking

REFS={'evening':('evening-mt','evening-std'),'busy':('busy302','standard-b'),
      'fresh':('fresh302','standard-f'),'continuous':('continuous-ref','continuous-ref')}


def evidence(hit,mt,standard):
    if bench.match(hit,mt):
        return 'mt'
    if bench.match(hit,standard):
        return 'standard'
    return 'unverified'


def validate(rows,expected):
    if len(rows)!=len(expected) or {r['path']:r['sha256'] for r in rows}!=expected:
        raise ValueError('Incomplete, duplicate or changed inputs')
    return len(rows)


def fixed_cq(slots):
    # Attach an extra only to a pre-existing MT observation at the same coordinates.
    enriched=[]
    for slot in slots:
        matched=[hit for hit in slot['new'] if bench.match(hit,slot['w'])]
        enriched.append(dict(slot,d=slot['d']+matched))
    before=cqstats.summarize(slots)['repeat']
    after=cqstats.summarize(enriched)['repeat']
    if before['n']!=after['n'] or before['w']!=after['w']:
        raise ValueError('CQ denominator changed')
    return before['n'],before['d'],after['d']


def report(rows,name):
    rows=[r for r in rows if r['corpus']==name]
    if name=='null':
        expected={p:hashlib.sha256(x).hexdigest() for p,x,_ in residual_pass.inputs(name)}
        return dict(slots=validate(rows,expected),outputs=sum(len(r.get(k,[])) for r in rows for k in ('added','second','extra','control')))
    saved=miss_audit.load(residual_pass.SETS[name])
    expected={r['path']:r['sha256'] for r in saved}
    validate(rows,expected)
    refs=[]
    for source in REFS[name]:
        group=miss_audit.load(source)
        validate(group,expected)
        refs.append({r['path']:r for r in group})
    original={r['path']:sum(r['d3'],[]) for r in saved}
    counts=Counter()
    times=[]
    paired=[]
    unverified=[]
    for r in rows:
        path=r['path']
        w=refs[0][path]['stable']
        std=refs[1][path]['standard']
        d=original[path]
        old=tracking.texts(d)
        new=r.get('extra',r.get('added',[]))+r.get('second',[])
        if len(tracking.texts(new)-old)!=len(new) or r.get('matched',len(old))!=len(old):
            raise ValueError('Non-unique addition or baseline mismatch')
        counts.update(slots=1,d3=len(old),d4=len(old)+len(new),control=len(r.get('control',[])),
                      second=len(r.get('second',[])),positive_slots=int(bool(new)))
        for hit in new:
            kind=evidence(hit,w,std)
            counts[kind]+=1
            if kind=='unverified':
                unverified.append([path,hit])
        times.append(r.get('retry_s',r.get('elapsed')))
        if name in ('evening','continuous','fresh'):
            paired.append(dict(epoch=int(Path(path).stem),dial=14074000,w=w,d=d,new=new))
    out: dict[str,object]=dict(counts)
    if paired:
        out['cq_n_d3_d4']=fixed_cq(sorted(paired,key=lambda s:s['epoch']))
    out['extra_seconds_p50_p95']=np.percentile(times,[50,95]).round(3).tolist()
    out['unverified_hits']=unverified
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('files',nargs='+',type=Path)
    parser.add_argument('--sets',nargs='+',choices=list(residual_pass.SETS),default=list(residual_pass.SETS))
    args=parser.parse_args()
    rows=[]
    for path in args.files:
        with path.open() as f:
            rows.extend(map(json.loads,f))
    for name in args.sets:
        print(name,json.dumps(report(rows,name)))
