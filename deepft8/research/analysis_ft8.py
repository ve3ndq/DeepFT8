"""Summarize paired independent receiver outputs, not a station inventory."""
import argparse
import json
import numpy as np
from deepft8.research import field
from deepft8.research import inject
from deepft8.decoder import tracking
from deepft8.research import pair


def unique(rows):
    if len({r['sha256'] for r in rows})!=len(rows):
        raise ValueError('Duplicate PCM encountered')


def crossing(points):
    pts=sorted(points)
    for (x,a),(y,b) in zip(pts,pts[1:]):
        if a<=.5<=b and b>a:
            return x+(y-x)*(.5-a)/(b-a)
    return None


def interval(pairs,block=1):
    # Circular moving-block bootstrap; keep both decoders and all messages
    # from each recording together. This does not model station diversity.
    data=np.asarray(pairs)
    n=len(data)
    rng=np.random.default_rng(1729)
    indices=rng.integers(n,size=(5000,(n+block-1)//block))
    take=((indices[:,:,None]+np.arange(block))%n).reshape(5000,-1)[:,:n]
    baseline,variant=data[take].sum(axis=1).T
    diffs=100*(variant-baseline)/np.maximum(baseline,1)
    return np.percentile(diffs,[2.5,97.5]).round(2).tolist()


def compare(rows,key):
    unique(rows)
    pairs=[]
    extra=miss=agree=repeat=unresolved=0
    times=[]
    for r in rows:
        hits=sum(r[key],[])
        base=r['stable']
        check=r.get('check',[])
        diff=pair.evaluate(base,hits,check)
        extra+=len(diff['extras'])
        miss+=len(diff['missed'])
        agree+=len(diff['agreed'])
        other=[h for j in rows if j!=r for h in j['stable']]
        repeat+=len(pair.evaluate(base,hits,other)['agreed'])
        unresolved+=sum('<' in h[2] for h in diff['extras'])
        pairs.append([len(tracking.texts(base)),len(tracking.texts(hits))])
        times.append(r['full_s' if key=='rounds' else key+'_s'])
    a,b=np.asarray(pairs).T
    return dict(slots=len(rows),mt=int(a.sum()),deep=int(b.sum()),extra=extra,
                missed=miss,agree=agree,repeat=repeat,unresolved=unresolved,
                wins=int((b>a).sum()),ties=int((a==b).sum()),losses=int((b<a).sum()),
                pct=round(float(100*(b.sum()-a.sum())/max(a.sum(),1)),2),
                block4_interval=interval(pairs,4),seconds=np.percentile(times,[50,95,100]).round(2).tolist())


def curves(rows):
    unique(rows)
    counts=inject.score(rows)
    result={}
    for mode in ('stable','flutter'):
        records=[counts[mode,db] for db in inject.DB]
        thresholds=[crossing([(d,row[j]/row[0]) for d,row in zip(inject.DB,records)]) for j in (1,2)]
        gains=[]
        per_slot=np.array([[inject.score([r])[mode,d] for d in inject.DB] for r in rows])
        rng=np.random.default_rng(1551)
        for _ in range(2000):
            sample=per_slot[rng.integers(len(rows),size=len(rows))].sum(axis=0)
            base,deep=[crossing(zip(inject.DB,sample[:,j]/sample[:,0])) for j in (1,2)]
            if base is not None and deep is not None:
                gains.append(base-deep)
        result[mode]=dict(counts=records,thresholds=thresholds,valid=len(gains),
                          gain_interval=np.percentile(gains,[2.5,97.5]).round(2).tolist() if gains else None)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('key',choices=['rounds','d3','quick','probes'])
    p.add_argument('paths',nargs='+')
    args=p.parse_args()
    rows=field.join(*(field.load(path) for path in args.paths))
    print(json.dumps(curves(rows) if args.key=='probes' else compare(rows,args.key),indent=2))
