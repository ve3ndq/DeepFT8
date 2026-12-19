"""Paired degradation of previously decoded, real-world recordings."""
import argparse
from collections import Counter
import hashlib
import json

from deepft8.decoder import bench
from deepft8.decoder import discovery
from deepft8.research import field
from deepft8.decoder import tracking


def score(records):
    counts=Counter()
    for r in records:
        original=sum(r['rounds'],[])
        targets={bench.payload(h[2]):h for h in r['stable'] if 100<=h[0]<=3000
                 and '<' not in h[2] and bench.match(h,original)}
        mt={m for m,h in targets.items() if bench.match(h,r['noisy_mt'])}
        deep={m for m,h in targets.items() if bench.match(h,r['noisy_deep'])}
        counts.update(targets=len(targets),mt=len(mt),deep=len(deep),shared=len(mt&deep),
                      mt_only=len(mt-deep),deep_only=len(deep-mt))
    return dict(counts)


def replay(row,ratio,seed):
    x=bench.prepare(row['path'])
    if hashlib.sha256(x).hexdigest()!=row['sha256']:
        raise ValueError(row['path'])
    noisy=bench.noisier(x,ratio,seed)
    return dict(path=row['path'],sha256=row['sha256'],seed=seed,ratio=ratio,
                mixed_sha256=hashlib.sha256(noisy).hexdigest(),noisy_mt=tracking.stable(noisy),
                noisy_deep=sum(discovery.decode(noisy,4,60,True),[]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mt')
    p.add_argument('full')
    p.add_argument('--ratio',type=float,required=True)
    p.add_argument('--seed',type=int,default=80401)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    rows=field.join(field.load(args.mt),field.load(args.full))
    with open(args.out,'x') as out:
        for i,r in enumerate(rows):
            result=replay(r,args.ratio,args.seed+i)
            print(json.dumps(result),file=out,flush=True)
            r.update(result)
            print(r['path'],score([r]),flush=True)
    print(score(rows))
