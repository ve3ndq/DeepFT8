"""Negative controls and independent fixed timing-offset replays."""
import argparse
import hashlib
import json
import numpy as np
from deepft8.decoder import bench
from deepft8.research import field
from deepft8.decoder import refine
from deepft8.decoder import tracking


def scramble(x,seed):
    blocks=x.reshape(100,1800).copy()
    np.random.default_rng(seed).shuffle(blocks)
    return blocks.ravel()


def translate(x,seconds):
    return refine.shifted(x,round(seconds*12000))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['shuffle','offset'])
    p.add_argument('inputs',nargs='+')
    p.add_argument('--out',required=True)
    p.add_argument('--offset',type=float,default=-.9)
    args=p.parse_args()
    with open(args.out,'x') as out:
        for i,r in enumerate(sum([field.load(path) for path in args.inputs],[])):
            x=bench.prepare(r['path'])
            if hashlib.sha256(x).hexdigest()!=r['sha256']:
                raise ValueError(r['path'])
            if args.mode=='shuffle':
                hits=sum(refine.decode(scramble(x,99120+i)),[])
            else:
                hits=[(f,t-args.offset,m) for f,t,m in tracking.stable(translate(x,args.offset),False)]
            result=dict(path=r['path'],sha256=r['sha256'])
            result[args.mode]=hits
            print(json.dumps(result),file=out,flush=True)
            print(r['path'],len(hits),flush=True)
