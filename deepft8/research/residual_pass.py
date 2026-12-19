"""Offline ablation on archived blind D3 outputs; no reference input."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from deepft8.decoder import bench
from deepft8.research import controls
from deepft8.decoder import discovery
from deepft8.decoder import peel
from deepft8.decoder import tracking


def templates(hits):
    return [(f,t,m) for f,t,m in hits if '<' not in m and 100<=f<=3000]


def extra(x,hits,limit=25):
    if x.shape!=(180000,) or not np.isfinite(x).all():
        raise ValueError('Need one 12 kHz slot')
    residual,removed=peel.subtract(x,templates(hits))
    added=tracking.search(residual,limit,finder=discovery.peaks)
    known=tracking.texts(hits)
    return [h for h in added if 100<=h[0]<=3000 and '<' not in h[2] and h[2] not in known],len(removed)


SETS={'evening':'evening-pair','busy':'d3-b','fresh':'d3-f','continuous':'continuous-01','null':'d3-shuffle'}


def inputs(name):
    with open('data/'+SETS[name]+'.jsonl') as source:
        for index,row in enumerate(map(json.loads,source)):
            x=bench.prepare(row['path'])
            if hashlib.sha256(x).hexdigest()!=row['sha256']:
                raise ValueError('PCM mismatch')
            if name=='null':
                x=controls.scramble(x,99120+index)
                hits=row['shuffle']
            else:
                hits=sum(row['d3'],[])
            yield row['path'],x,hits


def run(detector):
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('sets',nargs='+',choices=list(SETS))
    args=parser.parse_args()
    with args.out.open('x') as file:
        for name in args.sets:
            for path,x,hits in inputs(name):
                start=time.monotonic()
                added,removed=detector(x,hits)
                record=dict(corpus=name,path=path,sha256=hashlib.sha256(x).hexdigest(),
                            extra=added,removed=removed,elapsed=time.monotonic()-start)
                print(json.dumps(record),file=file,flush=True)
                if added:
                    print(name,path,len(added),flush=True)


if __name__=='__main__':
    run(extra)
