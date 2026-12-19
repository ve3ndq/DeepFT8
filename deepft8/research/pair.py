"""Evaluate the refined decoder and independently re-decode the reference residual."""
import argparse
import hashlib
import json
import time
import numpy as np
from deepft8.decoder import bench
from deepft8.research import field
from deepft8.decoder import peel
from deepft8.decoder import refine
from deepft8.decoder import tracking


def evaluate(base,deep,check):
    seen=tracking.texts(base)
    extras=[]
    agreed=[]
    for h in deep:
        msg=bench.payload(h[2])
        if msg in seen or not 100<=h[0]<=3000:
            continue
        seen.add(msg)
        extras.append(h)
        if '<' not in msg and bench.match(h,check):
            agreed.append(h)
    return dict(extras=extras,agreed=agreed,missed=sorted(tracking.texts(base)-tracking.texts(deep)))


def measure(row):
    x=bench.prepare(row['path'])
    if hashlib.sha256(x).hexdigest()!=row['sha256']:
        raise ValueError('Recording changed')
    start=time.perf_counter()
    rounds=refine.decode(x)
    elapsed=time.perf_counter()-start
    # Never use the experimental calls or coordinates to generate this check.
    y,accepted=peel.subtract(x,row['stable'])
    check=tracking.stable(np.rint(y).clip(-32768,32767).astype(np.int16),multithread=False)
    return dict(path=row['path'],sha256=row['sha256'],d3=rounds,d3_s=elapsed,
                removed=len(accepted),check=check,**evaluate(row['stable'],sum(rounds,[]),check))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference')
    p.add_argument('--out',required=True)
    p.add_argument('--follow',type=int,default=0,help='Wait for this many reference rows')
    args=p.parse_args()
    completed=set()
    with open(args.out,'x') as out:
        while True:
            for row in field.load(args.reference):
                if row['sha256'] in completed:
                    continue
                result=measure(row)
                print(json.dumps(result),file=out,flush=True)
                completed.add(row['sha256'])
                print(row['path'],len(result['extras']),len(result['agreed']),flush=True)
            if len(completed)>=args.follow:
                break
            time.sleep(3)
