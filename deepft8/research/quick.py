"""Fast independent FT8 receiver: one pilot fit per peak, later soft rescoring."""
import argparse
import hashlib
import json
import time
import numpy as np
from scipy import fft
from deepft8.decoder import bench
from deepft8.decoder import deep
from deepft8.decoder import discovery
from deepft8.research import field
from deepft8.decoder import peel
from deepft8.decoder import refine
from deepft8.decoder import tracking
from deepft8.decoder import trellis
from deepft8.decoder import waveform


def search(x,limit):
    spec=fft.fft(np.asarray(x,dtype='f'))
    options=[refine.local(spec,f,t) for f,t in discovery.peaks(x,limit)]
    if not options:
        return []
    scores=trellis.metrics(np.stack([z for f,t,z in options]),width=.37)
    result=[]
    for (f,t,z),soft in zip(options,scores):
        text=deep.joint(soft) or deep.joint(tracking.metrics(z)) or deep.unpack(abs(z[deep.DATA]))
        if text:
            result.append((f,t,waveform.decoded(text)))
    return result


def decode(x):
    rounds=[]
    seen=set()
    for limit in (55,42,24):
        fresh=[]
        for f,t,m in search(x,limit):
            if 100<=f<=3000 and m not in seen:
                seen.add(m)
                fresh.append((f,t,m))
        rounds.append(fresh)
        if not fresh:
            break
        x,accepted=peel.subtract(x,fresh)
        if not accepted:
            break
    rounds.append([h for h in refine.recover(x,limit=48) if h[2] not in seen])
    return rounds


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input')
    p.add_argument('--out',required=True)
    p.add_argument('--mode',choices=['quick','refine'],default='quick')
    args=p.parse_args()
    with open(args.out,'x') as out:
        for row in field.load(args.input):
            x=bench.prepare(row['path'])
            if hashlib.sha256(x).hexdigest()!=row['sha256']:
                raise ValueError(row['path'])
            start=time.perf_counter()
            hits=(decode if args.mode=='quick' else refine.decode)(x)
            seconds=time.perf_counter()-start
            key='quick' if args.mode=='quick' else 'd3'
            result={'path':row['path'],'sha256':row['sha256'],key:hits,key+'_s':seconds}
            print(json.dumps(result),file=out,flush=True)
            print(row['path'],len(tracking.texts(sum(hits,[]))),round(seconds,3),flush=True)
