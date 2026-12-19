"""Known offline probes against real interference plus calibrated white noise."""
import argparse
import hashlib
import json
from collections import defaultdict
import numpy as np
from scipy.signal import fftconvolve
from deepft8.decoder import bench
from deepft8.decoder import deep
from deepft8.decoder import discovery
from deepft8.research import field
from deepft8.decoder import tracking

DB=(-18,-19,-20,-21,-22,-23)


def mix(x,seed):
    # Normalize the recorded mixture to RMS 1. Add unit variance AWGN;
    # all dB labels refer ONLY to this added noise integrated over 2500 Hz.
    rms=np.sqrt(np.mean(x.astype(float)**2))
    if not rms>0 or x.shape!=(180000,):
        raise ValueError('Expected non-silent 12 kHz slot')
    rng=np.random.default_rng(seed)
    y=x/rms+rng.normal(size=x.shape)
    plan=[(m,d) for m in ('stable','flutter') for d in DB]*2
    rng.shuffle(plan)
    kernel=np.exp(-(np.arange(-800,801)*10.672892/1920)**2)
    kernel/=kernel.sum()
    truth=[]
    def call():
        return rng.choice(list('KWN'))+str(rng.integers(10))+''.join(rng.choice(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'),3))
    for i,(mode,db) in enumerate(plan):
        f=300+110*i+rng.uniform(-18,18)
        start=int(rng.integers(3300,13400))
        msg=f'{call()} {call()} -{rng.integers(1,25):02d}'
        tones=np.repeat(deep.encode(msg).astype(float),1920)
        shaped=fftconvolve(np.pad(tones,800,mode='edge'),kernel,mode='valid')
        phase=np.cumsum((f+6.25*shaped)*(2*np.pi/12000))+rng.uniform(0,2*np.pi)
        if mode=='flutter':
            # Smooth random phase walk, independent increments at 160 ms.
            phase+=np.interp(np.arange(len(tones))/1920,np.arange(80),rng.normal(0,.38,80).cumsum())
        signal=np.cos(phase)
        signal*=np.sqrt(10**(db/10)*(2500/6000)/np.mean(signal**2))
        y[start:start+len(tones)]+=signal
        truth.append(dict(hit=(f,start/12000,msg),mode=mode,db=db,power=float(np.mean(signal**2))))
    return np.rint(y*(30000/abs(y).max())).astype(np.int16),truth


def score(rows):
    counts=defaultdict(lambda: [0,0,0,0])
    for r in rows:
        for t in r['truth']:
            mt=bench.match(t['hit'],r['mt'])
            d=bench.match(t['hit'],r['deep'])
            a=counts[t['mode'],t['db']]
            for i,v in enumerate([1,mt,d,mt and d]):
                a[i]+=v
    return {k:tuple(v) for k,v in counts.items()}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('inputs',nargs='+')
    cli.add_argument('--out',required=True)
    cli.add_argument('--seed',type=int,default=310001)
    args=cli.parse_args()
    with open(args.out,'x') as out:
        for i,r in enumerate(sum([field.load(p) for p in args.inputs],[])):
            x=bench.prepare(r['path'])
            if hashlib.sha256(x).hexdigest()!=r['sha256']:
                raise ValueError(r['path'])
            pcm,truth=mix(x,args.seed+i)
            mt=tracking.stable(pcm)
            hits=sum(discovery.decode(pcm,4,60,True),[])
            result=dict(path=r['path'],sha256=r['sha256'],seed=args.seed+i,truth=truth,
                        mixed_sha256=hashlib.sha256(pcm).hexdigest(),mt=mt,deep=hits)
            print(json.dumps(result),file=out,flush=True)
            print(r['path'],len(mt),len(hits),flush=True)
