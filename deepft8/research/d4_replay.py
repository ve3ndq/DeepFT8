"""Offline D4 trial: keep D3, then remove late hits and retry the strongest peaks."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch
from deepft8.decoder import discovery
from deepft8.decoder import refine
from deepft8.research import residual_pass
from deepft8.decoder import tracking
from deepft8.decoder import peel


def novel(known,hits):
    seen=tracking.texts(known)
    out=[]
    for f,t,m in hits:
        if m in seen or '<' in m or not 100<=f<=3000:
            continue
        seen.add(m)
        out.append((f,t,m))
    return out


def retry(signal):
    return tracking.search(signal,25,finder=discovery.peaks,raw=True)


def evaluate(x,frozen):
    # Capture the exact D3 final residual; keep its original decoded tone templates.
    residual=x
    original=peel.subtract
    def remember(audio,hits):
        nonlocal residual
        result=original(audio,hits)
        residual=result[0]
        return result
    start=time.monotonic()
    with patch.object(peel,'subtract',remember):
        rounds=refine.decode(x)
    baseline=time.monotonic()-start
    known=sum(rounds,[])
    if tracking.texts(known)!=tracking.texts(frozen):
        raise ValueError('Frozen D3 mismatch')
    # Equal-budget control: retry before removing the two late rounds.
    control=novel(known,retry(residual))
    start=time.monotonic()
    clean,accepted=original(residual,residual_pass.templates(sum(rounds[-2:],[])))
    added=novel(known,retry(clean)) if accepted else []
    elapsed=time.monotonic()-start
    second=[]
    if added:
        clean,accepted2=original(clean,added)
        if accepted2:
            second=novel(known+added,retry(clean))
    return dict(matched=len(tracking.texts(known)),baseline=baseline,control=control,
                removed=len(accepted),added=added,second=second,first_s=elapsed,
                retry_s=time.monotonic()-start)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('sets',nargs='+',choices=list(residual_pass.SETS))
    args=parser.parse_args()
    with args.out.open('x') as output:
        for name in args.sets:
            for path,x,hits in residual_pass.inputs(name):
                row=evaluate(x,hits)
                row.update(path=path,sha256=hashlib.sha256(x).hexdigest(),corpus=name)
                print(json.dumps(row),file=output,flush=True)
                print(name,path,len(row['added']),len(row['second']),flush=True)
