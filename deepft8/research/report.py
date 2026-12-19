"""Summarize paired benchmarks without treating off-air decodes as truth."""
import json
import sys
from collections import defaultdict
import numpy as np
from deepft8.decoder.bench import match


def threshold(curve):
    levels=sorted(curve)
    for a,b in zip(levels,levels[1:]):
        if curve[a]<=.5<=curve[b] and curve[b]>curve[a]:
            return a+(b-a)*(.5-curve[a])/(curve[b]-curve[a])
    return None


def counts(records):
    out=dict(n=0,base=0,deep=0,both=0,added=0,lost=0,base_wrong=0,deep_wrong=0)
    for r in records:
        for key in ('base','deep'):
            out[key+'_wrong']+=sum(not match(h,r['truth']) for h in r[key])
        for h in r['truth']:
            a=match(h,r['base'])
            b=match(h,r['deep'])
            out['n']+=1
            out['base']+=a
            out['deep']+=b
            out['both']+=a and b
            out['added']+=b and not a
            out['lost']+=a and not b
    return out


if __name__=='__main__':
    groups=defaultdict(list)
    for path in sys.argv[1:]:
        with open(path) as f:
            for line in f:
                r=json.loads(line)
                key=r['item'] if isinstance(r['item'],int) or r['item'] in ('null','ft8sim') else 'radio'
                if 'second' in r:
                    key='hybrid'
                groups[key].append(r)
    trials={k:counts(rs) for k,rs in groups.items() if isinstance(k,int)}
    if trials:
        for key in ('base','deep'):
            db=threshold({k:r[key]/r['n'] for k,r in trials.items()})
            print(key,'50% threshold (dB)',db)
    for name,records in groups.items():
        print(name,len(records),'slots')
        if name=='hybrid':
            from deepft8.decoder.peel import increment
            rows=[h for r in records for h in increment(r['base'],r['deep'],r['second'])]
            n=sum(len({h[2] for h in r['base']}) for r in records)
            times=[r['total_s'] for r in records]
            print('baseline',n,'added',len(rows),'combined',n+len(rows))
            print('also in another baseline slot',sum(any(match(h,r['base']) for r in records) for h in rows))
            print('seconds median/max',np.median(times),max(times))
            continue
        if name=='radio':
            for key in ('base','deep'):
                print(key,sum(len(r[key]) for r in records))
            print('unmatched',[(r['item'],h) for r in records for h in r['deep'] if not match(h,r['base'])])
        else:
            print(counts(records))
        for key in ('base_s','deep_s'):
            print(key,'median/max',np.round([np.median([r[key] for r in records]),max(r[key] for r in records)],3))
