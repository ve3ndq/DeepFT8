"""Export per-recording counts and evidence for messages missed by MT."""
import argparse
import csv
from collections import Counter
from deepft8.research import analysis_ft8
from deepft8.decoder import bench
from deepft8.research import field
from deepft8.research import pair
from deepft8.decoder import tracking


def evidence(rows):
    analysis_ft8.unique(rows)
    data=[]
    for r in rows:
        extras=pair.evaluate(r['stable'],sum(r['d3'],[]),[])['extras']
        others=[h for q in rows if q is not r for h in q['stable']+q['standard']]
        for h in extras:
            std=bench.match(h,r['standard'])
            residual=bench.match(h,r.get('check',[]))
            offset=bench.match(h,r.get('offset',[]))
            repeat=bench.match(h,others)
            if '<' in h[2]:
                support='unresolved hash'
            elif std or residual or offset:
                support='same slot'
            elif repeat:
                support='other slot'
            else:
                support='unverified'
            data.append(dict(path=r['path'],hz=round(h[0],3),start=round(h[1],3),
                             message=h[2],standard=std,residual=residual,offset=offset,
                             repeat=repeat,support=support))
    return data


def complete(hits):
    return tracking.texts([h for h in hits if 0<=h[1]<=2.36 and '<' not in h[2]])


def slots(rows):
    analysis_ft8.unique(rows)
    data=[]
    for r in rows:
        hits=sum(r['d3'],[])
        mt,std,deep=map(tracking.texts,[r['stable'],r['standard'],hits])
        data.append(dict(path=r['path'],sha256=r['sha256'],standard=len(std),mt=len(mt),
                         both_refs=len(mt|std),deep=len(deep),delta=len(deep)-len(mt),
                         deep_only_mt=len(deep-mt),missed_mt=len(mt-deep),
                         deep_only_both=len(deep-(mt|std)),full_frame_mt=len(complete(r['stable'])),
                         full_frame_deep=len(complete(hits)),seconds=round(r.get('d3_s',0),3)))
    return data


def export(path,records):
    if not records:
        raise ValueError('No records')
    with open(path,'x',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(records[0]))
        writer.writeheader()
        for r in records:
            # Radio messages are untrusted strings, never spreadsheet formulas.
            writer.writerow({k:("'"+v if isinstance(v,str) and v.startswith(('=','+','-','@')) else v)
                             for k,v in r.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('paths',nargs='+')
    p.add_argument('--prefix',required=True)
    args=p.parse_args()
    rows=field.join(*(field.load(path) for path in args.paths))
    extra=evidence(rows)
    export(args.prefix+'-slots.csv',slots(rows))
    if extra:
        export(args.prefix+'-extra.csv',extra)
    print(analysis_ft8.compare(rows,'d3'))
    print(Counter(r['support'] for r in extra))
