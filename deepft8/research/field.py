"""Cache and compare independent receiver passes on byte-identical audio."""
import argparse
from collections import Counter
import hashlib
import json
import time

from deepft8.decoder import bench
from deepft8.decoder import discovery
from deepft8.decoder import tracking


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def join(*groups):
    merged={}
    for group in groups:
        if len({rec['path'] for rec in group})!=len(group):
            raise ValueError('Duplicate path in input')
        for rec in group:
            name=rec['path']
            prior=merged.setdefault(name,{})
            if prior and prior['sha256']!=rec['sha256']:
                raise ValueError(name)
            prior.update(rec)
    if any(len(group)!=len(merged) for group in groups):
        raise ValueError('Unpaired files')
    return list(merged.values())


def summarize(records):
    total=Counter()
    for r in records:
        mt=tracking.texts(r['stable'])
        std=tracking.texts(r['standard'])
        refs=mt|std
        hits=tracking.texts(sum(r['rounds'],[]))
        first=tracking.texts(r['rounds'][0])
        total.update(slots=1,mt=len(mt),standard=len(std),both_refs=len(refs),
                     deep=len(hits),first=len(first),later=len(hits-first),
                     unique_deep=len(hits-refs),mt_extra=len(hits-mt),
                     missed_mt=len(mt-hits),missed_refs=len(refs-hits),
                     wins=int(len(hits)>len(mt)),ties=int(len(hits)==len(mt)),
                     all=len(refs|hits))
    return dict(total)


def process(path,mode,limit,passes):
    x=bench.prepare(path)
    row=dict(path=path,sha256=hashlib.sha256(x).hexdigest())
    start=time.perf_counter()
    if mode in ('deep','full'):
        row.update(rounds=discovery.decode(x,passes,limit,finish=mode=='full'),limit=limit,passes=passes)
    else:
        row[mode]=tracking.stable(x,multithread=mode=='stable')
    row[mode+'_s']=time.perf_counter()-start
    return row


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['standard','stable','deep','full','summary'])
    cli.add_argument('paths',nargs='+')
    cli.add_argument('--out')
    cli.add_argument('--limit',type=int,default=60)
    cli.add_argument('--passes',type=int,default=4)
    args=cli.parse_args()
    if args.mode=='summary':
        print(summarize(join(*(load(path) for path in args.paths))))
    else:
        if not args.out:
            cli.error('--out required')
        with open(args.out,'x') as out:
            for path in args.paths:
                r=process(path,args.mode,args.limit,args.passes)
                print(json.dumps(r),file=out,flush=True)
                print(path,[len(h) for h in r['rounds']] if 'rounds' in r else len(r[args.mode]),flush=True)
