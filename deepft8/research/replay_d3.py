"""Paired, deterministic D3 replay over the existing probe corpus."""
import argparse, glob, hashlib, json
from deepft8.decoder import bench
from deepft8.research import inject
from deepft8.decoder import refine


def hit(truth, rows):
    return bench.match(truth['hit'], rows)


def crossing(levels, recoveries, threshold=.5):
    """Linearly interpolate first descending crossing; None if not bracketed."""
    for i in range(len(levels)-1):
        a,b=recoveries[i:i+2]
        if a == b:
            continue
        if a >= threshold >= b:
            return levels[i] + (levels[i+1]-levels[i])*(a-threshold)/(a-b)
    return None


def replay(source, ref, out_prefix):
    for i, (r, std) in enumerate(zip(source, ref)):
        out_path=f'{out_prefix}-{i:02d}.jsonl'
        if (r['path'], r['sha256']) != (std['path'], std['sha256']):
            raise ValueError(f'paired source mismatch at {i}')
        x=bench.prepare(r['path'])
        source_hash=hashlib.sha256(x).hexdigest()
        if source_hash != r['sha256']:
            raise ValueError(f'source hash mismatch: {r["path"]}')
        pcm, truth=inject.mix(x, r['seed'])
        mixed_hash=hashlib.sha256(pcm).hexdigest()
        if mixed_hash != r['mixed_sha256'] or mixed_hash != std['mixed_sha256']:
            raise ValueError(f'mixed hash mismatch: {r["path"]}')
        if json.dumps(truth,sort_keys=True) != json.dumps(r['truth'],sort_keys=True):
            raise ValueError(f'truth mismatch: {r["path"]}')
        hits=[h for group in refine.decode(pcm) for h in group]
        row={'path':r['path'],'sha256':source_hash,'mixed_sha256':mixed_hash,
             'seed':r['seed'],'truth':truth,'d3':hits}
        with open(out_path, 'x') as out:
            out.write(json.dumps(row)+'\n'); out.flush()
        print(f'{out_path}: complete {r["path"]} {len(hits)}', flush=True)


def read(path):
    return [json.loads(line) for line in open(path)]


def summarize(d3sets, mt, std):
    rows=[]
    for p in d3sets:
        part=read(p)
        if len(part)!=1: raise ValueError(f'checkpoint must contain exactly one row: {p}')
        rows.append(part[0])
    if len(rows)!=50 or len(mt)!=50 or len(std)!=50:
        raise ValueError('expected 50 complete rows per corpus')
    keys=lambda rs: [(x['path'],x['sha256'],x['mixed_sha256']) for x in rs]
    d3keys=keys(rows)
    if len(set(d3keys))!=50 or len(set(keys(mt)))!=50 or len(set(keys(std)))!=50:
        raise ValueError('duplicate source/hash keys')
    if keys(mt)!=d3keys or keys(std)!=d3keys:
        raise ValueError('input keys or hashes differ')
    for i,r in enumerate(rows):
        if json.dumps(r['truth'],sort_keys=True)!=json.dumps(mt[i]['truth'],sort_keys=True):
            raise ValueError(f'truth mismatch in checkpoint {i}')
    by={}
    for mode in ('stable','flutter'):
        for db in (-18,-19,-20,-21,-22,-23):
            n=d3=d2=mtc=stdc=union_ref=union_d2=union_all=0
            for i,r in enumerate(rows):
                for t in r['truth']:
                    if (t['mode'],t['db'])!=(mode,db): continue
                    n+=1
                    d3hit=hit(t,r['d3']); d2hit=hit(t,mt[i]['deep'])
                    mthit=hit(t,mt[i]['mt']); stdhit=hit(t,std[i]['std'])
                    d3+=d3hit; d2+=d2hit; mtc+=mthit; stdc+=stdhit
                    union_ref+=mthit or stdhit
                    union_d2+=mthit or d2hit
                    union_all+=d3hit or mthit or stdhit
            if n!=100: raise ValueError(f'expected 100 signals per cell: {mode} {db}: {n}')
            by[(mode,db)]=(n,d3,d2,mtc,stdc,union_ref,union_d2,union_all)
    return by


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mt',default='data/probes.jsonl'); p.add_argument('--std',default='data/probes-std.jsonl')
    p.add_argument('--out-prefix',default='data/probe-d3')
    p.add_argument('--summary-only',action='store_true',help='summarize existing exclusive per-slot checkpoints')
    p.add_argument('--checkpoints',default='data/probe-d3-*.jsonl')
    a=p.parse_args(); mt, std=read(a.mt),read(a.std)
    if len(mt)!=50 or len(std)!=50: raise ValueError('expected 50 paired probe rows')
    if a.summary_only:
        dests=sorted(glob.glob(a.checkpoints))
        result=summarize(dests,mt,std)
    else:
        dests=[f'{a.out_prefix}-{i:02d}.jsonl' for i in range(50)]
        replay(mt,std,a.out_prefix)
        result=summarize(dests,mt,std)
    print(json.dumps({f'{m}:{db}':v for (m,db),v in result.items()},sort_keys=True))

if __name__=='__main__': main()
