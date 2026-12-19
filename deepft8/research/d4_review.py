"""Reconcile offline D4 variants, using only matched reference checkpoints."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from deepft8.decoder import bench
from deepft8.research import d4_score
from deepft8.research import miss_audit
from deepft8.research import paired_rc13
from deepft8.research import residual_pass


def classify(hit,mt,std,contest,other,offset=()):
    for name,refs in [('MT',mt),('standard',std),('Contest',contest),('offset',offset),('repeat',other)]:
        if bench.match(hit,refs):
            return name
    return 'unverified'


def merge(row,cq):
    if (row['path'],row['sha256'])!=(cq['path'],cq['sha256']):
        raise ValueError('Unmatched CQ input')
    hits=row['added']+row['second']+cq['extra']
    return list({h[2]:h for h in reversed(hits)}.values())


def review(rows,cqrows):
    contest={}
    for file in Path('data/contest-rc13-run1').glob('field-*.jsonl'):
        row=json.loads(file.read_text())
        paired_rc13.verify_output(row)
        contest[row['wav_sha256']]=paired_rc13.hits(row)
    output=[]
    shifted={r['sha256']:r['offset'] for r in miss_audit.load('early-b')}
    for name,(mt,std) in d4_score.REFS.items():
        refs={r['path']:r['stable'] for r in miss_audit.load(mt)}
        standards={r['path']:r['standard'] for r in miss_audit.load(std)}
        d3={r['path']:sum(r['d3'],[]) for r in miss_audit.load(residual_pass.SETS[name])}
        subset=[r for r in rows if r['corpus']==name]
        cq=[r for r in cqrows if r['corpus']==name]
        expected={r['path']:r['sha256'] for r in subset}
        d4_score.validate(cq,expected)
        by_path={r['path']:r for r in cq}
        combined=[]
        for r in subset:
            path=r['path']
            extra=merge(r,by_path[path])
            combined.append(dict(path=path,corpus=name,sha256=r['sha256'],extra=extra,
                                 elapsed=r['retry_s']+by_path[path]['elapsed']))
            other=[h for p in refs if p!=path for h in refs[p]+standards[p]+d3[p]]
            for h in extra:
                branch='late' if h in r['added'] else 'second' if h in r['second'] else 'cq'
                label=classify(h,refs[path],standards[path],contest.get(r['sha256'],[]),other,
                               offset=shifted.get(r['sha256'],[]))
                output.append(dict(path=path,hit=h,corpus=name,branch=branch,evidence=label))
        for variant,inputs in [('residual',subset),('cq',cq),('union',combined)]:
            summary=d4_score.report(inputs,name)
            summary.pop('unverified_hits')
            print(name,variant,summary)
    print('Evidence by branch',Counter((r['branch'],r['evidence']) for r in output))
    print('Total',len(output),Counter(r['evidence'] for r in output))
    print('Unverified',[(r['path'],r['hit'][2]) for r in output if r['evidence']=='unverified'])
    times=[r['retry_s'] for r in rows if r['corpus']!='null']
    print('Retry p50,p95,max',np.percentile(times,[50,95,100]).round(3))
    return output


if __name__=='__main__':
    load=miss_audit.load
    rows=load('d4-field-1615')+load('d4-busy-1615')
    cq=load('d4-cq-1615')
    review(rows,cq)
    for inputs in [rows,cq]:
        print('Controls',d4_score.report(inputs,'null'))
