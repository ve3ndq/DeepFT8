"""Score only completed paired replays. No radio or decoder invocation."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from deepft8.decoder import bench
from deepft8.research import contest_bench as cb
from deepft8.research import contest_cli
from deepft8.research import controls
from deepft8.decoder import tracking
from deepft8.research import inject
from deepft8.research import analysis_ft8


def threshold(scores):
    """A unique descending crossing or a contiguous plateau, no extrapolation."""
    if len(scores)!=len(inject.DB): raise ValueError('incomplete SNR grid')
    exact=[i for i,value in enumerate(scores) if value==.5]
    if exact:
        a,b=exact[0],exact[-1]
        if (b-a+1!=len(exact) or any(x<.5 for x in scores[:a])
                or any(x>.5 for x in scores[b+1:])):
            return None
        return inject.DB[b],inject.DB[a]
    if any(a<.5<b for a,b in zip(scores,scores[1:])): return None
    for i,(a,b) in enumerate(zip(scores,scores[1:])):
        if a>.5>b:
            t=inject.DB[i]+(inject.DB[i+1]-inject.DB[i])*(a-.5)/(a-b)
            return t,t
    return None


def gain_summary(slots):
    """Resample complete background recordings; preserve simultaneous probes."""
    data=np.asarray(slots)
    def estimate(total):
        d,c=[threshold(total[:,k]/total[:,0]) for k in (1,3)]
        gain=None if d is None or c is None else (c[0]-d[1],c[1]-d[0])
        return d,c,gain
    d,c,gain=estimate(data.sum(0))
    rng=np.random.default_rng(65731)
    estimates=[]
    for idx in rng.integers(len(data),size=(2000,len(data))):
        g=estimate(data[idx].sum(0))[2]
        if g is not None: estimates.append(g)
    bounds=None
    if estimates:
        lo,hi=np.array(estimates).T
        bounds=[round(float(np.percentile(lo,2.5)),2),round(float(np.percentile(hi,97.5)),2)]
    return dict(d3=d,contest=c,gain=gain,interval=bounds,valid=len(estimates))


def verify_output(row):
    raw=row['raw']
    if raw.count('<DecodeFinished>')!=1 or re.findall(r'<rxm>\s*(\d+)',raw)!=['5']:
        raise ValueError('incomplete or wrong Contest profile')
    if not 0<row['seconds']<float('inf') or contest_cli.parse_output(raw,row['seconds'])['messages']!=row['messages']:
        raise ValueError('invalid timing or inconsistent raw Contest output')


def hits(row):
    return [(m['hz'],m['start'],m['text']) for m in row['messages']]


def paired_field(pairs,strict=False):
    def texts(rows):
        return tracking.texts([(f,t,m) for f,t,m in rows if not strict or (0<=t<=2.36 and '<' not in m)])
    total=Counter()
    for j,r in pairs:
        raw=sum(j['d3'],[])
        d,c,m,s=map(texts,(raw,hits(r),j['baseline'],j['standard']))
        ref=m|s
        total.update(slots=1,d3=len(d),mt=len(m),standard=len(s),union=len(ref),contest=len(c),
                     both=len(d&c),d3_only=len(d-c),contest_only=len(c-d),wins=int(len(d)>len(c)),
                     ties=int(len(d)==len(c)),losses=int(len(d)<len(c)),d3_unique=len(d-c-ref),
                     contest_unique=len(c-d-ref),all_systems=len(d|c|ref),
                     d3_supported=len({bench.payload(x[2]) for x in raw if bench.payload(x[2]) in d-c and bench.match(x,j['baseline']+j['standard'])}),
                     contest_supported=len({bench.payload(x[2]) for x in hits(r) if bench.payload(x[2]) in c-d and bench.match(x,j['baseline']+j['standard'])}))
    return dict(total)


def probe_cells(pairs):
    cells=defaultdict(lambda:[0,0,0,0])
    for j,r in pairs:
        options=(j['d3_saved'],j['baseline']+j['mt'],hits(r))
        for t in j['truth']:
            cell=cells[t['mode'],t['db']]
            cell[0]+=1
            for k,rows in enumerate(options,1):
                cell[k]+=int(bench.match(t['hit'],rows))
    return dict(cells)


def partition(pairs):
    if len({j['wav_sha256'] for j,r in pairs})!=len(pairs):
        raise ValueError('duplicate probe background')
    result=defaultdict(lambda:[0]*5)
    for j,r in pairs:
        c=hits(r)
        for t in j['truth']:
            d3=bench.match(t['hit'],j['d3_saved'])
            contest=bench.match(t['hit'],c)
            cells=result[t['mode']]
            cells[0]+=1
            cells[1+2*int(not d3)+int(not contest)]+=1
    return dict(result)


def evidence(pairs,residuals):
    """Never count a repeat by the same decoder as independent evidence."""
    records=[]
    slots=[(j['slot_id'],sum(j['d3'],[]),hits(r),j['baseline']+j['standard']) for j,r in pairs]
    for sid,d,c,ws in slots:
        for label,a,b,index in [('D3',d,c,2),('Contest',c,d,1)]:
            other=[x for s in slots if s[0]!=sid for x in s[3]+s[index]]
            extras=tracking.texts(a)-tracking.texts(b)
            for f,t,m in a:
                text=bench.payload(m)
                if not 100<=f<=3000 or text not in extras: continue
                extras.remove(text)
                support='unverified'
                if '<' in text: support='unresolved'
                else:
                    for name,ref in [('WSJT-X',ws),('residual',residuals.get(sid,[])),('other slot',other)]:
                        if bench.match((f,t,m),ref):
                            support=name
                            break
                records.append(dict(slot=sid,decoder=label,hz=f,start=t,message=text,support=support))
    return records


def negatives(root,folder,jobs):
    rows=cb._rows(root,'d3-shuffle')
    sources={j['wav_sha256']:j['source_pcm'] for j in jobs if j['kind']=='probe'}
    if len(rows)!=50 or len(sources)!=50 or set(sources)!={r['sha256'] for r in rows}:
        raise ValueError('unpaired shuffled sources')
    totals=[0,0]
    for i,r in enumerate(rows):
        c=json.loads((folder/f'{i:02d}.json').read_text())
        x=np.frombuffer(sources[r['sha256']],dtype='<i2')
        digest=hashlib.sha256(controls.scramble(x,99120+i)).hexdigest()
        if (i,r['sha256'],digest)!=(c['index'],c['source'],c['mixed_sha256']):
            raise ValueError('control hash mismatch')
        verify_output(c)
        totals[0]+=len(r['shuffle']); totals[1]+=len(c['messages'])
    return totals


def report(root,outdir,controls_dir,partial=False):
    jobs=cb.build_jobs(Path(root))
    labels={}
    for name in ('evening-mt','busy302','fresh302','continuous-ref'):
        for r in cb._rows(root,name):
            if r['sha256'] in labels: raise ValueError('duplicate field PCM')
            labels[r['sha256']]=name
    if len(labels)!=99: raise ValueError('incomplete field manifests')
    groups=defaultdict(list); probes=[]; missing=[]
    for j in jobs:
        path=Path(outdir)/(j['slot_id']+'.jsonl')
        if partial and not path.exists():
            missing.append(j['slot_id']); continue
        r=cb.read_checkpoint(path,j)
        verify_output(r)
        if j['kind']!=r['kind'] or not r.get('elapsed_s',0)>0: raise ValueError(path)
        if j['kind']=='field':
            groups[labels[j['wav_sha256']]].append((j,r))
            groups['All'].append((j,r))
        else:
            probes.append((j,r))
    cells=probe_cells(probes)
    if probes and (len(cells)!=12 or any(v[0]!=2*len(probes) for v in cells.values())):
        raise ValueError('unbalanced probes')
    seconds=[r['elapsed_s'] for j,r in groups.get('All',[])]
    single=[probe_cells([p]) for p in probes]
    gains={m:gain_summary([[s[m,d] for d in inject.DB] for s in single])
           for m in ('stable','flutter')} if probes else {}
    intervals={}
    for label,pairs in groups.items():
        per=[paired_field([p]) for p in pairs]
        intervals[label]=analysis_ft8.interval([[v['contest'],v['d3']] for v in per],4)
    checks={'field-'+Path(v['path']).stem:v['check'] for v in cb._rows(root,'evening-pair')}
    audit=evidence(groups.get('evening-mt',[]),checks)
    return dict(missing=missing,gains=gains,intervals=intervals,audit=audit,partition=partition(probes),field={k:paired_field(v) for k,v in groups.items()},
                strict={k:paired_field(v,True) for k,v in groups.items()},
                seconds=seconds,probes=len(probes),cells=cells,controls=negatives(root,Path(controls_dir),jobs))


def render(data):
    lines=['# DeepFT8 D3 vs JTDX Contest v3.0.0-rc13 (prerelease)', '',
           'Offline, no cross-slot priors. Contest: `jtdxjt9 '+' '.join(contest_cli.ENSEMBLE_OPTIONS)+'`. WSJT-X 3.0.2 MT and standard, depth 3.',
           f"Missing checkpoints: {len(data['missing'])} of 149. Only matched recordings counted. No imputation.",
           'Unique decoded texts per slot, 100–3000 Hz. W/T/L is D3 versus Contest. Exclusives are not verified transmissions.']
    for name,title in [('field','All decoded texts'),('strict','Full frames, 0–2.36 s, no bracketed calls')]:
        lines.extend(['','## '+title,'','| Source | Slots | MT | Std | MT∪Std | D3 | Contest | Both | D3 only vs Contest | Contest only vs D3 | W/T/L |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|'])
        for label,row in data[name].items():
            lines.append(('| '+label+' | {slots} | {mt} | {standard} | {union} | {d3} | {contest} | {both} | {d3_only} | {contest_only} | {wins}/{ties}/{losses} |').format(**row))
    if data['seconds']:
        med,p95=np.percentile(data['seconds'],[50,95]); over=sum(t>15 for t in data['seconds'])
        lines.extend(['',f'Contest elapsed median {med:.2f} s, p95 {p95:.2f} s; {over} above 15 s. Shared machine; not a controlled speed comparison.',
                      'WSJT-X same-slot matches (text, <3 Hz and <0.4 s) among pair exclusives: D3 {d3_supported}, Contest {contest_supported}.'.format(**data['field']['All'])])
        for k,v in data['intervals'].items():
            lines.append(f'\n{k}: D3 change vs Contest, 95% moving-block bootstrap range (four slots): {v[0]:+.2f}% to {v[1]:+.2f}%.')
    if data['audit']:
        lines.extend(['','## Evening X6200 exclusives','',
                      'First match only: WSJT-X original, WSJT-X standard after subtracting MT signals, then another slot using a different decoder. Repeats do not validate a specific transmission.',
                      '', '| Decoder | WSJT-X | Residual | Other slot | Unverified | Unresolved |','|---|---:|---:|---:|---:|---:|'])
        for name in ('D3','Contest'):
            counts=Counter(r['support'] for r in data['audit'] if r['decoder']==name)
            lines.append('| '+name+' | '+' | '.join(str(counts[k]) for k in ('WSJT-X','residual','other slot','unverified','unresolved'))+' |')
    lines.extend(['',f"## Synthetic targets on {data['probes']} recorded backgrounds",'',
                  'SNR refers to added white noise in 2500 Hz, not total interference or receiver sensitivity.',
                  '', '| Model | dB | Targets | D3 | MT∪Std | Contest |','|---|---:|---:|---:|---:|---:|'])
    for (mode,db),cell in sorted(data['cells'].items()):
        lines.append('| '+' | '.join(map(str,[mode,db,*cell]))+' |')
    def fmt(x):
        if x is None: return 'unresolved'
        return f'{x[0]:.2f}' if x[0]==x[1] else f'{x[0]:.2f} to {x[1]:.2f}'
    lines.extend(['','50% recovery, linear interpolation (1 dB grid). Gain = Contest minus D3 threshold. Intervals resample entire recordings; unbracketed or ambiguous replicates omitted.', '',
                  '| Model | D3 dB | Contest dB | Gain dB | Conditional 95% range | Valid / 2000 |','|---|---:|---:|---:|---:|---:|'])
    for m,v in data['gains'].items():
        lines.append('| '+' | '.join([m]+[fmt(v[k]) for k in ('d3','contest','gain','interval')]+[str(v['valid'])])+' |')
    lines.extend(['','| Model | Targets | Both | D3 only | Contest only | Neither |','|---|---:|---:|---:|---:|---:|'])
    for m,v in data['partition'].items():
        lines.append('| '+m+' | '+' | '.join(map(str,v))+' |')
    lines.extend(['', '50 paired block-shuffled controls: D3 %d, Contest %d outputs. Not a false-alarm probability.'%tuple(data['controls'])])
    if data['missing']: lines.extend(['','Missing IDs: '+', '.join(data['missing'])])
    return '\n'.join(lines)+'\n'
