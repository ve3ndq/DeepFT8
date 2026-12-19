"""Paired, resumable replay harness for saved field slots and labelled probes."""
import argparse, hashlib, json, os, tempfile, time, wave
from pathlib import Path


def _rows(root,name):
    return [json.loads(x) for x in (Path(root)/'data'/f'{name}.jsonl').read_text().splitlines() if x.strip()]


def _pcm(path):
    import subprocess
    return subprocess.check_output(['ffmpeg','-loglevel','error','-i',str(path),'-ar','12000','-ac','1','-f','s16le','-'])


def _wav(path,pcm):
    with wave.open(str(path),'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(12000); w.writeframes(pcm)


def _probe_pcm(root,row):
    from deepft8.research import inject
    import numpy as np
    source=_pcm(Path(root)/row['path'])
    if hashlib.sha256(source).hexdigest()!=row['sha256']: raise ValueError(f'source hash mismatch: {row["path"]}')
    pcm,truth=inject.mix(np.frombuffer(source,dtype='<i2'),row['seed'])
    pcm=pcm.astype('<i2',copy=False).tobytes()
    truth=json.loads(json.dumps(truth))
    if hashlib.sha256(pcm).hexdigest()!=row['mixed_sha256']: raise ValueError(f'mixed hash mismatch: {row["path"]}')
    if json.dumps(truth,sort_keys=True)!=json.dumps(row['truth'],sort_keys=True): raise ValueError(f'truth mismatch: {row["path"]}')
    return source,pcm,truth


def _field_rows(root):
    from deepft8.research import field
    names=('evening-mt','evening-std','evening-pair','busy302','standard-b','d3-b','check-b','early-b','fresh302','standard-f','d3-f','check-f','continuous-ref','continuous-01')
    g={n:field.load(str(Path(root)/'data'/f'{n}.jsonl')) for n in names}
    return (field.join(*(g[n] for n in ('evening-mt','evening-std','evening-pair')))
            +field.join(*(g[n] for n in ('busy302','standard-b','d3-b','check-b','early-b')))
            +field.join(*(g[n] for n in ('fresh302','standard-f','d3-f','check-f')))
            +field.join(g['continuous-ref'],g['continuous-01']))


def build_jobs(root=Path('.')):
    root=Path(root); jobs=[]
    for r in _field_rows(root):
        p=root/r['path']; pcm=_pcm(p); digest=hashlib.sha256(pcm).hexdigest()
        if digest!=r['sha256']: raise ValueError(f'input hash mismatch: {r["path"]}')
        epoch=p.stem if p.stem.isdigit() else ''
        sid=f'field-{epoch or hashlib.sha256(r["path"].encode()).hexdigest()[:12]}'
        d3=r.get('d3',[])
        # Keep D3 payload exactly as present: continuous saved D3 has its own paired file.
        jobs.append(dict(kind='field',slot_id=sid,wav=str(p),wav_sha256=digest,pcm=pcm,
                         truth_source='saved-field',truth=[x[2] for x in r.get('stable',[])],baseline=r.get('stable',[]),
                         standard=r.get('standard',[]),d3=d3))
    probes,std=_rows(root,'probes'),_rows(root,'probes-std')
    if len(probes)!=50 or len(std)!=50: raise ValueError('expected 50 paired probe records')
    bypath={r['path']:r for r in std}
    if len(bypath)!=50: raise ValueError('duplicate probe reference keys')
    for i,r in enumerate(probes):
        s=bypath.get(r['path'])
        if not s or r['mixed_sha256']!=s.get('mixed_sha256'): raise ValueError(f'probe input mismatch {i}')
        source,pcm,truth=_probe_pcm(root,r)
        saved_path=root/'data'/f'probe-d3-{i:02d}.jsonl'
        saved=[json.loads(x) for x in saved_path.read_text().splitlines() if x.strip()]
        if len(saved)!=1: raise ValueError(f'D3 checkpoint row count mismatch: {saved_path}')
        d3=saved[0]
        if (d3.get('path'),d3.get('sha256'),d3.get('mixed_sha256'))!=(r['path'],r['sha256'],r['mixed_sha256']):
            raise ValueError(f'D3 checkpoint source/hash mismatch: {saved_path}')
        if json.dumps(d3.get('truth'),sort_keys=True)!=json.dumps(truth,sort_keys=True): raise ValueError(f'D3 checkpoint truth mismatch: {saved_path}')
        jobs.append(dict(kind='probe',slot_id=f'probe-{i:02d}',wav=str(root/r['path']),wav_sha256=r['sha256'],
                         mixed_sha256=r['mixed_sha256'],truth=truth,truth_source='probes.jsonl',seed=r['seed'],
                         source_pcm=source,pcm=pcm,baseline=s.get('std',[]),mt=r.get('mt',[]),d3_saved=d3.get('d3',[]),probe_source=r['path']))
    if len(jobs)!=149 or len({j['slot_id'] for j in jobs})!=149: raise ValueError('expected 149 unique jobs')
    return jobs


def _texts(rows):
    return {str(x[2]) if isinstance(x,(list,tuple)) and len(x)>2 else str(x) for x in rows}


def score_messages(baseline,contest):
    a=_texts(baseline); b=_texts(contest); common=a&b
    return {'baseline':len(a),'contest':len(b),'overlap':len(common),'misses':sorted(a-b),'wins':sorted(b-a),
            'ties':int(len(a)==len(b)),'losses':int(len(b)<len(a)),'baseline_wins':len(a-b),'contest_wins':len(b-a)}


def read_checkpoint(path,job):
    rows=[json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    if len(rows)!=1: raise ValueError(f'checkpoint must contain one row: {path}')
    row=rows[0]
    for k in ('slot_id','wav','wav_sha256','truth_source','truth','mixed_sha256'):
        if row.get(k)!=job.get(k): raise ValueError(f'checkpoint {k} mismatch: {path}')
    return row


def _recoveries(truth,hits):
    from deepft8.research import replay_d3
    hits=[(m['hz'],m['start'],m['text']) if isinstance(m,dict) else m for m in hits]
    return {m:{str(db):sum(replay_d3.hit(t,hits) for t in truth if t['mode']==m and t['db']==db)
               for db in (-18,-19,-20,-21,-22,-23)} for m in ('stable','flutter')}


def run_job(job,output,decode=None,tmpdir=None):
    if decode is None:
        from deepft8.research.contest_cli import decode
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists(): raise FileExistsError(output)
    start=time.perf_counter()
    with tempfile.TemporaryDirectory(dir=tmpdir) as td:
        basename=job.get('probe_source',job['wav'])
        ip=Path(td)/Path(basename).name; _wav(ip,job.get('pcm',b'\0\0'*180000)); result=decode(str(ip))
    texts=sorted({str(m['text']) for m in result['messages']})
    row={k:job[k] for k in ('kind','slot_id','wav','wav_sha256','truth_source','truth')}
    row.update(mixed_sha256=job.get('mixed_sha256'),messages=result['messages'],raw=result.get('raw',''),seconds=result['seconds'],
               elapsed_s=time.perf_counter()-start,score=score_messages(job.get('baseline',[]),texts))
    if job['kind']=='probe': row.update(seed=job['seed'],mt_recovery=_recoveries(job['truth'],job['mt']),contest_recovery=_recoveries(job['truth'],result['messages']))
    data=(json.dumps(row,sort_keys=True)+'\n').encode(); fd,tmp=tempfile.mkstemp(prefix=output.name+'.',suffix='.tmp',dir=output.parent)
    try:
        with os.fdopen(fd,'wb') as f: f.write(data); f.flush(); os.fsync(f.fileno())
        os.link(tmp,output)  # exclusive atomic publish; no visible file until decode and write succeed
    finally:
        try: os.unlink(tmp)
        except FileNotFoundError: pass
    return row


def summarize_field(root):
    from deepft8.decoder import tracking
    from deepft8.research import analysis_ft8
    rows=_field_rows(root)
    d3=mt=standard=union=0
    for r in rows:
        hits=r.get('d3',[])
        if hits and isinstance(hits[0],list) and hits[0] and isinstance(hits[0][0],(list,tuple)): hits=sum(hits,[])
        ds=tracking.texts(hits); ms=tracking.texts(r.get('stable',[])); ss=tracking.texts(r.get('standard',[]))
        d3+=len(ds); mt+=len(ms); standard+=len(ss); union+=len(ms|ss)
    got=(d3,mt,standard,union); expected=(2763,2553,2498,2634)
    if got!=expected: raise ValueError(f'field totals mismatch {got} != {expected}')
    # Genuine aggregate comparison for D3, not D2/deep or iterative rounds.
    normalized=[]
    for r in rows:
        x=dict(r); x['contest_d3']=x.get('d3',[])
        if x['contest_d3'] and isinstance(x['contest_d3'][0],list) and x['contest_d3'][0] and isinstance(x['contest_d3'][0][0],(list,tuple)): x['contest_d3']=sum(x['contest_d3'],[])
        x['d3']=[x['contest_d3']]
        normalized.append(x)
    comparison=analysis_ft8.compare(normalized,'d3')
    comparison['d3']=comparison.pop('deep')  # analysis_ft8 uses the generic key name for the selected column
    return {'slots':len(rows),'d3':d3,'mt':mt,'standard':standard,'union':union,'comparison':comparison}


def summarize(jobs,outdir,root='.'):
    rows=[read_checkpoint(Path(outdir)/(j['slot_id']+'.jsonl'),j) for j in jobs]
    return {'slots':len(rows),'field_slots':sum(r['kind']=='field' for r in rows),'probe_slots':sum(r['kind']=='probe' for r in rows),
            'seconds':sum(r.get('seconds',0) for r in rows),'field':summarize_field(root),
            'probe_recoveries':[{'slot_id':j['slot_id'],'mt':_recoveries(j['truth'],j['mt']),'standard':_recoveries(j['truth'],j['baseline']),
                                 'd3_saved':_recoveries(j['truth'],j['d3_saved']),
                                 'contest':next(r.get('contest_recovery') for r in rows if r['slot_id']==j['slot_id'])} for j in jobs if j['kind']=='probe']}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',default='.'); p.add_argument('--outdir',default='contest-results')
    p.add_argument('--dry-run',action='store_true'); p.add_argument('--summary-only',action='store_true'); a=p.parse_args(argv)
    jobs=build_jobs(Path(a.root))
    if a.dry_run: print(json.dumps({'field_slots':99,'probe_slots':50,'jobs':149,'probe_mixes_regenerated':50,'paired':True},indent=2)); return
    if a.summary_only: print(json.dumps(summarize(jobs,a.outdir,a.root),indent=2)); return
    from deepft8.research.contest_cli import decode
    Path(a.outdir).mkdir(parents=True,exist_ok=True)
    for j in jobs:
        out=Path(a.outdir)/(j['slot_id']+'.jsonl')
        if out.exists(): read_checkpoint(out,j); continue
        run_job(j,out,decode=decode); print(out,flush=True)

if __name__=='__main__': main()
