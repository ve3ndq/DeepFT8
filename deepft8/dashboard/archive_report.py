"""Read-only reconciliation of non-overlapping, sub-24h monitor sessions."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any


def combine(sessions):
    totals: dict[str,Any]={key:0 for key in ('slots','w','d','both','wOnly','dOnly','wins','ties','losses','errors','dropped')}
    totals['repeat']={key:0 for key in ('n','w','d','both')}
    end=None
    for r in sessions:
        if r['observed']-r['started']>=86400:
            raise ValueError('Rolling window: session totals are not lifetime totals')
        if end is not None and r['started']<end:
            raise ValueError('Overlapping sessions')
        if r['last'] is not None:
            end=r['last']+15
        if (r['slots']!=r['wins']+r['ties']+r['losses'] or r['w']!=r['both']+r['wOnly']
                or r['d']!=r['both']+r['dOnly']):
            raise ValueError('Inconsistent session')
        for k in totals:
            if k!='repeat':
                totals[k]+=r[k]
        for k in totals['repeat']:
            totals['repeat'][k]+=r['repeat'][k]
    totals['net']=totals['d']-totals['w']
    if totals['w']:
        totals['gain_pct']=round(100*totals['net']/totals['w'],2)
    repeat: dict[str,Any]=totals['repeat']
    if repeat['n']:
        for k in ('w','d'):
            repeat[k+'_pct']=round(100*repeat[k]/repeat['n'],2)
    return totals


def confirmation(rows):
    """Check independent single-decoder CQ observations against shared neighbours."""
    result={k:dict(total=0,shared_nearby=0,bracketed=0) for k in ('W','D')}
    joint={}
    solo=[]
    for started,t,dial,hits in rows:
        for hit in hits:
            text=hit['text']
            if not text.startswith('CQ ') or '<' in text:
                continue
            key=(started,dial,text)
            if hit['source']=='B':
                joint[key,t]=hit['hz']
            else:
                solo.append((key,t,hit))
    for key,t,hit in solo:
        offsets={dt for dt in (-120,-90,-60,-30,30,60,90,120)
                 if abs(joint.get((key,t+dt),float('inf'))-hit['hz'])<=5}
        bucket=result[hit['source']]
        bucket['total']+=1
        bucket['shared_nearby']+=int(bool(offsets))
        bucket['bracketed']+=int({-30,30}<=offsets)
    return result


def inspect(path):
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        db.execute('BEGIN')
        if db.execute('PRAGMA integrity_check').fetchall()!=[('ok',)]:
            raise ValueError('Damaged archive')
        sessions=[]
        for when,stats in db.execute('''SELECT observed,stats FROM snapshots JOIN
            (SELECT started,max(observed) AS observed FROM snapshots GROUP BY started)
            USING(started,observed) ORDER BY started'''):
            sessions.append(dict(json.loads(stats),observed=when))
        gaps=[]
        epochs=[]
        observations=[]
        for started,epoch,dial,w,d,both,raw in db.execute('SELECT started,epoch,dial,w,d,both,hits FROM slots ORDER BY epoch'):
            hits=json.loads(raw)
            observations.append((started,epoch,dial,hits))
            tags=[h['source'] for h in hits]
            if (set(tags)-set('WDB') or len(set(h['text'] for h in hits))!=len(tags)
                    or (len(tags)-tags.count('D'),len(tags)-tags.count('W'),tags.count('B'))!=(w,d,both)):
                raise ValueError('Inconsistent slot')
            if epoch%15 or (epochs and epoch<=epochs[-1]):
                raise ValueError('Bad slot timestamp')
            if epochs and epoch-epochs[-1]>15:
                gaps.append(dict(after=epochs[-1],before=epoch,missing=(epoch-epochs[-1])//15-1))
            epochs.append(epoch)
    combined=combine(sessions)
    return dict(sessions=sessions,combined=combined,detailed=len(epochs),
                aggregate_only=combined['slots']-len(epochs),gaps=gaps,
                exclusive_cq=confirmation(observations))


if __name__=='__main__':
    print(json.dumps(inspect(Path(__file__).resolve().parents[2]/'data/monitor/results.sqlite3'),indent=2))
