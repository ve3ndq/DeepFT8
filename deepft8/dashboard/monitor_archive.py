"""Archive the running monitor's public results without restarting the receiver."""
import http.client
from deepft8.x6200.station import HOST
import json
import os
from pathlib import Path
import sqlite3
import time

ROOT = Path(__file__).resolve().parents[2] / 'data' / 'monitor'


def connect(path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.exists():
        path.touch(mode=0o600, exist_ok=False)
    db = sqlite3.connect(path, timeout=4)
    db.execute('PRAGMA synchronous=FULL')
    db.executescript('''
        CREATE TABLE IF NOT EXISTS snapshots(
            started INTEGER, observed INTEGER, last INTEGER, stats TEXT,
            PRIMARY KEY(started,observed));
        CREATE TABLE IF NOT EXISTS slots(
            started INTEGER, epoch INTEGER, dial INTEGER, w INTEGER, d INTEGER,
            both INTEGER, hits TEXT, PRIMARY KEY(started,epoch));
        CREATE TABLE IF NOT EXISTS experiments(
            started INTEGER, epoch INTEGER, details TEXT NOT NULL,
            PRIMARY KEY(started,epoch));
        CREATE TABLE IF NOT EXISTS onboard(
            started INTEGER, epoch INTEGER, matrix TEXT NOT NULL,
            PRIMARY KEY(started,epoch));
        CREATE TABLE IF NOT EXISTS cq_versions(
            started INTEGER, first_seen INTEGER, details TEXT,
            PRIMARY KEY(started,details));
    ''')
    return db


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)


def save(db, data):
    started, now = data['started'], data['now']
    stats = {k:v for k,v in data.items() if k not in ('recent','cqs','now')}
    if 'three' in stats:
        stats['three'] = {k:v for k,v in stats['three'].items() if k != 'groups'}
    if 'four' in stats:
        stats['four'] = {k:v for k,v in stats['four'].items() if k != 'groups'}
    encoded = encode(stats)
    with db:
        old = db.execute('SELECT stats FROM snapshots WHERE started=? ORDER BY observed DESC LIMIT 1',
                         (started,)).fetchone()
        if old != (encoded,):
            db.execute('INSERT INTO snapshots VALUES (?,?,?,?)', (started, now, data['last'], encoded))
        for row in data['recent']:
            sources = [hit['source'] for hit in row['hits']]
            if (set(sources)-set('WDB') or sources.count('B') != row['both'] or
                    len(sources)-sources.count('D') != row['w'] or
                    len(sources)-sources.count('W') != row['d']):
                raise ValueError('Hit count mismatch')
            entry = (started,row['epoch'],data['dial'],row['w'],row['d'],row['both'],encode(row['hits']))
            prior = db.execute('SELECT * FROM slots WHERE started=? AND epoch=?',entry[:2]).fetchone()
            if prior is None:
                db.execute('INSERT INTO slots VALUES (?,?,?,?,?,?,?)', entry)
            elif entry != prior:
                raise ValueError('Conflicting slot')
            if 'trial' in row:
                details = encode(row['trial'])
                saved = db.execute('SELECT details FROM experiments WHERE started=? AND epoch=?', entry[:2]).fetchone()
                if saved is None:
                    db.execute('INSERT INTO experiments VALUES (?,?,?)', (*entry[:2], details))
                elif saved != (details,):
                    raise ValueError('Conflicting D4 trial')
            if 'matrix' in row:
                matrix = encode(row['matrix'])
                stored = db.execute('SELECT matrix FROM onboard WHERE started=? AND epoch=?', entry[:2]).fetchone()
                if stored is None:
                    db.execute('INSERT INTO onboard VALUES (?,?,?)', (*entry[:2], matrix))
                elif stored != (matrix,):
                    raise ValueError('Conflicting onboard slot')
        if old != (encoded,):
            db.executemany('INSERT OR IGNORE INTO cq_versions VALUES (?,?,?)',
                           ((started,now,encode(cq)) for cq in data['cqs']))
    return old != (encoded,)


def fetch():
    conn = http.client.HTTPConnection(HOST,8798,timeout=8)
    try:
        conn.request('GET','/api?minutes=0')
        response = conn.getresponse()
        if response.status != 200:
            raise ConnectionError(response.status)
        return json.loads(response.read(8*1024*1024))
    finally:
        conn.close()


def main():
    os.umask(0o077)
    db = connect(ROOT/'results.sqlite3')
    initial = ROOT/'initial.json'
    if initial.exists() and not db.execute('SELECT 1 FROM snapshots LIMIT 1').fetchone():
        save(db,json.loads(initial.read_text()))
    failed = False
    while True:
        try:
            data = fetch()
            changed = save(db,data)
            if changed or failed:
                print('Archived',data['last'],data['slots'],flush=True)
            failed = False
        except (OSError, http.client.HTTPException, sqlite3.Error, ValueError, KeyError) as exc:
            if not failed:
                print('Archive retry',int(time.time()),type(exc).__name__,flush=True)
            failed = True
        time.sleep(5)


if __name__ == '__main__':
    main()
