"""Read-only D4 validation. A report never changes the live decoder."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import wave

from deepft8.dashboard import monitor_archive, trial


def controls(path):
    seen = set()
    bad = []
    with path.open() as source:
        for i, line in enumerate(source):
            if not line.endswith('\n'):
                break  # active writer, not a finished checkpoint
            row = json.loads(line)
            if i >= 1000 or row['i'] != i or row['seed'] != 99120+i or row['sha256'] in seen:
                raise ValueError('Invalid control sequence')
            seen.add(row['sha256'])
            if row['d'] or row['extra']:
                bad.append(i)
    return dict(slots=len(seen), complete=len(seen) == 1000, nonempty=bad)


def audit_case(root, epoch, item):
    if item.get('file') != f'dev-{epoch}.wav' or not item.get('misses'):
        return None
    return dict(path=str(root/item['file']), sha256=item['sha256'], corpus='development',
                expected=set(item['baseline']), misses=item['misses'])


def audit(started, limit):
    from collections import Counter
    from deepft8.research.miss_audit import inspect_slot
    root = monitor_archive.ROOT
    with closing(sqlite3.connect((root/'results.sqlite3').as_uri()+'?mode=ro', uri=True)) as db:
        entries = db.execute('SELECT epoch,details FROM experiments WHERE started=? ORDER BY epoch',
                             (started,)).fetchall()
    cases = [case for epoch, raw in entries
             if (case := audit_case(root/'d4', epoch, json.loads(raw)))]
    return dict(Counter(result['category'] for case in cases[:limit]
                        for result in inspect_slot(case)['results']))


def session(started=None):
    root = monitor_archive.ROOT
    with closing(sqlite3.connect((root/'results.sqlite3').as_uri()+'?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        if started is None:
            started = db.execute('SELECT max(started) FROM experiments').fetchone()[0]
        if started is None:
            raise ValueError('No trial yet')
        result = trial.report(db, started)
        stats = json.loads(db.execute('SELECT stats FROM snapshots WHERE started=? ORDER BY observed DESC LIMIT 1',
                                      (started,)).fetchone()[0])
        entries = db.execute('SELECT epoch,details FROM experiments WHERE started=?', (started,)).fetchall()
        paired = db.execute('SELECT count(*) FROM slots WHERE started=?', (started,)).fetchone()[0]
    checked = 0
    for epoch, raw in entries:
        item = json.loads(raw)
        if 'file' not in item:
            continue
        if item['file'] not in (f'dev-{epoch}.wav', f'holdout-{epoch}.wav'):
            raise ValueError('Invalid recording filename')
        with wave.open(str(root/'d4'/item['file'])) as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) != (1,2,12000,180000):
                raise ValueError('Invalid PCM format')
            if hashlib.sha256(wav.readframes(180000)).hexdigest() != item['sha256']:
                raise ValueError('Recording changed')
        checked += 1
    result.update(started=started, paired=paired, saved_verified=checked,
                  missing_trials=paired-len(entries), errors=stats['errors'],
                  dropped=stats['dropped'], capture_errors=stats['captureErrors'])
    result['live_pass'] = (result['longest'] >= 120 and result['p95'] < 10 and not any(
        result[k] for k in ('missing_trials','errors','dropped','capture_errors')))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--started', type=int)
    parser.add_argument('--controls', type=Path)
    parser.add_argument('--audit', type=int, default=0, help='Replay up to N development slots')
    args = parser.parse_args()
    out = dict(live=session(args.started))
    if args.audit > 0:
        out['offline_misses'] = audit(out['live']['started'], args.audit)
    if args.controls:
        out['controls'] = controls(args.controls)
    print(json.dumps(out, indent=2))
