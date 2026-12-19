"""Offline Markdown report for completed rc13 contest checkpoints."""
import argparse
import math
from deepft8.research.paired_rc13 import paired_field, probe_cells, verify_output, report, render

from deepft8.research import contest_bench


def profile_text():
    from deepft8.research import contest_cli
    return ' '.join(contest_cli.ENSEMBLE_OPTIONS)


def field_texts(rows, key):
    out = set()
    for row in rows:
        hits = row.get(key, [])
        if key == 'd3' and hits and isinstance(hits[0], (list, tuple)) and hits[0] and isinstance(hits[0][0], (list, tuple)):
            hits = sum(hits, [])
        for hit in hits:
            if isinstance(hit, dict):
                out.add(str(hit['text']))
            elif isinstance(hit, (list, tuple)) and len(hit) > 2:
                out.add(str(hit[2]))
            else:
                out.add(str(hit))
    return out


def field_metrics(rows):
    d3, mt, std = (field_texts(rows, k) for k in ('d3', 'stable', 'standard'))
    ref = mt | std
    return {'d3': len(d3), 'mt': len(mt), 'standard': len(std), 'reference_union': len(ref),
            'd3_exclusive': len(d3-ref), 'mt_exclusive': len(mt-std),
            'standard_exclusive': len(std-mt), 'd3_vs_reference_overlap': len(d3&ref)}


def validate_checkpoint(path, job):
    row = contest_bench.read_checkpoint(path, job)
    raw = row.get('raw', '')
    if '<DecodeFinished>' not in raw:
        raise ValueError(f'missing decoder completion marker: {path}')
    from deepft8.research import contest_cli
    reparsed = contest_cli.parse_output(raw, row.get('seconds', 0))
    if reparsed['messages'] != row.get('messages'):
        raise ValueError(f'raw/messages mismatch: {path}')
    if row.get('elapsed_s') is None:
        raise ValueError(f'missing wall time: {path}')
    return row


def crossing(levels, scores, threshold=.5):
    for i in range(len(levels)-1):
        a,b=scores[i:i+2]
        if a != b and a >= threshold >= b:
            return levels[i] + (levels[i+1]-levels[i])*(a-threshold)/(a-b)
    return None


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    pos = (len(values)-1)*p
    lo = math.floor(pos); hi = math.ceil(pos)
    return values[lo] + (values[hi]-values[lo])*(pos-lo)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='.'); p.add_argument('--outdir',default='data/contest-rc13-run1')
    p.add_argument('--controls',default='data/contest-rc13-controls')
    p.add_argument('--partial', action='store_true', help='list and exclude missing checkpoints')
    a=p.parse_args(argv)
    print(render(report(a.root,a.outdir,a.controls,a.partial)))

if __name__=='__main__': main()
