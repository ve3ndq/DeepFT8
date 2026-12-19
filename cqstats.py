"""Aggregate paired FT8 decode slots and recurring CQ messages."""
from collections import defaultdict, deque


def _payload(text):
    return text.strip().removesuffix("  ?").rstrip()


def _cq(text):
    words = text.split()
    return text if len(words) >= 2 and words[0] == 'CQ' and '<' not in text else None


def summarize(rows):
    """Summarize chronological unique paired rows (bounded to the newest 5760)."""
    rows = list(rows)[-5760:]
    totals = dict(slots=len(rows), w=0, d=0, both=0, wOnly=0, dOnly=0,
                  wins=0, ties=0, losses=0)
    slots = deque(maxlen=20)
    groups = []
    active = defaultdict(list)
    for row in rows:
        w_hits = _hits(row.get("w", ()))
        d_hits = _hits(row.get("d", ()))
        ws, ds = set(w_hits), set(d_hits)
        overlap = ws & ds
        totals["w"] += len(ws); totals["d"] += len(ds); totals["both"] += len(overlap)
        totals["wOnly"] += len(ws - ds); totals["dOnly"] += len(ds - ws)
        if len(ds) > len(ws): totals["wins"] += 1
        elif len(ds) == len(ws): totals["ties"] += 1
        else: totals["losses"] += 1
        hits = []
        for text, hz in sorted((d_hits | w_hits).items(), key=lambda x: (x[1], x[0])):
            source = 'B' if text in overlap else 'W' if text in ws else 'D'
            hits.append(dict(text=text, hz=hz, source=source))
            level = row.get('snr', {}).get(text)
            if level is not None:
                hits[-1].update(snr=level, estimated=source == 'D')
            cq = _cq(text)
            if cq is None:
                continue
            dial = int(row["dial"])
            parity = int(row["epoch"]) // 15 % 2
            key = (cq, dial, parity)
            active[key] = [g for g in active[key] if row['epoch'] - g['last'] <= 120]
            candidates = [g for g in active[key] if abs(hz - g['hz']) <= 5]
            if not candidates:
                g = dict(text=cq, hz=hz, dial=dial, parity=parity, last=int(row["epoch"]), trail=[])
                groups.append(g)
                active[key].append(g)
            else:
                g = min(candidates, key=lambda x: (abs(hz-x["hz"]), x["last"]))

                g["last"] = int(row["epoch"])
            g["trail"].append(source)
        slots.append(dict(epoch=row["epoch"], w=len(ws), d=len(ds), both=len(overlap), hits=hits))
    def seq_stats(trail):
        return dict(n=len(trail), w=len(trail)-trail.count('D'),
                    d=len(trail)-trail.count('W'), both=trail.count('B'))
    repeat_groups = [g for g in groups if len(g["trail"]) >= 2]
    repeat = {k: sum(seq_stats(g["trail"])[k] for g in repeat_groups) for k in ("n", "w", "d", "both")}
    cqs = []
    for g in sorted(repeat_groups, key=lambda x: x["last"], reverse=True)[:150]:
        cqs.append(dict(text=g["text"], hz=g["hz"], dial=g["dial"], last=g["last"],
                        **seq_stats(g["trail"]), trail="".join(g["trail"])))
    return {**totals, "repeat": repeat, "cqs": cqs,
            "recent": list(reversed(slots))}


def _hits(items):
    result = {}
    for freq, _start, text in items:
        if 100 <= freq <= 3000:
            result.setdefault(_payload(text), freq)
    return result
