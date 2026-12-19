# Field audit (saved recordings)

These are message-yield comparisons, **not calibrated sensitivity measurements**. Received message counts do not establish a dB threshold or false-alarm rate. No DSP was rerun.

| Corpus | Slots | MT / standard / union / D3 | Extra / missed | Win/tie/loss | D3 time p50/p95/max |
|---|---:|---:|---:|---:|---|
| Evening paired | 33 | 838 / 823 / 870 / 921 | 107 / 24 | 29/3/1 | 6.77/8.26/9.19 s |
| Crowded busy302 | 38 | 1089 / 1056 / 1116 / 1147 | 105 / 47 | 25/8/5 | 7.12/8.84/9.81 s |
| Earlier X6200 fresh302 | 12 | 320 / 319 / 332 / 349 | 35 / 6 | 11/1/0 | 7.77/8.97/9.00 s |
| Continuous | 16 | 306 / 300 / 316 / 346 | — | — | 5.41–6.97 s after slot |

Extras are decoder outputs, not additional distinct stations. Saved same-slot / other-slot / unverified / unresolved evidence counts: evening 31 / 42 / 33 / 1; busy302 56 / 22 / 17 / 10; fresh302 13 / 9 / 13 / 0; continuous 10 / 13 / 24 / 1. Busy302's same-slot evidence uses standard/check/early comparisons; continuous has no check column, so its evidence is standard-only. These categories are not ground truth. Captured count benefit does not equal calibrated sensitivity gain.

Full-frame resolved text totals (start time 0–2.36 s, no unresolved hash), in MT / standard / MT∪standard / D3 order: evening 811 / 800 / 842 / 881; busy302 851 / 823 / 873 / 883; fresh302 310 / 310 / 322 / 338; continuous 299 / 293 / 309 / 338.

Continuous `continuous-01` has 16 records at 15 s spacing, both UTC parities (8 each), **14–26 messages per slot**, completion 5.41–6.97 s after slot; recorded arrival lag −17 to +35 ms. Its reference set has 16 matching unique hashes. It contains no `check` column; no check-assisted conclusion is available. `d3-shuffle` contains 50 controls and zero recorded hits. This is not proof of zero false-alarm probability.

All requested files have unique PCM hashes within each set; the `field.join`-based comparisons also require path/hash pairing. Existing repositories/data remain untouched. Source provenance and physical transmission identity are not independently established by these JSONL outputs.

Reproduce summaries from the project root (single-thread BLAS):

```sh
export OPENBLAS_NUM_THREADS=1
python3 -c "from deepft8.research import field, analysis_ft8; r=field.join(*(field.load('data/'+n+'.jsonl') for n in ['evening-mt','evening-std','evening-pair'])); print(analysis_ft8.compare(r,'d3'))"
python3 -c "from deepft8.research import field, analysis_ft8; r=field.join(*(field.load('data/'+n+'.jsonl') for n in ['busy302','standard-b','d3-b','check-b','early-b'])); print(analysis_ft8.compare(r,'d3'))"
python3 -c "from deepft8.research import field, analysis_ft8; r=field.join(*(field.load('data/'+n+'.jsonl') for n in ['fresh302','standard-f','d3-f','check-f'])); print(analysis_ft8.compare(r,'d3'))"
```
