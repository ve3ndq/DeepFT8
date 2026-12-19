# D3 paired probe replay

Replays are already complete: 50 paired labelled mixes, regenerated with `inject.mix` and saved seeds after checking source SHA-256, both mixed SHA-256 values, and exact truth. D3 uses `refine.decode`. Per-slot exclusive-create checkpoints: `data/probe-d3-00.jsonl`–`data/probe-d3-49.jsonl`; each must contain exactly one row. No DSP replay is needed to regenerate this report.

Reproduce summary only: `OPENBLAS_NUM_THREADS=1 /usr/bin/python3 replay_d3.py --summary-only`. It checks 50 unique paired keys, checkpoint row counts, truth equality and 100 signals in each mode/SNR cell before scoring. Focused tests: `OPENBLAS_NUM_THREADS=1 /usr/bin/python3 -m pytest -q test_replay_d3.py`.

Each cell has 100 labelled signals (50 recordings × 2). Counts; D2 is the standalone `probes.deep` result, MT is WSJT-X's MT-mode result, and std is WSJT-X standard-mode result:

| SNR | Stable D3 | D2 standalone | MT | std | MT∪std ref-only | D2∪MT | D3∪MT∪std | Flutter D3 | D2 standalone | MT | std | MT∪std ref-only | D2∪MT | D3∪MT∪std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| −18 | 97 | 95 | 87 | 89 | 90 | 97 | 97 | 99 | 94 | 94 | 96 | 97 | 99 | 99 |
| −19 | 97 | 94 | 68 | 91 | 91 | 95 | 98 | 98 | 95 | 76 | 87 | 88 | 97 | 99 |
| −20 | 97 | 91 | 32 | 72 | 72 | 92 | 98 | 93 | 88 | 28 | 70 | 72 | 91 | 95 |
| −21 | 92 | 87 | 2 | 34 | 34 | 87 | 92 | 82 | 78 | 3 | 31 | 33 | 78 | 83 |
| −22 | 74 | 71 | 0 | 8 | 8 | 71 | 74 | 40 | 35 | 0 | 5 | 5 | 35 | 40 |
| −23 | 33 | 32 | 0 | 3 | 3 | 32 | 33 | 13 | 12 | 0 | 0 | 0 | 12 | 13 |

Linear interpolation at 50% recovery, dB in 2500-Hz added-noise convention (1 dB grid):

| Signal | D3 | D2 standalone | MT | std | Reference-only MT∪std | D2∪MT | All D3∪MT∪std |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stable | −22.585 | −22.538 | −19.500 | −20.579 | −20.579 | −22.538 | −22.585 |
| Flutter | −21.762 | −21.651 | −19.542 | −20.513 | −20.564 | −21.651 | **−21.76744** |

The all-system flutter union crossing is −21.76744 dB, slightly below D3 alone (−21.76190); it is not exactly D3. The reference-only union combines the two WSJT-X modes and must not be conflated with D2. D2 standalone and D2∪MT are separate baselines. D3 is about 0.05 dB beyond standalone D2 on stable probes and 0.11 dB on flutter—negligible relative to this coarse grid. The large D3-versus-WSJT-X differences apply only to this synthetic probe set.

Limitations: busy recordings with synthetic known signals and added white noise, not independent captures or calibrated radio sensitivity. Stable-carrier and random-walk flutter are simplified models. One-dB spacing and 50 recordings constrain precision; generated truth is not independent confirmation. No false-alarm rate or on-air sensitivity claim follows. Existing MT and standard WSJT-X outputs were compared on hash-matched PCM; neither was rerun.
