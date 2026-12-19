# DeepFT8 · Adaptive phase tracking on recorded FT8 audio

16 December 2026 · No generated or noise-augmented recordings in the comparison.

| Audio | Slots | Fixed | Fixed + magnitude | Fixed + adaptive | WSJT-X 3.0.2 MT |
|---|---:|---:|---:|---:|---:|
| X6200 | 14 | 140 | 222 | 234 | 446 |
| ft8_lib 191111 WAV series | 9 | 22 | 59 | 60 | 101 |
| Total | 23 | 162 | 281 | 294 | 547 |

Each count is distinct message text within a 15-second slot, 100–3000 Hz, summed across slots. Repeated messages in other slots count again. These are decode yields, not calibrated sensitivity or ground truth. X6200 includes development audio. The separate 191111 series was not used for tuning. No station subtraction or exchange history was supplied to DeepFT8.

## What changed

`tracking.search` first preserves the fixed-phase attempts from `deep.search` (80 candidate peaks). On unsuccessful candidates, normalize each symbol, weight the eight complex tone observations by soft probabilities, anchor with the known sync tones and smooth the complex observations over two scales. The local agreement of the phases controls the weighting between a coherent projection and magnitude. Repeat LDPC and CRC decoding. The magnitude control uses the same normalization and extra attempts with phase disabled.

On the X6200, 94 additional messages versus fixed, but just **12 beyond the magnitude control** (+5.4%). No magnitude-control messages lost on X6200. Across both sets adaptive gained 14 and lost one versus magnitude. Median X6200 search time: 0.59 s fixed, 0.94 s adaptive. MT reference median 4.67 s including process launch and file setup. Host load varied; these are not equivalent CPU measurements.

292 of 294 adaptive messages matched MT text, frequency within 3 Hz and timing within 0.4 s. The remaining two were confirmed in separate standard (non-MT) WSJT-X 3.0.2 depth-3 replays: `W9ZPL XJ1M -16` at 998 Hz (slot.wav) and `W4VPK W1BTB EL19` at 259 Hz (1797444360.wav). Only the first required tracking versus magnitude. No demonstrated yield advantage over WSJT-X as a whole.

## Bottleneck

Of 214 MT messages missed on the X6200, 179 lacked a coarse DeepFT8 peak within ±2 Hz and ±120 ms among the top 80. That proximity check is diagnostic, not proof of causation. Prioritize broader candidate discovery and signal subtraction before further tracking changes.

## Reproduction

Use the existing README build and its local FFTW runtime. The [official project](https://wsjtx.github.io/wsjtx/index.html) and [release](https://github.com/WSJTX/wsjtx/releases/tag/v3.0.2) identified 3.0.2 as stable, not the 3.3 beta. Debian trixie-backports `wsjtx` and `wsjtx-data` 3.0.2+dfsg-2~bpo13+1 extracted under vendor/stable. The MT decoder uses bundled ALLCALL7.TXT in a clean directory per file and `-8 -M -C 3 -E 3 -R 3 -N 3 -U -w 0 -d 3 -L 100 -H 3000`. No personal calls supplied. SHA-256 of each resampled PCM buffer must match before replay.

```sh
export OPENBLAS_NUM_THREADS=1
python3 -m deepft8.decoder.tracking data/slot.wav data/1*.wav --out data/new-ref.jsonl
python3 -m deepft8.decoder.tracking --compare data/new-ref.jsonl --out data/new-phase.jsonl
python3 -c 'import json; from deepft8.decoder import tracking; print(tracking.summary(map(json.loads,open("data/new-phase.jsonl"))))'
```

Use new output names for each run. For the other set substitute `vendor/ft8_lib/test/wav/191111*.wav`. Local evidence: `data/stable302.jsonl`, `data/other302.jsonl`, `data/phase-x6200.jsonl`, `data/phase-other.jsonl`. Each comparison file contains the actual messages and per-slot times. The original 2.7.0 reference and `peel.py` remain unchanged.
