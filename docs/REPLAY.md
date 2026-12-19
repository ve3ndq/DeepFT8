# X6200 capture and research replay

Complete the [offline build](../README.md) and [station configuration](MONITOR.md) first. Create `data/` with `mkdir -p data` before saving results. Run from the project root. Use fresh evidence paths; outputs are exclusive-create. A short live run using the pinned X6200 streams audio only, writes 15-second WAVs under `data/continuous`, and prints counts and seconds after each slot. The initial UTC boundary is estimated from the first packet. Each connection stops after the selected number of slots, on reported transmit, excessive sample-clock lag, or a full queue. No web service or background installation is required.

```sh
export OPENBLAS_NUM_THREADS=1
python3 -m deepft8.x6200.listen --slots 4 --mode full --out data/listen-01.jsonl
```

For replay, D3 does not take any WSJT-X messages as decoder input. `pair.py` uses only the path and PCM hash for the blind decode. It separately subtracts reference messages and replays the residual through standard jt9 for cross-checking. `quick.py` needs only the path/hash manifest. Use `--mode refine` to select full D3 there. `field.py full` denotes the previous D2 baseline, **not** D3. `rx.py` still runs the original ft8_lib smoke test.

```sh
export OPENBLAS_NUM_THREADS=1
python3 -m deepft8.research.field stable data/continuous/*.wav --out data/mt-01.jsonl
python3 -m deepft8.research.field standard data/continuous/*.wav --out data/std-01.jsonl
python3 -m deepft8.research.pair data/mt-01.jsonl --out data/pair-01.jsonl
python3 -m deepft8.research.audit data/mt-01.jsonl data/std-01.jsonl data/pair-01.jsonl --prefix data/replay-01
```

Use a matching set of WAVs for both reference commands. For unlabelled recordings, evidence categories reflect decoder agreement only. Widening the timing window can recover partial frames and is distinct from improving weak-signal sensitivity.

Receive-only FT8 decoder experiments. No radio tuning, transmit commands, daemon or external reporting. The X6200 must already be on an FT8 frequency. Uses demodulated audio, not I/Q.

## Optional ft8_lib smoke test
After the quick start, build the upstream demo. Replace the WAV paths below with your own recordings.

```sh
make -C vendor/ft8_lib decode_ft8
```

```sh
python3 -m deepft8.x6200.rx --live
python3 -m deepft8.x6200.rx --wav data/x6200-1797443643.wav --offset 11.67
python3 -m deepft8.x6200.rx --wav data/1797443895.wav
```

Capture starts at the next UTC boundary estimated from first packet arrival; network latency is not corrected. The tool saves 24 kHz mono signed PCM16 WAV and JSON under data/ (private, ignored, no automatic deletion). Replay uses the same FFmpeg conversion to 12 kHz. Offset is seconds into the input WAV.

score is half the decoder candidate score, NOT SNR. Reports inside message text belong to the transmitting station. Hz is audio frequency. offset_s is relative to the slot window. Decoder output is not independent ground truth.

## Earlier experiments with WSJT-X 2.7.0

See [RESULTS.md](RESULTS.md) for the scope of the measured improvement. Also requires NumPy and SciPy (tested 2.2.4/1.15.3). The local machine has compatible Qt5Core, libgfortran and other system libraries. Reference binaries are extracted locally, not installed system-wide. Rebuild from Debian trixie amd64:

```sh
make
mkdir -p vendor/ref data
(cd vendor/ref && apt download wsjtx=2.7.0+repack-1 libfftw3-single3=3.3.10-2+b1 &&  for package in *.deb; do dpkg-deb -x "$package" .; done)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m pytest -q
python3 -m deepft8.decoder.peel --live --out data/one-slot.jsonl
python3 -m deepft8.research.report data/one-slot.jsonl
```

Use fresh output paths. `peel.py` takes either `--live` (one slot only) or 15 s WAVs. It preserves jt9 results, runs the coherent decoder, then re-runs jt9 on the residual after subtracting fitted base decodes. `added` excludes repeated text within a slot and frequencies outside 200–3000 Hz. Raw `deep` and `second` retain candidates. Timing is after capture and resampling; not a guarantee of meeting the next FT8 reply deadline. The channel must already be set. No transmit or rig tuning.

Reproduce the controlled tests from the project directory:

```sh
mkdir -p data/repeat
for seed in 102 103 104 105 106 107 108 109; do
  python3 -m deepft8.decoder.bench --seed "$seed" --snr -20 -21 -22 -23 --out "data/repeat/hold-$seed.jsonl"
done
python3 -m deepft8.decoder.bench --null 50 --seed 3301 --out data/repeat/null.jsonl
python3 -m deepft8.decoder.bench --independent 40 --out data/repeat/verify.jsonl
python3 -m deepft8.research.report data/repeat/*.jsonl
```

`ft8sim` controls use external random noise and may differ between runs. `bench.py` accepts 15 s WAV paths for standalone comparisons. `--noise-rms 2` adds white noise at twice the entire slot RMS, not a calibrated per-station SNR. Do not treat off-air results as labelled examples. Keep original JSONL files: report.py recomputes conservative additions from raw branches even for earlier logs.
