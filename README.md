# DeepFT8

**In development · Experimental · Receive only**

DeepFT8 asks a practical question: when several amateur radio stations transmit at once, can we recover more weak FT8 messages from the **same audio**? It is an independent Python and C receiver, not a fork of WSJT-X or a new on-air mode. It works with recordings or demodulated X6200 audio. The [comparison dashboard](MONITOR.md) runs both decoders independently and tracks which repeated CQ calls each one hears.

## How DeepFT8 approaches weak signals

WSJT-X already searches for synchronization patterns, weighs uncertain bits, corrects errors and subtracts decoded signals. DeepFT8 experiments with **how those steps interact**. The D3 pipeline in [refine.py](refine.py) processes one 15-second slot at a time. It does not borrow callsigns or answers from WSJT-X or earlier slots.

1. **Find quiet stations near loud ones.** FT8 sends three known groups of tones called Costas arrays. [Discovery](discovery.py) compares expected tones with nearby frequencies so a loud patch of interference does not automatically outrank a quieter but better match.
2. **Follow a changing signal.** When the wave stays in step, combining it coherently helps distinguish it from noise. When the path changes, that same addition can cancel the signal. [Tracking](tracking.py) uses the known tones as phase references and falls back toward tone strength when phase is unreliable. A later pass estimates frequency drift across the three groups and retries signals near slot boundaries.
3. **Use error correction to revisit uncertain tones.** The [phase tracker](trellis.py) weighs possible phase paths forward and backward through a message. Feedback from FT8's low-density parity-check (LDPC) decoder helps it reconsider ambiguous tones. [Ordered-statistics decoding](ordered.c) also tests small changes to a reliability-ranked set of bits. The message checksum remains a check, not proof of reception.
4. **Subtract and search again.** [Waveform reconstruction](waveform.py) preserves the decoded bits, even when a callsign is shown only as a hash. [Subtraction](peel.py) fits the signal to the recording, including changes in strength and phase. Searching the remaining audio from scratch can uncover a second station that never made the first candidate list.

The rescue pass can test the generic `CQ` prefix, but does not supply a station identity. Repeat-CQ statistics are for evaluation, not an input to D3. D4 residual and CQ searches are offline experiments, not part of the results below.

## What the tests showed

**Recorded radio traffic:** On 99 identical audio slots, D3 returned **2,763** distinct message texts counted once per slot, versus **2,553** for WSJT-X 3.0.2 multithreaded (+8.23%) and **2,498** for standard decoding. The union of the two WSJT-X runs was 2,634. These are outputs in the 100–3,000 Hz range, not verified contacts. Both sides missed messages the other found. Extra outputs can include partial transmissions or false decodes.

**Known signals mixed into recorded backgrounds:** The separate 1,200-signal test measured the level at which each decoder recovered half the injected messages. More negative means weaker.

| Signal condition | WSJT-X 3.0.2 standard | DeepFT8 D3 | D3 advantage |
| --- | ---: | ---: | ---: |
| Stable phase | −20.58 dB | −22.59 dB | 2.01 dB |
| Simulated phase flutter | −20.51 dB | −21.76 dB | 1.25 dB |

The reference is **added white noise in 2,500 Hz**, not calibrated on-air sensitivity. The extra processing suits passive monitoring better than rapid two-way contact sequencing. Private recordings, logs and third-party binaries are not distributed here.

## Try a recording without a radio

On Linux, use Python 3.11+, Git, a C compiler, Make and FFmpeg. Run from the repository root. The build uses [kgoba/ft8_lib](https://github.com/kgoba/ft8_lib) for FT8 codec support and its public sample recordings.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install numpy scipy aiohttp pytest
git clone https://github.com/kgoba/ft8_lib.git vendor/ft8_lib
git -C vendor/ft8_lib checkout --detach 9fec6ca39886edbf96f4f5e71edc76da5074e871
make
mkdir -p data
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -c 'import bench, refine; x=bench.prepare("vendor/ft8_lib/test/wav/20m_busy/test_07.wav"); print(*sum(refine.decode(x), []), sep="\n")'
```

This runs D3 alone. The comparison tools additionally require WSJT-X. Use `python3 -m pytest -q test_*.py` for project tests rather than collecting third-party tests under `vendor/`.

See [FIELD.md](FIELD.md) for the refined receiver and benchmarks, [PHASE.md](PHASE.md) for the earlier adaptive tracker and WSJT-X 3.0.2 setup, [PROBES.md](PROBES.md) for labelled mixes, and [CONTEST_RUN.md](CONTEST_RUN.md) for paired JTDX Contest rc13 scoring.

## Live reception and paired replay (D3)

For live use only, create `station_local.py` beside `rx.py`. Confirm `git check-ignore station_local.py` prints the filename. Replace the example URL and supply the SHA-256 fingerprint of the radio's TLS certificate as 64 hex digits in `DEEPFT8_CERT_SHA256`. Verify it independently before use and after certificate changes. Never commit station settings.

```python
import os
HOST = '127.0.0.1'  # dashboard bind address
URL = 'wss://radio.example.org/ws/tci'
PIN = bytes.fromhex(os.environ['DEEPFT8_CERT_SHA256'])
```

Complete the offline build above first. Run from the project root. Use fresh evidence paths; outputs are exclusive-create. A short live run using the pinned X6200 streams audio only, writes 15-second WAVs under `data/continuous`, and prints counts and seconds after each slot. The initial UTC boundary is estimated from the first packet. Each connection stops after the selected number of slots, on reported transmit, excessive sample-clock lag, or a full queue. No web service or background installation is required.

```sh
export OPENBLAS_NUM_THREADS=1
python3 listen.py --slots 4 --mode full --out data/listen-01.jsonl
```

For replay, D3 does not take any WSJT-X messages as decoder input. `pair.py` uses only the path and PCM hash for the blind decode. It separately subtracts reference messages and replays the residual through standard jt9 for cross-checking. `quick.py` needs only the path/hash manifest. Use `--mode refine` to select full D3 there. `field.py full` denotes the previous D2 baseline, **not** D3. `rx.py` still runs the original ft8_lib smoke test.

```sh
export OPENBLAS_NUM_THREADS=1
python3 field.py stable data/continuous/*.wav --out data/mt-01.jsonl
python3 field.py standard data/continuous/*.wav --out data/std-01.jsonl
python3 pair.py data/mt-01.jsonl --out data/pair-01.jsonl
python3 audit.py data/mt-01.jsonl data/std-01.jsonl data/pair-01.jsonl --prefix data/replay-01
```

Use a matching set of WAVs for both reference commands. For unlabelled recordings, evidence categories reflect decoder agreement only. Widening the timing window can recover partial frames and is distinct from improving weak-signal sensitivity.

Receive-only FT8 decoder experiments. No radio tuning, transmit commands, daemon or external reporting. The X6200 must already be on an FT8 frequency. Uses demodulated audio, not I/Q.

## Optional ft8_lib smoke test
After the quick start, build the upstream demo. Replace the WAV paths below with your own recordings.

```sh
make -C vendor/ft8_lib decode_ft8
```

```sh
python3 rx.py --live
python3 rx.py --wav data/x6200-1797443643.wav --offset 11.67
python3 rx.py --wav data/1797443895.wav
```

Capture starts at the next UTC boundary estimated from first packet arrival; network latency is not corrected. The tool saves 24 kHz mono signed PCM16 WAV and JSON under data/ (private, ignored, no automatic deletion). Replay uses the same FFmpeg conversion to 12 kHz. Offset is seconds into the input WAV.

score is half the decoder candidate score, NOT SNR. Reports inside message text belong to the transmitting station. Hz is audio frequency. offset_s is relative to the slot window. Decoder output is not independent ground truth.

## Earlier experiments with WSJT-X 2.7.0

See RESULTS.md for the scope of the measured improvement. Also requires NumPy and SciPy (tested 2.2.4/1.15.3). The local machine has compatible Qt5Core, libgfortran and other system libraries. Reference binaries are extracted locally, not installed system-wide. Rebuild from Debian trixie amd64:

```sh
make
mkdir -p vendor/ref data
(cd vendor/ref && apt download wsjtx=2.7.0+repack-1 libfftw3-single3=3.3.10-2+b1 &&  for package in *.deb; do dpkg-deb -x "$package" .; done)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m unittest -q
python3 peel.py --live --out data/one-slot.jsonl
python3 report.py data/one-slot.jsonl
```

Use fresh output paths. `peel.py` takes either `--live` (one slot only) or 15 s WAVs. It preserves jt9 results, runs the coherent decoder, then re-runs jt9 on the residual after subtracting fitted base decodes. `added` excludes repeated text within a slot and frequencies outside 200–3000 Hz. Raw `deep` and `second` retain candidates. Timing is after capture and resampling; not a guarantee of meeting the next FT8 reply deadline. The channel must already be set. No transmit or rig tuning.

Reproduce the controlled tests from the project directory:

```sh
mkdir -p data/repeat
for seed in 102 103 104 105 106 107 108 109; do
  python3 bench.py --seed "$seed" --snr -20 -21 -22 -23 --out "data/repeat/hold-$seed.jsonl"
done
python3 bench.py --null 50 --seed 3301 --out data/repeat/null.jsonl
python3 bench.py --independent 40 --out data/repeat/verify.jsonl
python3 report.py data/repeat/*.jsonl
```

`ft8sim` controls use external random noise and may differ between runs. `bench.py` accepts 15 s WAV paths for standalone comparisons. `--noise-rms 2` adds white noise at twice the entire slot RMS, not a calibrated per-station SNR. Do not treat off-air results as labelled examples. Keep original JSONL files: report.py recomputes conservative additions from raw branches even for earlier logs.
