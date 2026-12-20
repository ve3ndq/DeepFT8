# DeepFT8

**In development · Experimental · Receive only**

DeepFT8 is built for the **Xiegu X6200 running OpenX6X00**, with decoding on a separate Linux host. Native decoding on the radio is a research goal, not a supported installation.

DeepFT8 asks a practical question: when several amateur radio stations transmit at once, can we recover more weak FT8 messages from the **same audio**? It is an independent Python and C receiver, not a fork of WSJT-X or a new on-air mode. It works with recordings or demodulated X6200 audio. The [comparison dashboard](docs/MONITOR.md) runs both decoders independently and tracks which repeated CQ calls each one hears.

## Try a recording without a radio

Use a Linux checkout with Python 3.11–3.13 (including `venv`), Git, Make, a C compiler and FFmpeg. The first build fetches [ft8_lib](https://github.com/kgoba/ft8_lib) at a pinned revision. Run from the checkout root; this is not a standalone wheel.

```sh
git clone https://github.com/ve3ndq/DeepFT8.git
cd DeepFT8
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements-dev.txt
make deps
make
make test
make demo
```

The demo runs D3 on a public busy-band example. For your own single 15-second WAV, use `python3 -m deepft8 decode recording.wav`. Each JSON result gives the audio frequency (`hz`), time from the start of the window (`start_s`) and message (`text`). No WSJT-X installation or radio is required for this path.

## Use the X6200

Follow the [station setup](docs/MONITOR.md) before running `python3 -m deepft8 monitor`. The paired dashboard needs WSJT-X 3.0.2. Start `python3 -m deepft8 archive` separately for optional SQLite logging. No tuning, transmit, spotting or firmware installation. Keep the dashboard on localhost or a trusted LAN.


## How DeepFT8 approaches weak signals

WSJT-X already searches for synchronization patterns, weighs uncertain bits, corrects errors and subtracts decoded signals. DeepFT8 experiments with **how those steps interact**. The D3 pipeline in [refine.py](deepft8/decoder/refine.py) processes one 15-second slot at a time. It does not borrow callsigns or answers from WSJT-X or earlier slots.

1. **Find quiet stations near loud ones.** FT8 sends three known groups of tones called Costas arrays. [Discovery](deepft8/decoder/discovery.py) compares expected tones with nearby frequencies so a loud patch of interference does not automatically outrank a quieter but better match.
2. **Follow a changing signal.** When the wave stays in step, combining it coherently helps distinguish it from noise. When the path changes, that same addition can cancel the signal. [Tracking](deepft8/decoder/tracking.py) uses the known tones as phase references and falls back toward tone strength when phase is unreliable. A later pass estimates frequency drift across the three groups and retries signals near slot boundaries.
3. **Use error correction to revisit uncertain tones.** The [phase tracker](deepft8/decoder/trellis.py) weighs possible phase paths forward and backward through a message. Feedback from FT8's low-density parity-check (LDPC) decoder helps it reconsider ambiguous tones. [Ordered-statistics decoding](native/ordered.c) also tests small changes to a reliability-ranked set of bits. The message checksum remains a check, not proof of reception.
4. **Subtract and search again.** [Waveform reconstruction](deepft8/decoder/waveform.py) preserves the decoded bits, even when a callsign is shown only as a hash. [Subtraction](deepft8/decoder/peel.py) fits the signal to the recording, including changes in strength and phase. Searching the remaining audio from scratch can uncover a second station that never made the first candidate list.

The rescue pass can test the generic `CQ` prefix, but does not supply a station identity. Repeat-CQ statistics are for evaluation, not an input to D3. The [live dashboard](docs/MONITOR.md) compares the X6200, WSJT-X, D3 and [D6.3](docs/D63.md). D6.3 extends [D5](docs/D5-interference.md) with wider timing, phase rechecks and DXpedition double messages. The dashboard retains D5 and [D4.1](docs/D41.md) as same-audio baselines. The CLI and benchmarks below still describe D3.

## What the tests showed

**Recorded radio traffic:** Given the same 99 recorded slots, D3 returned **2,763** distinct message texts counted once per slot, versus **2,553** for WSJT-X 3.0.2 multithreaded (+8.23%) and **2,498** for standard decoding. The union of the two WSJT-X runs was 2,634. These are outputs in the 100–3,000 Hz range, not verified contacts. Both sides missed messages the other found. Extra outputs can include partial transmissions or false decodes.

**Known signals mixed into recorded backgrounds:** The separate 1,200-signal test measured the level at which each decoder recovered half the injected messages. More negative means weaker.

| Signal condition | WSJT-X 3.0.2 standard | DeepFT8 D3 | D3 advantage |
| --- | ---: | ---: | ---: |
| Stable phase | −20.58 dB | −22.59 dB | 2.01 dB |
| Simulated phase flutter | −20.51 dB | −21.76 dB | 1.25 dB |

The reference is **added white noise in 2,500 Hz**, not calibrated on-air sensitivity. The extra processing suits passive monitoring better than rapid two-way contact sequencing. Private recordings, logs and third-party binaries are not distributed here.

## Project guide

- [Architecture and X6200 priorities](docs/ARCHITECTURE.md) · [Contributing and tests](CONTRIBUTING.md)
- [Recorded comparisons](docs/FIELD.md) · [Known-signal experiments](docs/PROBES.md) · [Phase tracking and WSJT-X setup](docs/PHASE.md)
- [Capture and replay recipes](docs/REPLAY.md) · [JTDX Contest harness](docs/CONTEST_RUN.md) · [Earlier results](docs/RESULTS.md)

Third-party projects retain their own licences. No licence for redistribution of DeepFT8 itself has been selected yet.
