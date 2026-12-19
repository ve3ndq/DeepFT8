# JTDX Contest rc13 isolated CLI

Pinned source: `ce3tsk/jtdx_contest` tag `v3.0.0-rc13`, commit `9a0eded8ad5b6772dbe3c8ab79a824d9b511bf8e`. Linux AppImage SHA-256 verified against GitHub release metadata: `dc575c71c347174c79b6f6ba3b53cedfdf4282e79b7c5e4999878a0ab14a186d`. `contest_cli.py` runs only the extracted `vendor/contest/appimage/extracted/usr/bin/jtdxjt9` and resolves the AppImage's adjacent `../lib`; it does not launch the AppImage. Each process gets a temporary cwd, HOME, TMPDIR, and explicit `LD_LIBRARY_PATH`.

## Decode profile and caveats

The explicit flags are `-8 -W -K 5 -E 1 -X -M 5 -j 4`:

- `-8`: FT8 file mode; `-W`: SWL mode.
- `-K 5`: five FT8 SWL cycles; `-E 1`: low-threshold sensitivity.
- `-X`: alternate-approach pass (the CLI documents this for >1 thread).
- `-M 5`: five RX ensemble members; `-j 4`: four decoder threads.

This is the documented RX-only **Ensemble** recipe's explicit CLI shape, requested with 4 threads. It is not the GUI's auto pipeline preset, and no background decode is requested. Flags are passed literally even when a feature may be gated by thread count in decoder internals. No callsign/grid hints, automatic optimization, or prior-slot samples are supplied by the wrapper.

The decoder prints `nutc snr dt freq ~ message`. For the benchmark, `start` = DT + 0.5 seconds from WAV start, `seconds` is elapsed decoder process time. Only the 26 payload columns count, not the service marker or suppressed DecodeDeleted candidates. `raw` is complete stdout.

## Use

```python
from deepft8.research.contest_cli import decode
result = decode('data/slot.wav')
```

```sh
python3 -m pytest -q tests/test_contest_cli.py
```

Use your own 15-second FT8 recording for a single-slot check. No local captures or decoder logs are bundled.
