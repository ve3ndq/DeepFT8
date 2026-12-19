# X6200 receiver architecture

The radio supplies demodulated audio. A separate Linux computer does the decoding and serves the dashboard. Neither the browser nor the archive process controls the radio.

```text
X6200 / OpenX6X00 → TCI receive audio → UTC slot → DeepFT8 D3 ─┐
                                               → WSJT-X jt9 ──┴→ paired results → browser
                                                                               → SQLite logger
```

## Follow one slot

1. `deepft8/x6200/` handles station settings, the pinned TLS connection, audio framing and capture. The input is 24 kHz mono audio, not raw I/Q. Keep device-specific assumptions here. See [station setup](MONITOR.md).
2. `deepft8/dashboard/monitor.py` coordinates the comparison. Both decoders receive the same 15-second window at 12 kHz. Never substitute a missing capture or a failed decoder for a valid quiet slot.
3. `deepft8/decoder/` holds the D3 pipeline (`refine.py`), synchronization, tracking, waveform reconstruction and cancellation. The reference path invokes an external WSJT-X decoder. `native/` contains C routines built with the pinned ft8_lib sources into `vendor/codec.so`.
4. `deepft8/dashboard/cqstats.py` compares the outputs after decoding. Repeat trails measure consistency among observed calls; they cannot identify transmissions missed by both receivers. The browser reads the monitor API. `monitor_archive.py` independently stores results under `data/monitor/`. The root launchers preserve existing service commands.
5. For offline use, `python3 -m deepft8 decode recording.wav` prepares a single slot and runs D3 without a station. Use [replay](REPLAY.md) to investigate a change before trying live audio. `deepft8/research/` contains comparison harnesses and experimental passes; a replay result does not make an experiment a live feature.

## Priorities

- Keep reception and logging continuous across gaps and returns from transmit. Measure missing slots separately from decode failures.
- Compare proposed changes on held-out X6200 recordings, labelled injections and negative controls. Track both messages gained and messages lost.
- Profile busy slots before optimizing native code. Sustaining one slot every 15 seconds is not the same as returning a result in time for a reply.
- Treat on-radio ARMv7 execution as a separate feasibility test. Measure memory, sustained latency, temperature and UI responsiveness on hardware before claiming support. No firmware installation is required for host-side decoding.
