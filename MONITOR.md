# X6200 paired receive monitor

Follow the [build and live settings](README.md) and [WSJT-X 3.0.2 setup](PHASE.md), then run a single instance from the project root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 5 python3 -u monitor.py
```

Open http://127.0.0.1:8798/ by default. For a trusted LAN only, set `HOST` in `station_local.py` to the server's specific LAN IP and browse to that address on port 8798. Plain HTTP, no authentication: do not expose it publicly. The endpoints are GET / and /api?minutes=0 (also 15 or 60). Closing a tab does not stop decoding. Stop the process to end the session. No radio controls or spotting. WSJT-X uses a temporary WAV per slot. The most recent 24 hours of paired observations live in memory and reset when the process exits.

## Local results archive

Run one `nice -n 5 python3 -u monitor_archive.py` alongside the monitor on the same host. It reads the dashboard API every five seconds. Both processes need launching after a reboot. No RF or audio recordings are archived.

`data/monitor/initial.json` is the original dashboard export. `data/monitor/results.sqlite3` is a private SQLite file (no automatic expiry). `snapshots.stats` contains JSON rolling totals, repeat counts, health and latest timing whenever the summary changes. Do not sum snapshots. `slots` stores one row per session start and UTC slot epoch with dial, counts and JSON message hits (B shared, W WSJT-X only, D DeepFT8 only). `cq_versions` stores the distinct CQ group states seen, not separate transmissions. UTC timestamps are Unix seconds. The initial export included totals across 1,268 slots but only 20 detailed slots and the latest 150 repeat groups. An outage longer than the API's 20-slot overlap can leave gaps. Reopen the SQLite file read-only for analysis; compare max(epoch) with API last and check adjacent epochs for gaps. The logger retries connection failures; monitor disk usage as the archive grows.

Run `python3 archive_report.py` for a read-only SQLite integrity check and summary. It combines the latest snapshot per non-overlapping session shorter than 24 hours, not the sum of rolling snapshots. `aggregate_only` means message rows were unavailable, not that the band was silent. Gaps count absent timestamps between detailed rows; do not add them to the monitor's drop counter.

For resolved CQ messages heard by only one decoder, `shared_nearby` means both decoders heard the identical message at least once within 120 seconds on the same alternating-slot phase, dial and session, within 5 Hz. `bracketed` requires both decoders to hear it exactly 30 seconds before **and** after. These checks use detailed rows only and do not feed information back to either decoder.

## Reading the comparison

Selected slot detail shows local RX SNR in dB relative to 2,500 Hz of noise. Shared and WSJT-X-only rows use the WSJT-X report. For DeepFT8-only hits, ≈ marks an estimate from the original audio using the decoded tone sequence and nearby noise bins. Overlapping stations and fading can bias this estimate. A dash indicates insufficient information. Numbers in the message itself are not the local reading. New archived hits include `snr` and `estimated` when available; older records are unchanged.

Keep the receiver on an FT8 dial in DIGU/USB. No retuning by the app. TX pauses capture and discards the partial slot. The dashboard stays open, ignores audio during TX and automatically opens a fresh connection after RX returns. It requires explicit RX confirmation before requesting audio and waits for a complete UTC slot. The gap across TX is excluded from drops and decoder comparisons; prior session stats remain. Leaving DIGU/USB, changing dial, unknown TX state or malformed RX frames still stop reception; restart manually after checking the radio. A disconnect or excessive sample clock drift discards the partial slot and realigns after reconnect. UTC is estimated from packet arrival. The X6200 supplies demodulated audio, not I/Q.

One shared conversion to 12 kHz, read-only PCM and independent `tracking.stable` (WSJT-X 3.0.2 MT depth 3) and `refine.decode` (full D3). Their times overlap; lag is elapsed from end of the 15 s UTC slot to both finishing. One waiting slot maximum, newest wins. Missing periods between accepted frames and displaced jobs count as dropped. Errors include reconnect events and failed pairs, not a count of silent slots. No partial comparisons. A successful quiet pair counts as a tie.

Each distinct message in the common 100–3000 Hz audio range counts once per slot per decoder. Shared means same text, not an independent truth check. The repeat panel groups identical CQ messages on the same dial and alternating-slot phase, within 5 Hz and at most 120 s apart. Groups qualify after a second observation. The first observation then counts too. B = both, W = WSJT-X alone, D = DeepFT8 alone. Each percentage uses all observations in qualifying groups heard by either decoder, including one-sided runs. It is weighted by observations, not by station. Neither-heard slots are unknown, not misses. A repeat supports plausibility but does not establish ground truth or calibrated dB sensitivity. Changing the window recomputes qualifying groups within that window.
