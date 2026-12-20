# X6200 receive monitor

For the four-way trial keep the onboard FT8 app open on **Show: All**. The display filter is not advertised; CQ-only mode biases the results. A separate pinned `/ws/remote` viewer requests panel updates, never control. It skips initial replay and requires consecutive RX boundaries, continuous row IDs and the same UTC epoch and dial as the software pair. Missing X slots do not contribute to three-way totals. Displayed text is counted once per slot in 100–3000 Hz. This compares what the radio displays with two decoders of streamed audio, not three byte-identical inputs.

The logger adds `onboard(started,epoch,matrix)` alongside `slots`. A missing row means unavailable, `[]` means a matched empty union. Each matrix message records X/W/D source letters and per-decoder [audio Hz, RX dB] values; D is estimated. The existing two-way reports still use `slots.hits`. Callsign history prefers the trial matrix, then the original three-way matrix, then the software pair.

Start with the [offline build](../README.md) and [WSJT-X 3.0.2 setup](PHASE.md). The paired monitor expects `vendor/stable/usr/bin/jt9` and `vendor/stable/usr/share/wsjtx/ALLCALL7.TXT`. Check `ldd vendor/stable/usr/bin/jt9` for missing runtime libraries. Use OpenX6X00 with secure TCI available, a synchronized host clock and the radio already receiving FT8 in DIGU/USB. The stream is 24 kHz mono audio, not raw I/Q.

For live use only, create `station_local.py` at the checkout root. Confirm `git check-ignore station_local.py` prints the filename. Replace the example URL and supply the SHA-256 fingerprint of the radio's TLS certificate as 64 hex digits in `DEEPFT8_CERT_SHA256`. Verify it independently before use and after certificate changes. Never commit station settings.

```python
import os
HOST = '127.0.0.1'  # dashboard bind address
URL = 'wss://radio.example.org/ws/tci'
PIN = bytes.fromhex(os.environ.get('DEEPFT8_CERT_SHA256', ''))
```

Run a single instance from the project root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 5 python3 -u -m deepft8 monitor
```

Open http://127.0.0.1:8798/ by default. For a trusted LAN only, set `HOST` in `station_local.py` to the server's specific LAN IP and browse to that address on port 8798. Plain HTTP, no authentication: do not expose it publicly. The endpoints are GET / and /api?minutes=0 (also 15 or 60). Closing a tab does not stop decoding. Stop the process to end the session. No radio controls or spotting. WSJT-X uses a temporary WAV per slot. The most recent 24 hours of paired observations live in memory and reset when the process exits.

## Local results archive

Run one `nice -n 5 python3 -u -m deepft8 archive` alongside the monitor on the same host. It reads the dashboard API every five seconds. Both processes need launching after a reboot. Recording is off unless explicitly opted in below.

`data/monitor/initial.json` is the original dashboard export. `data/monitor/results.sqlite3` is a private SQLite file (no automatic expiry). `snapshots.stats` contains JSON rolling totals, repeat counts, health and latest timing whenever the summary changes. Do not sum snapshots. `slots` stores one row per session start and UTC slot epoch with dial, counts and JSON message hits (B shared, W WSJT-X only, D DeepFT8 only). `cq_versions` stores the distinct CQ group states seen, not separate transmissions. UTC timestamps are Unix seconds. The initial export included totals across 1,268 slots but only 20 detailed slots and the latest 150 repeat groups. An outage longer than the API's 20-slot overlap can leave gaps. Reopen the SQLite file read-only for analysis; compare max(epoch) with API last and check adjacent epochs for gaps. The logger retries connection failures; monitor disk usage as the archive grows.

Run `python3 -m deepft8.dashboard.archive_report` for a read-only SQLite integrity check and summary. It combines the latest snapshot per non-overlapping session shorter than 24 hours, not the sum of rolling snapshots. `aggregate_only` means message rows were unavailable, not that the band was silent. Gaps count absent timestamps between detailed rows; do not add them to the monitor's drop counter.

For resolved CQ messages heard by only one decoder, `shared_nearby` means both decoders heard the identical message at least once within 120 seconds on the same alternating-slot phase, dial and session, within 5 Hz. `bracketed` requires both decoders to hear it exactly 30 seconds before **and** after. These checks use detailed rows only and do not feed information back to either decoder.

## Callsign history

Enter a transmitting callsign and select **Search archive**. This reads the local SQLite archive across all sessions, not the time window or the recent CQ list. Results are newest first, 50 per page. Submit again to include newly logged slots. The archive can lag the live view by a few seconds.

Search matches the exact sender in structured FT8 messages, including directed CQs and resolved bracketed calls. Include portable suffixes such as `/P`. Messages addressed to the station, unresolved sender hashes and periods with only aggregate totals are not attributable to that sender. Free text may be ambiguous. The read-only endpoint is `GET /api/traffic?call=K1ABC`; pass `offset` and the returned `until` for stable paging. Anyone with dashboard access can search the archive. Keep it on a trusted network.

## Reading the comparison

Selected slot detail shows local RX SNR in dB relative to 2,500 Hz of noise. Shared and WSJT-X-only rows use the WSJT-X report. For DeepFT8-only hits, ≈ marks an estimate from the original audio using the decoded tone sequence and nearby noise bins. Overlapping stations and fading can bias this estimate. A dash indicates insufficient information. Numbers in the message itself are not the local reading. New archived hits include `snr` and `estimated` when available; older records are unchanged.

Keep the receiver on an FT8 dial in DIGU/USB. No retuning by the app. TX pauses capture and discards the partial slot. The dashboard stays open, ignores audio during TX and automatically opens a fresh connection after RX returns. It requires explicit RX confirmation before requesting audio and waits for a complete UTC slot. The gap across TX is excluded from drops and decoder comparisons; prior session stats remain. Leaving DIGU/USB, changing dial, unknown TX state or malformed RX frames still stop reception; restart manually after checking the radio. A disconnect or excessive sample clock drift discards the partial slot and realigns after reconnect. UTC is estimated from packet arrival. The X6200 supplies demodulated audio, not I/Q.

One shared conversion to 12 kHz, read-only PCM and independent `tracking.stable` (WSJT-X 3.0.2 MT depth 3) and `refine.decode` (full D3). Their times overlap; lag is elapsed from end of the 15 s UTC slot to both finishing. One waiting slot maximum, newest wins. Missing periods between accepted frames and displaced jobs count as dropped. Errors include reconnect events and failed pairs, not a count of silent slots. No partial comparisons. A successful quiet pair counts as a tie.

Each distinct message in the common 100–3000 Hz audio range counts once per slot per decoder. Shared means same text, not an independent truth check. The repeat panel groups identical CQ messages on the same dial and alternating-slot phase, within 5 Hz and at most 120 s apart. Groups qualify after a second observation. The first observation then counts too. B = both, W = WSJT-X alone, D = DeepFT8 alone. Each percentage uses all observations in qualifying groups heard by either decoder, including one-sided runs. It is weighted by observations, not by station. Neither-heard slots are unknown, not misses. A repeat supports plausibility but does not establish ground truth or calibrated dB sensitivity. Changing the window recomputes qualifying groups within that window.

## D6.3 live comparison

The dashboard compares **E = [D6.3](D63.md)** with raw D3, WSJT-X and X6200. After [D5](D5-interference.md), it checks signals near the slot edges, reconsiders rejected candidates using phase consistency and searches for DXpedition doubles. No reference text enters any pass. Historical E observations keep their recorded version; unversioned E means D4. The original two-way and exact-text three-way data stay intact.

`four.comparison` counts D4.1, D5 and D6.3 on the same successful software slots, even when X is missing. `gained` and `lost` compare D6.3 against D5 by message text within each slot (100–3,000 Hz). Failed trials are excluded. Refresh open tabs after a version change.

`experiments(started,epoch,details)` stores the PCM digest, timing, measurements and optional capture metadata. `d41` plus `limited` gives D5. `verified` plus `extra` gives the complete candidate output for that version. Do not sum the two representations. For D6.3, `edges`, `rechecked` and `dx` break out the additions; `fox` holds the 10-bit identifiers in `dx` order. Retry time excludes the initial shared pass, including its phase checks. Use `lag` for end-to-end post-slot delay.

The four-way panel requires X and counts each payload once per slot. A single `<...>` may correspond to a resolved bracketed callsign only when all other tokens match, the two source sets are disjoint, frequency differs by at most 4 Hz and the correspondence is mutually unique. Both strings are displayed; this is a probable presentation difference, not proof of identity. D6.3 can still reject D3 messages. D6.3-only messages remain experimental even if repeated.

### Private sampling

Only with local operator approval, create a private `data/monitor/d4/` directory with an empty `enable` file. Remove the marker to stop recording; nothing is served over HTTP except decode results and metadata. No TX or partial frames. Each selected WAV is the exact 15-second mono 12 kHz signed 16-bit decoder input. One in four slots is randomly assigned before decoding to a holdout pool capped at 100. Up to 400 other slots with disagreement, a retry gain, repeated-CQ disagreement or at least 30 messages go into development. No replacement or automatic deletion. The cap applies across restarts. Treat neighbouring slots as correlated; reserve separate future sessions before tuning a successor.

### Read-only report

Run `python3 -m deepft8.research.d4_session` for the latest experiment, optionally specifying `--started EPOCH`, `--controls FILE` and `--audit 5`. The audit replays only saved development misses, verifies the PCM and D3 payloads, then probes WSJT-X coordinates **after** blind decoding. Never use those probes as D4 output. The quick miss categories describe context, not cause. An independent live gate requires 120 consecutive matched UTC slots, P95 post-slot lag below ten seconds and no errors, lost slots or missing trials. The 1,000 controls are distinct block shuffles of 50 real inputs, not 1,000 independent backgrounds. The original fixed repeat-CQ regression must retain 217 and recover at least three of six misses. No automatic promotion.
