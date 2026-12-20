# D5: interference suppression on the receive-only dashboard

The monitor uses the **limited** retry only. For each slot it keeps every D4.1 decode and adds new messages recovered after reducing strong interference. The plain retry and interleaved-grid pilot are offline experiments. The command-line decoder remains D3.

## Frozen evaluation, 2026-12-19

| Same-audio comparison | Slots | D4.1 | D5 | Extra |
|---|---:|---:|---:|---:|
| Live benchmark, 14.074 MHz | 123 | 3,388 | 3,433 | 45 |
| Archived holdout | 100 | 3,390 | 3,475 | 85 |

Median live post-slot lag was 8.10 s, p95 8.47 s and maximum 11.59 s, with no drops or errors. This measured the standalone benchmark, not the full dashboard. On the holdout the plain retry reached 3,411 and combining both reached 3,477. The extra pass bought only two more messages than suppression alone.

Archived reference text supported 11 of the 85 additions. The rest are unconfirmed. Neither negative-control set produced a decode (1,000 original and 1,000 fresh, distinct PCM digests). This does not establish an on-air false-positive rate. Replay with `python3 -m deepft8.research.d5_validation NEW_DIRECTORY holdout original fresh` using the private recordings and locked D4.1 manifests. Recordings are not distributed.

## Earlier development pilot

Use the original D4.1 results as an immutable floor. Subtract eligible D4.1 hits from the original PCM. Run the same local drift recovery (limit 32 plus edge searches, D4.1 ordered-statistics checks) on either this residual or a copy with strong spectral outliers limited to 2.6 times the local median. STFT: 1,920 samples, 480 hop, 25-bin median. No reference coordinates or messages enter the decoder.

| Development sample | D4.1 | Extra plain | Extra limited | Limited extras matching WSJT-X MT |
|---|---:|---:|---:|---:|
| First 16 with multiple archived D3 misses | 549 | 5 | 14 | 7 |
| Dev archive indices 200–215 (not contiguous UTC) | 587 | 10 | 21 | 2 |

Match by payload, <3 Hz and <0.4 s against archived misses. The limited arm missed one plain retry success in the second group. Median limited retry 0.811 s excludes initial decode and subtraction. Of the 26 unmatched limited extras, none matched WSJT-X standard; 24 repeated at both ±0.36 s shifts and two at only one shift. Same-recording stability is not independent validation. No sensitivity or on-air false-positive claim.

Local evidence: data/d5-interference-01, data/d5-sequence-01, data/d5-review-0{1,2}.jsonl, data/d5-noise-02.jsonl. Identical noise seeds in the first two runs counted once, supplemented by seeds 531000–531007: 16 unique shuffled and 16 unique Gaussian slots, zero outputs. The runner now uses separate seeds for sequential batches. Reproduce real inputs with `python3 -m deepft8.research.d5_interference NEW_DIRECTORY` and a separate directory followed by `200` for the second window. Requires private development archive. Do not pool these development results with holdout results.

Next check: corroborate extra messages on unseen traffic and measure sustained full-dashboard lag across band conditions.
