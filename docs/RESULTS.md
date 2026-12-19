# DeepFT8 | First receiver trial · 16 December 2026

**A coherent single-slot receiver improved sensitivity on stable signals. On the X6200, adaptive cancellation helped more than coherent decoding.** These are different results.

## Controlled comparison

Reference: Debian WSJT-X 2.7.0+repack-1 `jt9 -8 -w 0 -d 3`, fresh working directory each slot. Not a comparison to the latest WSJT-X or JTDX. Same signed 16-bit 12 kHz PCM, no known calls or signal coordinates given to either receiver. Exact payload, frequency difference <3 Hz and start difference <0.4 s required. Correct low-confidence reference messages count. No unmatched outputs in these trials.

| SNR in 2500 Hz | WSJT-X | DeepFT8 coherent |
|---:|---:|---:|
| −20 dB | 162/192 | 192/192 |
| −21 dB | 88/192 | 185/192 |
| −22 dB | 20/192 | 149/192 |
| −23 dB | 0/192 | 49/192 |

Linear interpolation between neighbouring points at 50% recovery: −20.89 vs −22.53 dB, an estimated **1.64 dB** gain. The grid is coarse; this is not hundredth-dB precision. Eight held-out seeds, 24 non-overlapping, equal-power standard messages per seed, same underlying signals and noise at each level. Fixed carriers, random phase, timing and frequency, BT=2 Gaussian shaping. Real white noise variance 1; signal power (2500/6000) × 10^(SNR/10) while active. No fading or drift. Clean generator and decoder share ft8_lib encoding conventions. Seed 17 was used for development only.

Independent waveform check: WSJT-X ft8sim, `K1ABC W9XYZ EN37`, 1247.34 Hz, DT 0.17, zero Doppler and delay, −22 dB, 40 files. WSJT-X recovered 7, DeepFT8 32, including all 7. This repeats one payload in different noise. Both produced zero messages from 50 pure-noise slots; that is too small a sample to establish a rare false-alarm rate.

DeepFT8 ranks coherent matches within the three sync blocks and tests competing carrier offsets across them. It projects the data onto the estimated phase and exchanges soft information between eight-tone symbol choices and LDPC parity checks. A conventional soft-bit fallback and CRC validation are included. Median processing time for the coherent search on the controlled set: 0.55 s per finished slot.

## X6200 reception

14 separate 15-second slots including one live end-to-end check, not a continuous sample. The coherent branch alone returned 140 messages versus 434 from jt9. Rapid phase changes, overlap and receiver effects are plausible limitations, not isolated causes. One apparent improvement at 149 Hz was also decoded by jt9 with `-L 100`; excluded. Two more frequency-shifted copies had text already present in the slot; excluded.

For each jt9 message we can re-encode, the second pass estimates timing and frequency from the reconstructed modulation, smooths the residual complex gain and subtracts the fitted waveform. Re-running jt9 yielded **8 additional message occurrences** (6 distinct texts), for 442 combined, +1.84%. All eight came from cancellation, not the coherent branch. Five matched another slot’s baseline payload, frequency and timing, including repeated `CQ KQ4LTA EM92`. The others remain unconfirmed. Repetition supports plausibility, not ground truth. One slot was used to develop cancellation. No universal on-air sensitivity gain is established.

Hybrid processing median 6.45 s, maximum 8.78 s after resampling. Suitable for this passive replay experiment, not immediate QSO replies. No persistent receiver was activated. The next experiment should target shorter phase-tracking intervals on fading paths and test on unseen recordings across bands.

## Local evidence

Run `python3 -m deepft8.research.report data/hold-*.jsonl data/verify.jsonl data/null.jsonl data/*hybrid.jsonl` in the project. The data directory is local and ignored by Git. See README.md for regeneration.
