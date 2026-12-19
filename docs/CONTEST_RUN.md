# Paired contest replay harness

This is a research workflow, not a bundled benchmark. The original recordings, manifests and checkpoints are private. Even the dry run needs those inputs. For a public sample, follow the [offline quick start](../README.md#try-a-recording-without-a-radio). For the optional JTDX Contest decoder, see [setup](CONTEST_SETUP.md).

Prepares 99 hash-checked field slots and 50 regenerated, labelled probe mixes. Only the default run starts the isolated JTDX Contest decoder. The dry run and summary reuse the saved WSJT-X and D3 records. `contest_cli.decode(path)` returns `{'messages':[{'text':str,'hz':number,'start':seconds}], 'seconds':float, 'raw':str}`.

```sh
# Verify exact PCM pairings; regenerate and hash-check all 50 probe mixes/truths
OPENBLAS_NUM_THREADS=1 python3 -m deepft8.research.contest_bench --dry-run

# Sequential replay; exclusive atomic per-slot checkpoints
OPENBLAS_NUM_THREADS=1 python3 -m deepft8.research.contest_bench --outdir contest-results

# Summary-only: no contest decoder import/invocation; verifies saved inputs/checkpoints
OPENBLAS_NUM_THREADS=1 python3 -m deepft8.research.contest_bench --summary-only --outdir contest-results

# Matched analysis of the local run, permitting missing slots but not bad checkpoints
OPENBLAS_NUM_THREADS=1 python3 -m deepft8.research.contest_report --partial

# Project tests only; exclude third-party source trees
OPENBLAS_NUM_THREADS=1 python3 -m pytest -q
```

Probe audio is recreated with `inject.mix` using each stored seed, then both mixed PCM SHA-256 and exact truth are checked before decode. A real 12 kHz mono WAV using the original UTC basename is written in a temporary directory. Field decode inputs similarly use exact 12 kHz mono PCM only after its saved hash matches. Results publish atomically by exclusive hard-link only after successful decode/serialization; failures leave no checkpoint. Existing checkpoints are checked against their slot, source/hash, and truth before reuse.

The baseline summary uses `field.join`, including the separately saved `continuous-01` D3 set paired with `continuous-ref`. It checks D3=2763, MT=2553, standard=2498, and MT∪standard=2634 per-slot unique-message totals. These are not Contest results. Use `contest_report.py` for actual paired Contest scoring. Its defaults are `data/contest-rc13-run1` and `data/contest-rc13-controls`. Without `--partial` it requires all 149 checkpoints. Both modes require the full 50 shuffled controls. No missing input counts as a silent slot.

The report reparses each raw output, checks the five-member profile, filters to 100–3000 Hz, scores each distinct text once per slot, and matches labelled targets by text, frequency (<3 Hz) and start time (<0.4 s). Treat per-corpus four-slot block intervals as descriptive. The pooled interval crosses corpus boundaries. Controls reproduce the D3 shuffle order and seeds (99120 + index) and verify the Contest mixed hash. Probes use generated reports between randomized calls, not the full variety of on-air messages. They measure signal power relative to added white noise, not absolute radio sensitivity. See `CONTEST_SETUP.md` for the precise RC profile.
