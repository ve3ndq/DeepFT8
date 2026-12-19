# Contributing to DeepFT8

Start with the [offline example](README.md#try-a-recording-without-a-radio) and [architecture](docs/ARCHITECTURE.md). The current target is receive-only use with an X6200 running OpenX6X00. Please discuss new platforms or radio-control features before implementing them.

## Development loop

1. Work on a short-lived branch. From the checkout root, activate the virtual environment described in the README. Run `make deps` once, then `make test` to build the native library and run pytest.
2. Add a failing regression test under `tests/`. Run the focused test with `python3 -m pytest -q tests/test_cli.py` (substitute your file). Keep public tests independent of station access and private recordings.
3. Run `make test` again and `git diff --check`. Inspect skips with `python3 -m pytest -rs`. Tests requiring local recordings or external reference tools may skip; report that separately from a complete comparison. CI exercises a public recording, not live hardware.
4. Update the appropriate guide under `docs/`. Use `python3 -m deepft8` for user commands and `python3 -m deepft8.research.<module>` for research tools with a command-line entry point.

## What to report

For bugs, give the revision, OS, Python version, command, expected and actual behaviour, and whether the public demo reproduces it. For live-only issues include the firmware version, UTC timing, and whether audio stopped during TX or a reconnect.

For decoder changes, compare identical PCM with pinned decoder settings. State the sample size, held-out data, hits unique to each side, unverified outputs, negative controls and processing time. Do not infer a sensitivity gain in dB from message counts. See [field comparisons](docs/FIELD.md) and [labelled probes](docs/PROBES.md).

Inspect `git diff --cached` before submission. Keep station settings, certificate fingerprints, private addresses, captures, logs, databases and downloaded dependencies out of commits and issue attachments. Use synthetic fixtures or link to a redistributable upstream sample. Do not submit third-party code without documenting its origin and licence. The project licence is still undecided.
