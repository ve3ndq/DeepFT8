"""Isolated adapter for the pinned JTDX Contest rc13 jtdxjt9 file decoder."""
from __future__ import annotations

import os
import re
import time
import subprocess
import tempfile
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DECODER = ROOT / "vendor/contest/appimage/extracted/usr/bin/jtdxjt9"
LIBDIR = DECODER.parent.parent / "lib"
# rc13's RX-only Ensemble preset: SWL on, five SWL cycles, sensitivity 1,
# alternate pass enabled, five ensemble members. Four threads do not satisfy
# the preset's two-pass/alternate thresholds, but -X remains explicit as requested.
ENSEMBLE_OPTIONS = ("-8", "-W", "-K", "5", "-E", "1", "-X", "-M", "5", "-j", "4")
_DECODE_LINE = re.compile(r"^\s*(\d{6})\s+(-?\d+)\s+(-?\d+(?:\.\d+)?)\s+(\d+)\s+~\s*(.*?)\s*$")


def parse_output(raw: str, seconds: float) -> dict:
    messages = []
    for line in raw.splitlines():
        if "~" not in line or line.startswith('<DecodeDeleted>'):
            continue
        match = _DECODE_LINE.match(line)
        if not match:
            raise ValueError(f"Malformed decoder message line: {line!r}")
        _utc, _snr, dt, hz, text = match.groups()
        # decoder.f90:2050: a26 followed by service marker, not payload.
        text = line.split('~', 1)[1][1:27].strip()
        if not text:
            raise ValueError(f"Empty decoder message: {line!r}")
        messages.append({"text": text, "hz": int(hz), "start": float(dt) + .5})
    return {"messages": messages, "seconds": float(seconds), "raw": raw}


def _wav_seconds(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as stream:
            rate = stream.getframerate()
            if rate <= 0 or stream.getnframes() <= 0:
                raise ValueError("WAV has invalid sample rate or no frames")
            return stream.getnframes() / rate
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"Invalid WAV file: {path}") from exc


def decode(path: str | os.PathLike) -> dict:
    wav_path = Path(path).expanduser().resolve(strict=True)
    _wav_seconds(wav_path)
    if not DECODER.is_file():
        raise FileNotFoundError(f"rc13 decoder not found: {DECODER}")
    if not LIBDIR.is_dir():
        raise FileNotFoundError(f"rc13 bundled library directory not found: {LIBDIR}")
    with tempfile.TemporaryDirectory(prefix="contest-cli-") as isolated:
        work = Path(isolated)
        env = {"PATH": "/usr/bin:/bin", "HOME": str(work / "home"), "TMPDIR": str(work / "tmp"),
               "LD_LIBRARY_PATH": str(LIBDIR), "OMP_NUM_THREADS": "4"}
        Path(env["HOME"]).mkdir()
        Path(env["TMPDIR"]).mkdir()
        before = time.perf_counter()
        run = subprocess.run([str(DECODER), *ENSEMBLE_OPTIONS, str(wav_path)], cwd=work,
                             env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, timeout=240, check=False)
        if run.returncode:
            raise RuntimeError(f"jtdxjt9 failed ({run.returncode}): {run.stderr.strip() or run.stdout.strip()}")
        if '<DecodeFinished>' not in run.stdout:
            raise RuntimeError('Missing decode completion marker: ' + run.stderr[-300:])
        return parse_output(run.stdout, time.perf_counter() - before)
