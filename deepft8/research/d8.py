"""D8: combine adjacent same-parity residuals, never copied messages."""
import hashlib

import numpy as np
from scipy import fft

from deepft8.decoder import deep, discovery, integrity, peel, refine, tracking, trellis, waveform
from . import d71, residual_pass


def observations(x, baseline):
    residual, _ = peel.subtract(x, residual_pass.templates(baseline))
    spec = fft.fft(residual)
    peaks = [refine.local(spec, f, t) for f, t in discovery.peaks(residual, 64)]
    if not peaks:
        return []
    scores = trellis.metrics(np.stack([z for _, _, z in peaks]))
    return [(f, t, z, np.clip(s/max(s.std(), 1e-9), -4, 4))
            for (f, t, z), s in zip(peaks, scores, strict=True) if 100 <= f <= 3000]


def supported(z, frame):
    # Require evidence beyond the common CQ prefix and in both data blocks.
    wins = abs(z).argmax(axis=1) == frame.tones
    return (integrity.score(z, frame).accept and wins[17:36].sum() >= 6
            and wins[43:72].sum() >= 10)


def combine(previous, current, baseline):
    known = tracking.texts(baseline)
    found = []
    for f, t, z, scores in current:
        if any(abs(f-hz) < 3 and abs(t-dt) < .16 for hz, dt, _ in baseline):
            continue
        matches = [o for o in previous if abs(o[0]-f) <= 3 and abs(o[1]-t) <= .16]
        if len(matches) != 1:
            continue
        _, _, old, prior = matches[0]
        text = deep.joint(scores+prior)
        if not text or '<' in text or text in known:
            continue
        frame = waveform.decoded(text)
        if supported(z, frame) and supported(old, frame):
            found.append((f, t, frame))
            known.add(text)
    return found


class Combiner:
    def __init__(self):
        self.reset()

    def reset(self):
        self.last = None
        self.slots = {}

    def add(self, epoch, dial, x, baseline):
        if epoch % 15 or not dial or x.shape != (180000,) or not np.isfinite(x).all():
            self.reset()
            raise ValueError('Expected aligned complete 12 kHz slot and dial')
        if self.last != (epoch-15, dial):
            self.reset()
        key = epoch % 30
        digest = hashlib.sha256(x.tobytes()).digest()
        if any(digest == entry[0] for entry in self.slots.values()):
            self.reset()
            return []
        current = observations(x, baseline)
        previous = self.slots.get(key, (None, []))[1]
        self.slots[key] = digest, current
        self.last = epoch, dial
        return combine(previous, current, baseline)

    def decode(self, epoch, dial, x):
        base, retry = d71.decode(x)
        return base, retry, self.add(epoch, dial, x, base+retry)
