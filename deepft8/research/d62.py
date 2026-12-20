"""Offline D6.2: retain D6.1 and recheck rejected D3 candidates separately."""
from collections import Counter

import numpy as np

from deepft8.decoder import integrity, peel, tracking
from . import d5_interference, d61, residual_pass


def eligible(evidence):
    """Necessary but not sufficient. Also usable with archived D4.1 evidence."""
    return (not evidence.accept and evidence.valid_text and evidence.data >= 30
            and evidence.sync >= 7 and evidence.coherence >= 2.8)


def recheck(z, frame, evidence=None):
    # Long-term phase can wander. Require consistent phase steps between
    # adjacent symbols, with each symbol normalized against all eight tones.
    if not eligible(evidence or integrity.score(z, frame)) or '<' in frame:
        return False
    signal = z[np.arange(79), frame.tones] / np.maximum(np.linalg.norm(z, axis=1), 1e-12)
    steps = signal[1:] * signal[:-1].conj()
    total = abs(steps).sum()
    return bool(total > 0 and abs(steps.sum()) >= .5*total)


class Rechecks:
    """Observe rejected candidates without changing the shared D3 pass."""

    def __init__(self):
        self.attempts = Counter()
        self.passed = set()

    def observe(self, z, frame, evidence):
        self.attempts[str(frame)] += 1
        if recheck(z, frame, evidence):
            self.passed.add(str(frame))

    def extra(self, raw, established):
        known = tracking.texts(established)
        # Raw stores only the first coordinates. Exclude ambiguous hypotheses.
        return [hit for text, hit in raw.items() if text in self.passed
                and self.attempts[text] == 1 and text not in known]


def decode(x):
    """Run the D5 baseline once, without letting rechecks alter subtraction."""
    if x.shape != (180000,) or not np.isfinite(x).all():
        raise ValueError('Expected one complete 12 kHz slot')
    x = x.view()
    x.flags.writeable = False
    raw, checks = {}, Rechecks()
    primary = integrity.baseline(x, original=raw, rejected=checks.observe)
    base = primary + residual_pass.extra(x, primary, 25)[0]
    residual, _ = peel.subtract(x, residual_pass.templates(base))
    baseline = base + d5_interference.retry(d5_interference.suppress(residual),
                                            tracking.texts(base), 32)
    edges = d61.extra(x, baseline)
    additions = checks.extra(raw, baseline + edges)
    return baseline, edges, additions
