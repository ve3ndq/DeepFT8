"""Opt-in D4.1 evidence check for ordered-statistics candidates only."""
from dataclasses import dataclass
import numpy as np
from . import deep


@dataclass(frozen=True)
class Evidence:
    data: int
    sync: int
    coherence: float
    valid_text: bool

    @property
    def accept(self):
        return self.valid_text and self.data >= 21 and (
            (self.sync >= 8 and self.coherence >= 3.2) or
            (self.sync >= 5 and self.coherence >= 5.0))


def structure(text):
    # No prefix database or station whitelist. Allow portable, hashed, contest
    # and free text. Only screen invalid delimiters and broken CQ layouts.
    if not text or not text.isascii() or not text.isprintable() or not text.strip():
        return False
    words = text.split()
    for token in words:
        if '<' in token or '>' in token:
            if not (token.startswith('<') and token.rstrip(';').endswith('>')
                    and token.count('<') == token.count('>') == 1 and len(token) > 2):
                return False
    if words[0] == 'CQ':
        return len(words) > 1 and all(not (w.startswith('/') or w.endswith('/') or '//' in w)
                                      for w in words[1:])
    return True


def score(z, frame):
    """De-hop the exact decoded tones and test phase concentration, not SNR.

    Each symbol spans an integer number of tone cycles. A matching continuous
    phase signal should concentrate near one residual carrier. Normalize each
    symbol against its whole tone bank so a burst cannot dominate the fit.
    These are correlated heuristics, not independent likelihoods.
    """
    if z.shape != (79, 8) or not np.isfinite(z).all():
        raise ValueError('Expected 79 x 8 finite complex observations')
    mag = abs(z)
    rms = np.linalg.norm(z, axis=1)
    wins = (mag.argmax(axis=1) == frame.tones) & (rms > 0)
    data = int(wins[deep.DATA[10:]].sum())
    sync = int(wins[deep.PILOTS].sum())
    signal = z[np.arange(79), frame.tones] / np.maximum(rms, 1e-12)
    # ±0.39 Hz at 6.25 symbols/sec; exclude large unrelated offsets.
    spectrum = abs(np.fft.fft(signal, 256))
    peak = spectrum[np.arange(-16, 17)].max()
    coherence = float(peak / max(np.linalg.norm(signal), 1e-12))
    return Evidence(data, sync, coherence, structure(frame))


def baseline(x, audit=None, *, original=None, rejected=None):
    """Return filtered hits, optionally collecting unfiltered D3 in original."""
    from dataclasses import asdict
    from . import refine

    def verify(stage, z, frame, cq):
        evidence = score(z, frame)
        if rejected is not None and not evidence.accept:
            rejected(z, frame, evidence)
        if audit is not None:
            audit.append(dict(stage=stage, text=str(frame), cq=cq,
                              accepted=evidence.accept, **asdict(evidence)))
        return evidence.accept

    return sum(refine.decode(x, verify=verify, original=original), [])


def decode(x, audit=None):
    from deepft8.research import residual_pass
    hits = baseline(x, audit)
    extra, _ = residual_pass.extra(x, hits, 25)
    return hits, extra
