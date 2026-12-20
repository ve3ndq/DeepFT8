"""D6.1 offline timing trial. No reference or live receiver inputs."""
import numpy as np
from scipy import fft

from deepft8.decoder import deep, discovery, integrity, refine, tracking, trellis, waveform
from . import d5_bench


def decode(x):
    """Keep frozen D5 and incremental detections separate for paired scoring."""
    result = d5_bench.decode(x.view())
    baseline = result['base'] + result['limited']
    return baseline, extra(x, baseline)


def extra(x, baseline):
    """Return only new edge hits; times are relative to the original slot."""
    if x.shape != (180000,) or not np.isfinite(x).all():
        raise ValueError('Expected one complete 12 kHz slot')
    known = tracking.texts(baseline)
    found = {}
    # Move each edge into the full-frame search. Zero fill; never wrap audio.
    for shift in (1.8, -1.8):
        y = refine.shifted(np.asarray(x, dtype=np.float32), round(12000*shift))
        spec = fft.fft(y)
        attempts = 0
        for f, t in discovery.peaks(y, 80):
            if .06 < t-shift < 2.30:
                continue
            hz, start, z = refine.local(spec, f, t)
            start -= shift
            if not 100 <= hz <= 3000 or 0 <= start <= 2.36:
                continue
            attempts += 1
            text = deep.joint(trellis.metrics(z[None], width=.38, cq=False)[0])
            if not text:
                text = deep.joint(tracking.metrics(z)) or trellis.turbo(z)
            if text and '<' not in text and text not in known and text not in found:
                if integrity.score(z, waveform.decoded(text)).accept:
                    found[text] = (hz, start, str(text))
            if attempts >= 12:
                break
    return list(found.values())
