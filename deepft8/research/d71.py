"""Blind weak-signal retry after D6.3, with optional per-peak diagnostics."""
import numpy as np
from scipy import fft, ndimage, special

from deepft8.decoder import deep, discovery, integrity, peel, refine, tracking, trellis, waveform
from . import d5_interference, d63, residual_pass


# A residual error of 0.1 Hz can erase a whole-frame coherent sum.
# Fit it using only the three known synchronization blocks.
BANK = np.exp(-2j*np.pi*np.arange(-16, 17)[:, None]*np.arange(79)/256)


def metrics(z):
    if z.shape != (79, 8) or not np.isfinite(z).all():
        raise ValueError('Expected a finite 79 by 8 observation')
    rms = np.sqrt(np.mean(abs(z)**2, axis=1, keepdims=True))
    y = z / np.maximum(.6*rms + .4*np.median(rms), 1e-12)
    pilots = y[deep.PILOTS, np.tile(deep.SYNC, 3)]
    sums = BANK[:, deep.PILOTS] @ pilots
    best = abs(sums).argmax()
    y = y * BANK[best, :, None]
    phase = sums[best] / max(abs(sums[best]), 1e-12)
    score = (y*phase.conjugate()).real
    for width in (9., 4.):
        soft = special.softmax(2.6*score, axis=1)
        symbols = (soft*y).sum(axis=1)
        symbols[deep.PILOTS] = 2*pilots*BANK[best, deep.PILOTS]
        # Exclude each symbol from its own phase estimate. A deep fade
        # reduces the weight of the projection, not just its magnitude.
        radius = int(4*width)
        kernel = np.exp(-.5*(np.arange(-radius, radius+1)/width)**2)
        kernel[radius] = 0
        avg = ndimage.convolve1d(symbols, kernel, mode='constant')
        norm = ndimage.convolve1d(abs(symbols), kernel, mode='constant')
        gain = avg/np.maximum(norm, 1e-12)
        score = (y*gain.conj()[:, None]).real + (1-abs(gain[:, None]))*abs(y)
    return score[deep.DATA]


def attempt(scores):
    text = deep.joint(scores)
    if text:
        return text, 'joint'
    # Marginalize all four tones for each bit value instead of max-log.
    p = scores[:, deep.GRAY]
    p = p*(2.85/max(p.std(), 1e-12))
    llr = np.stack([special.logsumexp(p[:, b], axis=1) - special.logsumexp(p[:, ~b], axis=1)
                    for b in deep.BITS.T], axis=1)
    return trellis.osd(llr.ravel()), 'osd'


def candidates(residual, magnitude):
    spec = fft.fft(residual)
    for rank, (f, t) in enumerate(discovery.peaks(residual, 32), 1):
        hz, start, z = refine.local(spec, f, t)
        scores = tracking.metrics(z, phase=False) if magnitude else metrics(z)
        yield rank, f, t, 0., hz, start, z, scores

    # A weak peak can be more than one local fit radius (1.6 Hz) off.
    # Refit both flanks after limiting outliers; batch the phase trellis.
    limited = d5_interference.suppress(residual)
    spec = fft.fft(limited)
    options = [(rank, f, t, offset, *refine.local(spec, f+offset, t))
               for rank, (f, t) in enumerate(discovery.peaks(limited, 16), 1)
               for offset in (-2.1, 2.1)]
    if not options:
        return
    batch = np.stack([o[-1] for o in options])
    scores = ([tracking.metrics(z, phase=False) for z in batch] if magnitude
              else trellis.metrics(batch))
    for option, score in zip(options, scores, strict=True):
        yield (*option, score)


def extra(x, baseline, *, trace=None, magnitude=False):
    if x.shape != (180000,) or not np.isfinite(x).all():
        raise ValueError('Expected one complete 12 kHz slot')
    residual, _ = peel.subtract(x, residual_pass.templates(baseline))
    known = tracking.texts(baseline)
    found = []
    for rank, f, t, offset, hz, start, z, scores in candidates(residual, magnitude):
        row = dict(rank=rank, peak=[f, t], offset=offset, hz=hz, start=start, status='out of band')
        if trace is not None:
            trace.append(row)
        if not 100 <= hz <= 3000:
            continue
        text, method = attempt(scores)
        row.update(method=method, text=text, status='no codeword')
        if not text:
            continue
        frame = waveform.decoded(text)
        evidence = integrity.score(z, frame)
        row.update(evidence=vars(evidence))
        if not evidence.accept:
            row['status'] = 'integrity'
        elif '<' in text:
            row['status'] = 'unresolved'
        elif text in known:
            row['status'] = 'duplicate'
        else:
            row['status'] = 'accepted'
            known.add(text)
            found.append((hz, start, text))
    return found


def decode(x, *, trace=None):
    baseline = sum(d63.decode(x), [])
    return baseline, extra(x, baseline, trace=trace)
