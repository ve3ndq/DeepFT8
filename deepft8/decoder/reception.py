"""Post-decode SNR from the original 12 kHz receiver PCM, never the residual."""
import numpy as np
from scipy import fft
from deepft8.decoder import peel


def estimate(x, hz, start, frame):
    if not 100 <= hz <= 3000 or ('<' in frame and not hasattr(frame, 'tones')):
        return None
    try:
        ref = peel.template(frame)
    except ValueError:
        return None
    # Translate to complex baseband, then remove the decoded GFSK phase.
    spectrum = fft.fft(x.astype(float))
    band = fft.ifft(spectrum[(round(hz*15)+peel.BINS) % len(spectrum)])
    pos = round(start*peel.FS) + np.arange(peel.N).reshape(79, peel.SPS)
    valid = (pos[:,0] >= 0) & (pos[:,-1] < len(band))
    if valid.sum() < 40:
        return None
    mixed = band[pos[valid]] * ref.reshape(79, peel.SPS)[valid].conj()
    power = abs(fft.fft(mixed, axis=1))**2
    # Median of nearby noise bins, corrected for exponential noise power.
    noise = np.median(power[:, [-6,-5,-4,-3,-2,2,3,4,5,6]]) / np.log(2)
    signal = power[:,0].mean() - noise
    if noise <= 0 or signal <= 0:
        return None
    db = 10*np.log10(signal/noise * (peel.FS/peel.SPS)/2500)
    return round(float(db)) if np.isfinite(db) else None
