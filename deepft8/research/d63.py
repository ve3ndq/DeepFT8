"""Offline type 0.1 DXpedition receiver."""
import ctypes as ct

import numpy as np
from scipy import fft

from deepft8.decoder import deep, discovery, integrity, peel, refine, trellis, waveform
from . import d62, residual_pass

_bp = deep.CODEC['bp_decode']
_bp.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.POINTER(ct.c_int)]
_bp.restype = None
_ordered = deep.CODEC['ordered']
_ordered.argtypes = [ct.c_void_p, ct.c_void_p]
_ordered.restype = ct.c_int
_encode = deep.CODEC['ft8_encode']
_encode.argtypes = [ct.c_void_p, ct.c_void_p]
_encode.restype = None


class Expedition(waveform.Frame):
    hash10: int


def _call(number):
    # The two addressees must be standard 28-bit calls, not special tokens.
    number -= 2063592 + 4194304
    if number < 0:
        return None
    letters = ' ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    alnum = '0123456789' + letters[1:]
    text = ''
    for alphabet in (letters, letters, letters, '0123456789', alnum, ' '+alnum):
        number, index = divmod(number, len(alphabet))
        text = alphabet[index] + text
    if text.startswith('3D0') and text[3] != ' ':
        text = '3DA0' + text[3:]
    elif text[0] == 'Q' and text[1].isalpha():
        text = '3X' + text[1:]
    text = text.strip()
    return text if not number and len(text) >= 3 and ' ' not in text else None


def _frame(bits):
    if bits.shape != (174,):
        raise ValueError('Expected a complete FT8 codeword')
    # Type 0.1: two calls, 10-bit Fox identifier, report, n3=1 and i3=0.
    if not np.array_equal(bits[71:77], [0, 0, 1, 0, 0, 0]):
        return None
    payload = np.packbits(bits[:77])
    tones = np.empty(79, np.uint8)
    _encode(payload.ctypes.data, tones.ctypes.data)
    # Re-encoding regenerates CRC and parity. Require all 174 bits to match.
    if not np.array_equal(deep.BITS[np.argsort(deep.GRAY)[tones[deep.DATA]]].ravel(), bits):
        return None
    value = int.from_bytes(payload.tobytes(), 'big') >> 3
    first = _call(value >> 49)
    second = _call((value >> 21) & 0xfffffff)
    if not first or not second:
        return None
    report = 2*((value >> 6) & 31) - 30
    frame = Expedition(f'{first} RR73; {second} <...> {report:+03d}', tones)
    frame.hash10 = (value >> 11) & 1023
    return frame


def unpack(scores):
    if scores.shape != (58, 8) or not np.isfinite(scores).all():
        raise ValueError('Expected 58 finite eight-tone observations')
    scores = scores[:, deep.GRAY]
    llr = np.stack([scores[:, b].max(1)-scores[:, ~b].max(1) for b in deep.BITS.T], axis=1)
    scale = llr.std()
    if not scale:
        return None
    soft = np.ascontiguousarray(llr*(2.83/scale), dtype=np.float32)
    bits = np.empty(174, np.uint8)
    errors = ct.c_int()
    _bp(soft.ctypes.data, 35, bits.ctypes.data, ct.byref(errors))
    if errors.value and not _ordered(soft.ctypes.data, bits.ctypes.data):
        return None
    return _frame(bits)


def search(x, baseline=()):
    if x.shape != (180000,) or not np.isfinite(x).all():
        raise ValueError('Expected one complete 12 kHz slot')
    if baseline:
        x, _ = peel.subtract(x, residual_pass.templates(baseline))
    x = np.asarray(x, dtype=np.float32)
    spec = fft.fft(x)
    found = {}
    peaks = [refine.local(spec, f, t) for f, t in discovery.peaks(x, 32)]
    if not peaks:
        return []
    batch = trellis.metrics(np.stack([z for _, _, z in peaks]))
    for (hz, start, z), scores in zip(peaks, batch, strict=True):
        if not 100 <= hz <= 3000:
            continue
        frame = unpack(scores)
        if frame and integrity.score(z, frame).accept:
            found.setdefault((str(frame), frame.hash10), (hz, start, frame))
    return list(found.values())


def decode(x):
    """Return the three D6.2 groups followed by type 0.1 observations."""
    baseline, edges, checks = d62.decode(x)
    return baseline, edges, checks, search(x, baseline)
