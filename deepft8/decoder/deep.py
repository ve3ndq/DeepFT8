"""Blind coherent FT8 receiver for slowly varying channels; 12 kHz audio."""
import ctypes as ct
from pathlib import Path
import numpy as np
from scipy import fft, ndimage

CODEC = ct.CDLL(str(Path(__file__).resolve().parents[2]/'vendor/codec.so'))
CODEC.tones_for.argtypes = [ct.c_char_p, ct.c_void_p]
CODEC.recover.argtypes = [ct.c_void_p, ct.c_char_p]
SYNC = np.array([3, 1, 4, 0, 6, 5, 2])
BLOCKS = np.arange(3)*36
PILOTS = (BLOCKS[:, None]+np.arange(7)).ravel()
DATA = np.delete(np.arange(79), PILOTS)
GRAY = np.array([0, 1, 3, 2, 5, 6, 4, 7])
BITS = (np.arange(8)[:, None] & [4, 2, 1]) != 0
RATE = 12000


def encode(text):
    tones = np.empty(79, np.uint8)
    if not CODEC.tones_for(text.encode(), tones.ctypes.data):
        raise ValueError(text)
    return tones


def unpack(metrics):
    scores = metrics[:, GRAY]
    llr = np.stack([scores[:, b].max(1)-scores[:, ~b].max(1) for b in BITS.T], axis=1)
    scale = llr.std()
    if not scale > 0:
        return None
    soft = np.ascontiguousarray(llr*(2.83/scale), dtype=np.float32)
    text = ct.create_string_buffer(128)
    if CODEC.recover(soft.ctypes.data, text):
        return text.value.decode('ascii',errors='replace')
    return None


def simulate(text, hz, start, snr, seed):
    # Real AWGN variance 1, one-sided noise density 1/6000 per Hz.
    x = np.random.default_rng(seed).normal(size=15*RATE)
    tones = np.repeat(encode(text).astype(float), 1920)
    smooth = ndimage.gaussian_filter1d(tones, 1920/(2**.5*10.672892), mode='nearest')
    phase = np.cumsum((hz+smooth*6.25)*(2*np.pi/RATE))
    i = round(start*RATE)
    x[i:i+len(phase)] += np.sqrt(2*2500/6000*10**(snr/10))*np.cos(phase)
    return x


def candidates(x, limit):
    # Whole cycles per tone per symbol: demodulated phase repeats at symbol
    # boundaries. Search residual carrier error within each half-tone bin.
    windows = np.lib.stride_tricks.sliding_window_view(x, 1920)[::240]
    s = fft.rfft(windows, 3840, axis=1)[:, :984]
    bins = np.arange(32, 961)
    n = 111
    z = np.stack([s[8*i:8*i+n, bins+2*k] for i,k in zip(PILOTS,np.tile(SYNC,3))])
    z = z.reshape(3,7,n,-1)
    z[:,1::2,:,1::2] *= -1
    norm = np.sqrt((abs(z)**2).sum(axis=(0,1)))
    # Per-bin energy floor avoids overvaluing the receiver's stop band.
    floor = ndimage.median_filter(np.median(abs(s)**2,axis=0),size=31)[bins+7]
    local = np.sqrt(21*floor/.693)+1e-12
    norm = np.sqrt(np.maximum(norm,local)*local)
    best = np.zeros_like(norm)
    offset = np.zeros_like(norm)
    for df in np.arange(-1.6,1.61,.4):
        rot = np.exp(-2j*np.pi*df*.16*np.arange(7)).astype('complex64')
        val = abs((z*rot[None,:,None,None]).sum(axis=1)).sum(axis=0)/norm
        offset[val>best] = df
        np.maximum(best,val,out=best)
    peaks = (best == ndimage.maximum_filter(best,size=(7,3))) & (best>2.65)
    ii,jj = np.nonzero(peaks)
    for k in np.argsort(-best[ii,jj])[:limit]:
        i,j = ii[k],jj[k]
        yield bins[j]*3.125+offset[i,j], i*.02


# 200 Hz complex baseband, 32 samples/symbol. Search +/- 50 ms and
# resolve aliases due to 5.76 s spacing between pilot blocks.
FS = 200
OFF = np.arange(-40,41)/50
REF = np.exp(-2j*np.pi*(np.repeat(PILOTS,32)*.16+np.tile(np.arange(32),21)/FS)[None,:]*OFF[:,None])
TONE = np.exp(-2j*np.pi*np.arange(8)[:,None]*np.arange(32)/32)
SYNC_REF = np.tile(TONE[SYNC].ravel(),3)
WEIGHT = np.tile(np.minimum(1,np.minimum(np.arange(32),32-np.arange(32))/3),21)
BANK = (REF*SYNC_REF*WEIGHT).astype('complex64')


def hypotheses(spec, freq, start):
    center = round(freq*15)
    indices = center + np.fft.ifftshift(np.arange(-1500,1500))
    y = fft.ifft(spec[indices % len(spec)])
    slots = np.arange(max(0,round(start*FS)-10), min(473,round(start*FS)+11))
    indices = (PILOTS[:,None]*32+np.arange(32)).ravel()
    sync = y[slots[:,None]+indices]
    grid = sync @ BANK.T
    power = abs(grid)**2
    profile = power.max(axis=0)
    peaks = np.flatnonzero(profile==ndimage.maximum_filter1d(profile,7))
    for j in peaks[np.argsort(-profile[peaks])[:4]]:
        if profile[j]<.45*profile.max():
            break
        i = power[:,j].argmax()
        df = OFF[j]
        if 0<j<len(OFF)-1:
            a,b,c = power[i,j-1:j+2]
            if 2*b>a+c:
                df += .01*(c-a)/(2*b-a-c)
        phase = np.angle(grid[i,j])-2*np.pi*(df-OFF[j])*6.32
        segment = y[slots[i]:slots[i]+79*32]
        signal = segment*np.exp(-1j*(phase+2*np.pi*df*np.arange(len(segment))/FS))
        values = fft.fft(signal.reshape(79,32))[:,:8]
        yield center/15+df,slots[i]/FS,values


def joint(metrics):
    scale = metrics.std()
    if not scale > 0:
        return None
    soft = np.ascontiguousarray(np.clip(metrics*(2.85/scale),-14,14),dtype=np.float32)
    text = ct.create_string_buffer(128)
    if CODEC.joint(ct.c_void_p(soft.ctypes.data),text):
        return text.value.decode('ascii',errors='replace')
    return None


def search(x, limit=50):
    x = np.asarray(x,dtype=np.float32)
    spec = fft.fft(x)
    hits = []
    for f,t in candidates(x,limit):
        for hz,dt,z in hypotheses(spec,f,t):
            text = joint(z[DATA].real) or unpack(z[DATA].real)
            if text:
                if not any(text==m and abs(hz-g)<3 for g,_,m in hits):
                    hits.append((float(hz),float(dt),text))
                break
    return hits
