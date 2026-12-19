"""Blind FT8 synchronization and iterative decoding on 12 kHz audio."""
import numpy as np
from scipy import fft, ndimage

from deepft8.decoder import deep
from deepft8.decoder import tracking
from deepft8.decoder import peel


def peaks(x,limit=80):
    x=np.asarray(x,dtype=np.float32)
    if x.shape!=(180000,) or not np.isfinite(x).all():
        raise ValueError('Expected 15 seconds at 12 kHz')
    if not x.any():
        return
    # Normalize each sync observation against the other tones nearby, so
    # one strong transmitter cannot fill the list with spurious peaks.
    windows=np.lib.stride_tricks.sliding_window_view(x,1920)[::240]
    s=fft.rfft(windows,3840,axis=1)[:,:984]
    amp=abs(s)
    floor=ndimage.uniform_filter1d(amp,17,axis=1)
    z=s/(floor+np.max(amp)*1e-7)
    bins=np.arange(32,961)
    n=119
    pilots=np.stack([z[8*i:8*i+n,bins+2*k] for i,k in zip(deep.PILOTS,np.tile(deep.SYNC,3))])
    pilots=pilots.reshape(3,7,n,-1)
    pilots[:,1::2,:,1::2]*=-1
    strength=abs(pilots).mean(axis=(0,1))
    best=np.zeros_like(strength)
    offset=np.zeros_like(strength)
    for df in np.arange(-1.6,1.61,.4):
        rot=np.exp(-2j*np.pi*df*.16*np.arange(7)).astype('complex64')
        score=abs((pilots*rot[None,:,None,None]).mean(axis=1)).mean(axis=0)
        offset[score>best]=df
        np.maximum(best,score,out=best)
    rank=best+.7*strength
    keep=(rank==ndimage.maximum_filter(rank,size=(9,3))) & (rank>1.25)
    ii,jj=np.nonzero(keep)
    for k in np.argsort(-rank[ii,jj])[:limit]:
        i,j=ii[k],jj[k]
        yield float(bins[j]*3.125+offset[i,j]),float(i*.02)


def supports(z,text):
    # Reject implausible list/AP outputs using the observed data tones,
    # excluding the known CQ prefix and sync symbols from this sanity check.
    if not text or '<' in text:
        return False
    try:
        tones=deep.encode(text)
    except ValueError:
        return False
    idx=deep.DATA[10:]
    energy=abs(z[idx])
    if not energy.any():
        return False
    return np.count_nonzero(energy.argmax(axis=1)==tones[idx])>=21


def rescue(x,limit=48, *, verify=None, original=None):
    # Include transmissions crossing either edge of the full-frame search.
    # Zero padding, never wrapping, to avoid inventing adjacent-slot evidence.
    from deepft8.decoder.trellis import metrics,osd,turbo
    options=[]
    for shift,cap in ((0,limit),(.8,limit//2),(-.64,limit//2)):
        n=round(12000*shift)
        y=np.asarray(x,dtype='f')
        if n>0:
            y=np.pad(y[:-n],(n,0))
        if n<0:
            y=np.pad(y[-n:],(0,-n))
        spec=fft.fft(y)
        count=0
        for f,t in peaks(y,limit*5):
            if (shift>0 and t>shift+.04) or (shift<0 and t<2.32+shift):
                continue
            for hz,dt,z in deep.hypotheses(spec,f,t):
                options.append((float(hz),float(dt-shift),z))
            count+=1
            if count>=cap:
                break
    if not options:
        return []
    batch=np.stack([z for _,_,z in options])
    found={}
    for width,cq in ((.32,False),(.42,True)):
        scores=metrics(batch,width=width,cq=cq)
        probs=scores[:,:,deep.GRAY]
        llrs=np.stack([probs[:,:,b].max(2)-probs[:,:,~b].max(2) for b in deep.BITS.T],axis=2)
        for (f,t,z),score,llr in zip(options,scores,llrs):
            text=deep.joint(score)
            if not text and not cq:
                text=turbo(z)
            ordered = not text
            if ordered:
                text=osd(llr.ravel())
            if supports(z,text) and (not cq or text.startswith('CQ ')):
                if original is not None:
                    original.setdefault(text, (f,t,text))
                if ordered and verify is not None:
                    from deepft8.decoder import waveform
                    if not verify('rescue', z, waveform.decoded(text), cq):
                        continue
                found.setdefault(text,(f,t,text))
    return list(found.values())


def decode(x,passes=3,limit=80,finish=False):
    rounds=[]
    seen=set()
    residual=x
    for i in range(passes):
        fresh=[]
        for hit in tracking.search(residual,limit,finder=peaks):
            f,t,m=hit
            if 100<=f<=3000 and m not in seen:
                seen.add(m)
                fresh.append(hit)
        rounds.append(fresh)
        if not fresh or (not finish and i+1==passes):
            break
        residual,accepted=peel.subtract(residual,fresh)
        if not accepted:
            break
    if finish:
        rounds.append([h for h in rescue(residual,limit=40)
                       if h[2] not in seen and 100<=h[0]<=3000])
    return rounds
