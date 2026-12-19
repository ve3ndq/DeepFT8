"""Refine independent Costas blocks rather than enforcing a single phase."""
import numpy as np
from scipy import fft
from deepft8.decoder import deep


TIME=np.arange(224)/200
OFF=np.linspace(-1.6,1.6,33)
BANK=(np.exp(-2j*np.pi*OFF[:,None]*TIME)*deep.SYNC_REF[:224]*deep.WEIGHT[:224]).astype('complex64')
INDEX=(deep.BLOCKS[:,None]*32+np.arange(224)).ravel()
BASE=np.fft.ifftshift(np.arange(-1500,1500))


def shifted(x,n):
    if n>0:
        return np.pad(x[:-n],(n,0))
    if n<0:
        return np.pad(x[-n:],(0,-n))
    return x


def local(spec,freq,start):
    """Fit a linear frequency track to three independent pilot spectra."""
    center=round(freq*15)
    y=fft.ifft(spec[(center+BASE)%len(spec)])
    start=round(start*200)
    slots=np.arange(max(0,start-10),min(473,start+11))
    pilots=y[slots[:,None]+INDEX].reshape(len(slots),3,224)
    scale=np.sqrt(np.mean(abs(pilots)**2,axis=2,keepdims=True))
    scores=abs((pilots/np.maximum(scale,1e-12))@BANK.T)
    # Maximise aggregate block correlation before allowing small drifts.
    i,j=np.unravel_index(scores.sum(axis=1).argmax(),(len(slots),len(OFF)))
    power=scores[i]
    weights=np.exp(.28*(power-power.max(axis=1,keepdims=True))-1.3*(OFF-OFF[j])**2)
    offsets=(weights@OFF)/np.maximum(weights.sum(axis=1),1e-12)
    df=offsets.mean()
    slope=(offsets[-1]-offsets[0])/11.52
    time=np.arange(79*32)/200-6.32
    phase=2*np.pi*(df*time+.5*slope*time**2)
    segment=y[slots[i]:slots[i]+79*32]*np.exp(-1j*phase)
    return float(center/15+df),float(slots[i]/200),fft.fft(segment.reshape(79,32))[:,:8]


from deepft8.decoder import discovery
from deepft8.decoder import tracking
from deepft8.decoder import trellis
from deepft8.decoder import waveform
from deepft8.decoder import peel


def recover(x,limit=80, *, verify=None, original=None):
    options=[]
    for n,cap in [(0,limit),(-12000,limit//2),(12000,limit//3)]:
        y=shifted(np.asarray(x,dtype=np.float32),n)
        spec=fft.fft(y)
        done=0
        for f,t in discovery.peaks(y,limit*6):
            dt=t-n/12000
            if (n<0 and dt<2.30) or (n>0 and dt>.06):
                continue
            hz,start,z=local(spec,f,t)
            options.append((hz,start-n/12000,z))
            done+=1
            if done>=cap:
                break
    if not options:
        return []
    batch=np.stack([o[2] for o in options])
    found={}
    for width,cq in [(.38,False),(.32,True)]:
        scores=trellis.metrics(batch,width=width,cq=cq)
        probs=scores[:,:,deep.GRAY]
        llrs=np.stack([probs[:,:,b].max(2)-probs[:,:,~b].max(2) for b in deep.BITS.T],axis=2)
        for (f,t,z),score,llr in zip(options,scores,llrs):
            if not 100<=f<=3000:
                continue
            text=deep.joint(score)
            if not text and not cq:
                text=deep.joint(tracking.metrics(z)) or trellis.turbo(z)
            ordered = not text
            if ordered:
                text=trellis.osd(llr.ravel())
            if not text or (cq and not text.startswith('CQ ')):
                continue
            frame=waveform.decoded(text)
            idx=deep.DATA[10:]
            # Leave the optional CQ prior and synchronization tones out.
            if (abs(z[idx]).argmax(axis=1)==frame.tones[idx]).sum()>=21:
                if original is not None:
                    original.setdefault(text, (f,t,frame))
                if ordered and verify is not None and not verify('recover', z, frame, cq):
                    continue
                found.setdefault(text,(f,t,frame))
    return list(found.values())


def decode(x, *, verify=None, original=None):
    residual=x
    seen=set()
    result=[]
    for _ in range(4):
        fresh=[h for h in tracking.search(residual,60,finder=discovery.peaks,raw=True)
               if h[2] not in seen and 100<=h[0]<=3000]
        result.append(fresh)
        seen.update(h[2] for h in fresh)
        if not fresh:
            break
        residual,accepted=peel.subtract(residual,fresh)
        if not accepted:
            break
    # Both late searches see the same immutable residual. Keep their first
    # raw hits separately so filtering cannot alter the D3 comparison.
    raw, edge = ({}, {}) if original is not None else (None, None)
    late = (discovery.rescue(residual,40,verify=verify,original=raw),
            recover(residual,verify=verify,original=edge))
    if original is not None:
        for hit in sum(result, []) + list(raw.values()) + list(edge.values()):
            if 100 <= hit[0] <= 3000:
                original.setdefault(hit[2], hit)
    for hits in late:
        result.append([h for h in hits if h[2] not in seen and 100<=h[0]<=3000])
        seen.update(h[2] for h in result[-1])
    return result
