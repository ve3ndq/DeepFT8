"""Offline CQ-specific acquisition using only the fixed plain-CQ prefix, not station history."""
import numpy as np
from scipy import fft,ndimage
from deepft8.decoder import deep
from deepft8.decoder import discovery
from deepft8.decoder import refine
from deepft8.research import residual_pass
from deepft8.decoder import tracking
from deepft8.decoder import trellis


def candidates(x,limit):
    if not np.any(x):
        return []
    # Sum the first Costas block, eight zero tones, then tone 1.
    # Overlapping observations at 20 ms spacing. Frequency grid: 3.125 Hz.
    frames=np.lib.stride_tricks.sliding_window_view(np.asarray(x,dtype='f'),1920)[::240]
    bins=np.arange(32,961)
    z=fft.rfft(frames,3840,axis=1)[:,:984]
    z=z/np.maximum(ndimage.uniform_filter1d(abs(z),17,axis=1),1e-8)
    tones=np.r_[deep.SYNC,np.zeros(8,dtype=int),1]
    pilots=np.stack([z[8*i:8*i+119,bins+2*k] for i,k in enumerate(tones)])
    pilots[1::2,:,1::2]*=-1
    # Resolve fractional bin offsets by sampling the phase slope across symbols.
    spec=abs(fft.fft(pilots,n=32,axis=0))
    grid=np.arange(-8,9)
    energy=spec[grid]
    peak=energy.max(axis=0)
    df=grid[energy.argmax(axis=0)]/(32*.16)
    other=np.stack([abs(z[8*i:8*i+119,bins+2*k]) for i,k in zip(deep.PILOTS[7:],np.tile(deep.SYNC,2))])
    rank=peak+other.sum(axis=0)
    ii,jj=np.nonzero((rank==ndimage.maximum_filter(rank,size=(9,3))) & (rank>0))
    return [(float(bins[j]*3.125+df[i,j]),float(i*.02)) for k in np.argsort(-rank[ii,jj])[:limit]
            for i,j in [(ii[k],jj[k])]]


def decode(x,limit=30):
    spec=fft.fft(np.asarray(x,dtype='f'))
    options=[]
    for f,t in candidates(x,limit):
        options.extend(deep.hypotheses(spec,f,t))
        options.append(refine.local(spec,f,t))
    if not options:
        return []
    batch=np.stack([z for _,_,z in options])
    found={}
    for width in (.42,1.1):
        scores=trellis.metrics(batch,width=width,cq=True)
        for (f,t,z),score in zip(options,scores):
            text=deep.joint(score) or deep.unpack(score)
            if text and text.startswith('CQ ') and 100<=f<=3000 and discovery.supports(z,text):
                found.setdefault(text,(float(f),float(t),text))
    return list(found.values())


def extra(x,hits):
    known=tracking.texts(hits)
    return [h for h in decode(x) if h[2] not in known],0


if __name__=='__main__':
    residual_pass.run(extra)
