"""Marginalize a drifting, wrapped phase with a discrete forward/backward pass."""
import numpy as np
from deepft8.decoder import deep

PHASE=np.exp(-2j*np.pi*np.arange(16)/16)
DELTA=(PHASE[:,None]*PHASE.conj()).real


def metrics(z, width=.32, strength=3.6, cq=False):
    z=np.asarray(z)
    scale=np.sqrt(np.mean(abs(z)**2,axis=-1,keepdims=True))
    # Keep a little of the absolute level as evidence during deep fades.
    floor=np.median(scale,axis=-2,keepdims=True)
    normalized=z/np.maximum(.55*scale+.45*floor,1e-12)
    likelihood=np.exp(strength*(normalized[...,None]*PHASE).real)
    evidence=likelihood.mean(axis=-2)
    evidence[...,deep.PILOTS,:]=likelihood[...,deep.PILOTS,np.tile(deep.SYNC,3),:]
    # The first 29 payload bits encode the CQ token (28 bits plus suffix).
    # This optional prior never contains callsign or locator information.
    if cq:
        evidence[...,7:16,:]=likelihood[...,np.arange(7,16),[0]*8+[1],:]
        evidence[...,16,:]=likelihood[...,16,:2,:].mean(axis=-2)
    kernel=np.exp((DELTA-1)/width**2)
    kernel=.99*kernel/kernel[0].sum()+.01/len(PHASE)
    # Exclude the current observation so its evidence is counted only once.
    state=np.ones_like(evidence)
    other=np.ones_like(evidence[...,0,:])
    for i in range(78):
        v=(state[...,i,:]*evidence[...,i,:])@kernel
        state[...,i+1,:]=v/v.mean(axis=-1,keepdims=True)
    for i in range(78,0,-1):
        v=(other*evidence[...,i,:])@kernel
        other=v/v.mean(axis=-1,keepdims=True)
        state[...,i-1,:]*=other
    prob=(likelihood*state[...,None,:]).sum(axis=-1)
    scores=np.log(prob[...,deep.DATA,:])
    scores-=scores.mean(axis=-1,keepdims=True)
    if cq:
        scores[...,:10,:]=-3
        scores[...,np.arange(9),[0]*8+[1]]=12
        scores[...,9,:2]=8
    return scores


def turbo(z,width=.34,strength=3.9):
    import ctypes as ct
    if z.shape!=(79,8) or not np.isfinite(z).all():
        raise ValueError('Expected 79 x 8 complex observations')
    scale=np.sqrt(np.mean(abs(z)**2,axis=1,keepdims=True))
    normalized=z/np.maximum(.45*scale+.55*np.median(scale),1e-12)
    density=np.exp(np.clip(strength*(normalized[...,None]*PHASE).real,-14,14))
    density=np.ascontiguousarray(density,dtype=np.float32)
    kernel=np.exp((DELTA-1)/width**2)
    kernel=np.ascontiguousarray(.99*kernel/kernel[0].sum()+.01/len(PHASE),dtype=np.float32)
    text=ct.create_string_buffer(128)
    if deep.CODEC.turbo(ct.c_void_p(density.ctypes.data),ct.c_void_p(kernel.ctypes.data),text):
        return text.value.decode('ascii',errors='replace')
    return None


def osd(llr):
    import ctypes as ct
    values=np.ascontiguousarray(llr,dtype=np.float32)
    if values.shape!=(174,):
        raise ValueError('Expected exactly 174 bit log-likelihoods')
    text=ct.create_string_buffer(128)
    if deep.CODEC.osd(ct.c_void_p(values.ctypes.data),text):
        return text.value.decode('ascii',errors='replace')
    return None
