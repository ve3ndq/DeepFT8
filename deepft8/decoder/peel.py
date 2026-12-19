"""Reconstruct decoded transmissions in narrow complex subbands and subtract."""
import numpy as np
from scipy import fft, ndimage
from deepft8.decoder import deep
from deepft8.decoder import bench
import time

FS = 400
SPS = 64
N = 79*SPS
BINS = np.fft.fftfreq(15*FS,1/(15*FS)).round().astype(int)


def template(msg):
    raw=msg.tones if hasattr(msg,'tones') else deep.encode(msg)
    tones=np.repeat(raw.astype(float),SPS)
    smooth=ndimage.gaussian_filter1d(tones,SPS/(2**.5*10.672892),mode='nearest')
    phase=(np.cumsum(smooth)-smooth*.5)*(2*np.pi/SPS)
    return np.exp(1j*phase)


def fit(y,ref,t):
    starts=np.arange(round(t*FS)-45,round(t*FS)+46)
    pad=FS*3
    windows=np.lib.stride_tricks.sliding_window_view(np.pad(y,pad),N)[starts+pad]
    # At the correct delay the waveform collapses to a narrow fading carrier.
    mixed=windows*ref.conj()
    spectrum=abs(fft.fft(mixed.reshape(len(starts),-1,16).mean(axis=2)))**2
    power=ndimage.uniform_filter1d(spectrum,9,axis=1,mode='wrap')
    offsets=np.arange(-22,23)
    score=power[:,offsets].max(axis=1)
    i=score.argmax()
    if score[i]<2.5*np.median(score) or not score[i]>0:
        return None
    v=mixed[i]
    phase=2*np.pi*offsets[spectrum[i,offsets].argmax()]/N
    osc=np.exp(1j*phase*np.arange(N))
    gain=ndimage.gaussian_filter1d(v*osc.conj(),.085*FS,mode='nearest')
    return starts[i],ref*osc*gain


def subtract(x,hits):
    spec=fft.fft(x.astype(float))
    accepted=[]
    for hz,t,text in hits:
        if not (100<=hz<=3500 and -2<t<4) or ('<' in text and not hasattr(text,'tones')):
            continue
        try:
            ref=template(text)
        except ValueError:
            continue
        idx=(round(hz*15)+BINS)%len(spec)
        band=spec[idx].copy()
        band[(BINS < -30*15)|(BINS > 75*15)]=0
        fitted=fit(fft.ifft(band),ref,t)
        if fitted is None:
            continue
        start,model=fitted
        sub=np.zeros(len(idx),complex)
        left=max(0,start)
        right=min(len(idx),start+N)
        sub[left:right]=model[left-start:right-start]
        delta=fft.fft(sub)
        delta[(BINS < -30*15)|(BINS > 75*15)]=0
        spec[idx]-=delta
        spec[-idx]-=delta.conj()
        accepted.append(text)
    return fft.ifft(spec).real,accepted


def combine(*groups):
    out=[]
    for group in groups:
        for h in group:
            if not bench.match(h,out):
                out.append(h)
    return out


def increment(base,coherent,second):
    # Count text once per slot, even if a receiver image appears elsewhere.
    # Avoid credit for searching below jt9's default lower band edge.
    seen={bench.payload(h[2]) for h in base}
    added=[]
    for h in combine(coherent,second):
        text=bench.payload(h[2])
        if 200<=h[0]<=3000 and text not in seen:
            seen.add(text)
            added.append(h)
    return added


def hybrid(x):
    start=time.perf_counter()
    base=bench.reference(x)
    middle=time.perf_counter()
    coherent=deep.search(x,80)
    residual,accepted=subtract(x,base)
    clean=np.rint(residual).clip(-32768,32767).astype(np.int16)
    second=bench.reference(clean) if accepted else []
    added=increment(base,coherent,second)
    return dict(base=base,deep=coherent,second=second,removed=len(accepted),
                added=added,base_s=middle-start,total_s=time.perf_counter()-start)


if __name__=='__main__':
    import argparse, json
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('files',nargs='*')
    cli.add_argument('--live',action='store_true')
    cli.add_argument('--out',required=True)
    args=cli.parse_args()
    if args.live==bool(args.files):
        cli.error('Supply WAV files or --live')
    with open(args.out,'x') as out:
        if args.live:
            import asyncio
            from deepft8.x6200 import rx
            args.files=[str(asyncio.run(rx.capture()))]
        for path in args.files:
            result=hybrid(bench.prepare(path))
            print(json.dumps(dict(item=path,**result)),file=out,flush=True)
            print(path,len(result['base']),result['added'],round(result['total_s'],2),flush=True)
