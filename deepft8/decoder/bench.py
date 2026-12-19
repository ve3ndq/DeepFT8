"""Compare on identical PCM with no cross-slot state or supplied callsigns."""
import argparse, json, os, subprocess, tempfile, time
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy import ndimage
from deepft8.decoder import deep

REF = Path(__file__).resolve().parents[2]/'vendor/ref/usr'


def payload(text):
    # jt9 prints a low-confidence annotation outside the message field.
    return text.strip().removesuffix('  ?').rstrip()


def rows(output, *, snr=None):
    result=[]
    for line in output.splitlines():
        if ' ~ ' not in line:
            continue
        head,text=line.split(' ~ ',1)
        _,level,dt,hz=head.split()
        message=payload(text[:38])
        result.append((int(hz),float(dt)+.5,message))
        if snr is not None and 100 <= int(hz) <= 3000:
            snr.setdefault(message,int(level))
    return result


def match(hit, known):
    f,t,m=hit
    return any(payload(m)==payload(msg) and abs(f-hz)<3 and abs(t-dt)<.4 for hz,dt,msg in known)


def trial(db,seed):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=180000)
    truth=[]
    for k in range(24):
        f=300+110*k+rng.uniform(-15,15)
        start=rng.integers(3000,13000)
        call=lambda: rng.choice(list('KWN'))+str(rng.integers(10))+''.join(rng.choice(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'),3))
        text=f'{call()} {call()} -{rng.integers(1,25):02d}'
        tones=np.repeat(deep.encode(text).astype(float),1920)
        # Gaussian BT=2 shaping via a finite kernel; random initial phase.
        from scipy.signal import fftconvolve
        kernel=np.exp(-(np.arange(-800,801)*10.672892/1920)**2)
        freq=fftconvolve(np.pad(tones,800,mode='edge'),kernel/kernel.sum(),mode='valid')
        phase=np.cumsum((f+6.25*freq)*(2*np.pi/12000))+rng.uniform(0,2*np.pi)
        x[start:start+len(phase)] += np.sqrt(2*2500/6000*10**(db/10))*np.cos(phase)
        truth.append((f,start/12000,text))
    return x,truth


def reference(x):
    with tempfile.TemporaryDirectory() as tmp:
        wavfile.write(tmp+'/261216_180000.wav',12000,x)
        env=dict(os.environ,LD_LIBRARY_PATH=str(REF/'lib/x86_64-linux-gnu'),OMP_NUM_THREADS='1')
        result=subprocess.run([REF/'bin/jt9','-8','-w','0','-d','3','261216_180000.wav'],
                              cwd=tmp,env=env,text=True,capture_output=True,check=True,timeout=45)
        if '<DecodeFinished>' not in result.stdout:
            raise RuntimeError(result.stderr)
        return rows(result.stdout)


def noisier(x,ratio,seed):
    audio=x.astype(float)
    noise=np.random.default_rng(seed).normal(size=x.shape)
    mixed=audio+noise*ratio*np.sqrt(np.mean(audio**2))
    return np.rint(mixed*(30000/max(1,np.max(abs(mixed))))).astype(np.int16)


def prepare(path):
    data=subprocess.check_output(['ffmpeg','-loglevel','error','-i',str(path),'-ar','12000',
                                  '-ac','1','-f','s16le','-'])
    if len(data)!=360000:
        raise ValueError(path)
    return np.frombuffer(data,'<i2')


def controls(n, simulator,seed=3301):
    if not simulator:
        rng=np.random.default_rng(seed)
        for _ in range(n):
            yield np.rint(rng.normal(size=180000)*4200).astype(np.int16), []
        return
    with tempfile.TemporaryDirectory() as tmp:
        env=dict(os.environ,LD_LIBRARY_PATH=str(REF/'lib/x86_64-linux-gnu'))
        text='K1ABC W9XYZ EN37'
        subprocess.run([REF/'bin/ft8sim',text,'1247.34','0.17','0','0',str(n),'-22'],
                       cwd=tmp,env=env,check=True,capture_output=True,timeout=30)
        files=sorted(Path(tmp).glob('*.wav'))
        if len(files)!=n:
            raise RuntimeError('Incomplete simulator output')
        for path in files:
            rate,x=wavfile.read(path)
            if rate!=12000 or x.shape!=(180000,) or x.dtype!=np.int16:
                raise ValueError(path)
            yield x,[(1247.34,.67,text)]


def compare(item,x,truth,limit,seed):
    t=time.perf_counter()
    base=reference(x)
    mid=time.perf_counter()
    extra=deep.search(x,limit)
    end=time.perf_counter()
    return dict(item=item,seed=seed,truth=truth,base=base,deep=extra,base_s=mid-t,deep_s=end-mid)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('files',nargs='*')
    cli.add_argument('--snr',type=int,nargs='+')
    cli.add_argument('--seed',type=int,default=17)
    cli.add_argument('--limit',type=int,default=80)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--null',type=int,default=0)
    cli.add_argument('--independent',type=int,default=0)
    cli.add_argument('--noise-rms',type=float,default=0)
    args=cli.parse_args()
    with args.out.open('x') as out:
        for mode,n in [('null',args.null),('ft8sim',args.independent)]:
            if not n:
                continue
            for i,(x,truth) in enumerate(controls(n,mode=='ft8sim',args.seed)):
                d=compare(mode,x,truth,args.limit,args.seed)
                print(json.dumps(dict(d,index=i)),file=out,flush=True)
        for i,item in enumerate(args.files+(args.snr or [])):
            if isinstance(item,int):
                x,truth=trial(item,args.seed)
                x=np.rint(x*4200).astype(np.int16)
            else:
                x,truth=prepare(item),[]
                if args.noise_rms:
                    x=noisier(x,args.noise_rms,args.seed+i)
            d=compare(item,x,truth,args.limit,args.seed)
            print(json.dumps(d),file=out,flush=True)
            print(item,len(d['base']),len(d['deep']),flush=True)
