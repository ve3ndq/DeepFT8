"""Bounded receive-only TCI capture with simultaneous offline slot decoding."""
import argparse
import asyncio
import hashlib
import json
import time
import wave
import aiohttp
from deepft8.decoder import bench
from deepft8.research import quick
from deepft8.decoder import refine
from deepft8.x6200 import rx
from deepft8.decoder import tracking


class Framer:
    def __init__(self,first):
        self.skip=rx.align(first)*2
        self.epoch=round(first+self.skip/(2*rx.RATE))
        self.buf=bytearray()

    def feed(self,pcm):
        if len(pcm)!=1024:
            raise ValueError('Expected 512 mono int16 samples')
        n=min(len(pcm),self.skip)
        self.skip-=n
        self.buf.extend(pcm[n:])
        size=30*rx.RATE
        if len(self.buf)<size:
            return []
        frame=(self.epoch,bytes(self.buf[:size]))
        del self.buf[:size]
        self.epoch+=15
        return [frame]


def archive(root,epoch,audio):
    if len(audio)!=30*rx.RATE:
        raise ValueError('Incomplete slot')
    root.mkdir(parents=True,exist_ok=True)
    path=root/f'{epoch}.wav'
    with path.open('xb') as f, wave.open(f,'wb') as wav:
        wav.setparams((1,2,rx.RATE,0,'NONE',''))
        wav.writeframes(audio)
    return path


def guard(text):
    if 'trx:0,true' in ''.join(text.lower().split()):
        raise RuntimeError('Radio transmitting; capture cancelled')


async def receive(count,queue):
    stream=None
    async with asyncio.timeout(15*count+30),aiohttp.ClientSession() as client:
        async with client.ws_connect(rx.URL,ssl=rx.fingerprint()) as ws:
            await ws.send_str(rx.START)
            async for msg in ws:
                if msg.type==aiohttp.WSMsgType.TEXT:
                    guard(msg.data)
                    continue
                if msg.type!=aiohttp.WSMsgType.BINARY:
                    raise RuntimeError('TCI stream error')
                if stream is None:
                    stream=Framer(time.time()-512/rx.RATE)
                for epoch,audio in stream.feed(rx.pcm(msg.data)):
                    received=time.time()
                    lag=received-epoch-15
                    if abs(lag)>1.0:
                        raise RuntimeError(f'TCI sample clock differs by {lag:.2f} s')
                    path=archive(rx.ROOT/'data'/'continuous',epoch,audio)
                    queue.put_nowait((epoch,path,received))
                    count-=1
                    if count==0:
                        return
    raise RuntimeError('TCI disconnected')


def process(epoch,path,received,mode):
    x=bench.prepare(path)
    start=time.perf_counter()
    rounds=(refine.decode if mode=='full' else quick.decode)(x)
    seconds=time.perf_counter()-start
    return dict(epoch=epoch,path=str(path.relative_to(rx.ROOT)),sha256=hashlib.sha256(x).hexdigest(),
                mode=mode,d3=rounds,d3_s=seconds,arrival_lag=received-epoch-15,
                after_slot=time.time()-epoch-15,count=len(tracking.texts(sum(rounds,[]))))


async def main(count,mode,out):
    queue=asyncio.Queue(maxsize=2)
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(receive(count,queue))
        for _ in range(count):
            item=await queue.get()
            row=await asyncio.to_thread(process,*item,mode)
            print(json.dumps(row),file=out,flush=True)
            print(row['path'],row['count'],round(row['after_slot'],3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--slots',type=int,choices=range(1,61),default=1,metavar='1..60')
    p.add_argument('--mode',choices=('full','quick'),default='full')
    p.add_argument('--out',required=True)
    args=p.parse_args()
    with open(args.out,'x') as out:
        asyncio.run(main(args.slots,args.mode,out))
