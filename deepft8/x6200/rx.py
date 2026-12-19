"""Receive or replay one FT8 slot."""
import argparse, asyncio, json, struct, subprocess, tempfile, time, wave
from pathlib import Path
import aiohttp
from deepft8.x6200.station import HOST, URL, PIN

ROOT = Path(__file__).resolve().parents[2]
RATE = 24000
START = 'audio_samplerate:24000;audio_stream_sample_type:int16;audio_stream_channels:1;audio_stream_samples:512;audio_start:0;'


def fingerprint():
    if not URL.startswith('wss://') or not isinstance(PIN, bytes) or len(PIN) != 32:
        raise ValueError('Set a secure TCI URL and SHA-256 certificate pin in station_local.py')
    return aiohttp.Fingerprint(PIN)


def pcm(packet):
    if len(packet)!=1088 or struct.unpack_from('<8I',packet)!=(0,RATE,0,0,0,512,1,1):
        raise ValueError('Unexpected TCI frame')
    return packet[64:]


def align(epoch):
    return round((-epoch % 15)*RATE)


def parse(line):
    _,score,offset,freq,marker,text = line.split(maxsplit=5)
    if marker!='~':
        raise ValueError(line)
    return dict(hz=int(freq),offset_s=float(offset),score=float(score),message=text)


def replay(path,offset):
    with tempfile.TemporaryDirectory() as tmp:
        slot = str(Path(tmp)/'slot.wav')
        subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-ss',str(offset),'-i',str(path),
                        '-t','15','-ar','12000','-ac','1','-bitexact',slot],check=True,timeout=10)
        with wave.open(slot) as wav:
            if wav.getnframes()!=180000:
                raise ValueError('Need a full slot')
        result = subprocess.run([ROOT/'vendor/ft8_lib/decode_ft8',slot],capture_output=True,
                                text=True,check=True,timeout=5)
        return [parse(line) for line in result.stdout.splitlines() if line.strip()]


async def capture():
    buf = bytearray()
    async with asyncio.timeout(38), aiohttp.ClientSession() as client:
        async with client.ws_connect(URL,ssl=fingerprint()) as ws:
            await ws.send_str(START)
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    if 'trx:0,true' in msg.data.lower():
                        raise RuntimeError('Radio transmitting; capture cancelled')
                    continue
                if msg.type != aiohttp.WSMsgType.BINARY:
                    raise RuntimeError('TCI error')
                if not buf:
                    first = time.time()-512/RATE
                    skip = align(first)
                buf.extend(pcm(msg.data))
                if len(buf)>=2*(skip+15*RATE):
                    epoch = round(first+skip/RATE)
                    path = ROOT/'data'/f'{epoch}.wav'
                    path.parent.mkdir(exist_ok=True)
                    with path.open('xb') as f, wave.open(f,'wb') as wav:
                        wav.setparams((1,2,RATE,0,'NONE',''))
                        wav.writeframes(buf[2*skip:2*(skip+15*RATE)])
                    return path
    raise RuntimeError('Stream ended early')


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument('--live',action='store_true')
    group.add_argument('--wav')
    cli.add_argument('--offset',type=float,default=0)
    args=cli.parse_args()
    if args.live and args.offset:
        cli.error('offset is replay only')
    path=asyncio.run(capture()) if args.live else Path(args.wav)
    rows=replay(path,args.offset)
    report=json.dumps(dict(file=path.name,offset=args.offset,decoder='ft8_lib',count=len(rows),messages=rows),indent=2)
    if args.live:
        path.with_suffix('.json').write_text(report)
    print(report)
