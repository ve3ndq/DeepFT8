"""Frozen D5 benchmark. Only live mode connects to the receiver; never saves audio."""
import asyncio
import hashlib
import json
from pathlib import Path
import sys
import time

from . import d5_interference as d


def eligible(epoch, now, stop):
    return epoch + 15 <= stop and now + 15 < stop


def counts(row):
    base, limited, plain = ({h[2] for h in row[k]} for k in ('base', 'limited', 'plain'))
    return len(base), len(base | limited), len(base | plain), len(base | limited | plain)


def decode(x, both=False):
    start = time.monotonic()
    x.flags.writeable = False
    primary, extra = d.integrity.decode(x)
    base = primary + extra
    known = d.tracking.texts(base)
    baseline = time.monotonic() - start
    residual, _ = d.peel.subtract(x, d.residual_pass.templates(base))
    limited = d.retry(d.suppress(residual), known, 32)
    elapsed = time.monotonic() - start
    plain = d.retry(residual, known, 32) if both else []
    return dict(base=base, limited=limited, plain=plain, baseline_seconds=baseline,
                seconds=elapsed, combined_seconds=time.monotonic()-start,
                sha256=hashlib.sha256(x).hexdigest())


def save(folder, key, row):
    path = folder / f'{key}.json'
    tmp = path.with_suffix('.partial')
    with tmp.open('x') as out:
        json.dump(row, out, allow_nan=False)
    path.hardlink_to(tmp)
    tmp.unlink()


async def live(folder, stop):
    from deepft8.dashboard import monitor
    if time.time() >= stop:
        raise ValueError('Expired live window')
    state = monitor.Monitor()
    receive = asyncio.create_task(state.receive())
    try:
        while time.time() < stop-15:
            if receive.done():
                await receive
                raise RuntimeError('Receiver stopped')
            try:
                epoch, audio, dial = await asyncio.wait_for(state.queue.get(), 3)
            except TimeoutError:
                continue
            state.queue.task_done()
            if not eligible(epoch, time.time(), stop):
                break
            x = await asyncio.to_thread(monitor.prepare, audio)
            row = await asyncio.to_thread(decode, x)
            row.update(epoch=epoch, dial=dial, lag=time.time()-epoch-15,
                       dropped=state.dropped, errors=state.errors)
            save(folder, epoch, row)
            print(epoch, counts(row)[:2], round(row['lag'], 3), state.errors, state.dropped, flush=True)
    finally:
        receive.cancel()
        await asyncio.gather(receive, return_exceptions=True)
        save(folder, 'stop', dict(at=time.time(), deadline=stop, errors=state.errors, dropped=state.dropped))


if __name__ == '__main__':
    root = Path(sys.argv[1])
    root.mkdir(mode=0o700, exist_ok=False)
    asyncio.run(live(root, int(sys.argv[2])))
