"""Read-only sender search across archived FT8 slots."""
import asyncio
from contextlib import closing
import json
import re
import sqlite3

from aiohttp import web

from . import monitor_archive

PAGE = 50


def sender(text):
    words = text.upper().split()
    if len(words) < 2:
        return ''
    # DXpedition compound messages: CALL RR73; CALL <FOX> REPORT
    if 'RR73;' in words:
        words = words[words.index('RR73;') + 1:]
        if len(words) < 2:
            return ''
    index = 1
    if words[0] == 'CQ' and re.fullmatch(r'[A-Z]{1,4}|[0-9]{3}', words[1]):
        index = 2
    return words[index].strip('<>') if len(words) > index else ''


def search(call, offset, until):
    path = monitor_archive.ROOT / 'results.sqlite3'
    rows = []
    total = 0
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=2)) as db:
        if until is None:
            until = db.execute('SELECT coalesce(max(rowid),0) FROM slots').fetchone()[0]
        # Materialize only matching slots before parsing so the logger isn't held
        # behind a read transaction while Python inspects the individual hits.
        slots = db.execute('''SELECT s.epoch,s.dial,coalesce(o.matrix,s.hits),e.details FROM slots s
                              LEFT JOIN onboard o USING(started,epoch)
                              LEFT JOIN experiments e USING(started,epoch)
                              WHERE s.rowid <= ? AND instr(coalesce(e.details,o.matrix,s.hits), ?) > 0
                              ORDER BY s.epoch DESC, s.rowid DESC''', (until, call)).fetchall()
    for epoch, dial, hits, details in slots:
        for hit in (json.loads(details)['matrix'] if details else json.loads(hits)):
            if sender(hit['text']) != call:
                continue
            if offset <= total < offset + PAGE:
                rows.append(dict(hit, epoch=epoch, dial=dial))
            total += 1
    return dict(call=call, total=total, rows=rows, offset=offset, until=until)


def handler():
    lock = asyncio.Lock()

    async def traffic(request):
        query = request.query
        call = query.get('call', '').strip().upper()
        if not (re.fullmatch(r'[A-Z0-9]+(?:/[A-Z0-9]+)*', call) and 3 <= len(call) <= 16
                and re.search('[A-Z]', call) and re.search('[0-9]', call)):
            raise web.HTTPBadRequest(text='Enter a callsign with letters and digits.')
        try:
            offset = int(query.get('offset', '0'))
            until = int(query['until']) if 'until' in query else None
            if not 0 <= offset < 2**63 or (until is not None and not 0 <= until < 2**63):
                raise ValueError
        except ValueError:
            raise web.HTTPBadRequest(text='Invalid page.') from None
        if lock.locked():
            raise web.HTTPTooManyRequests(text='Search busy. Try again.')
        async with lock:
            try:
                page = await asyncio.to_thread(search, call, offset, until)
            except (sqlite3.Error, ValueError, KeyError, TypeError):
                raise web.HTTPServiceUnavailable(text='Archive unavailable.') from None
        return web.json_response(page, headers={'Cache-Control': 'no-store'})

    return traffic
