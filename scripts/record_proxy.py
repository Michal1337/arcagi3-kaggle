"""Recording proxy for the vLLM OpenAI server: forwards every request unchanged and saves each
/v1/chat/completions body (+ the reply's usage and message) as one JSON file, to build replay
snapshots and the teacher-forced quality probe (scripts/kv_probe.py).
    python3.12 record_proxy.py --listen 18200 --target http://127.0.0.1:18123 --out runs/replay/requests
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import aiohttp
from aiohttp import web

HOP = {"host", "content-length", "transfer-encoding", "connection", "content-encoding"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--listen", type=int, default=18200)
    p.add_argument("--target", default="http://127.0.0.1:18123")
    p.add_argument("--out", type=Path, required=True)
    # (a full run is ~3,300 requests of 1-5 MB each)
    p.add_argument("--every", type=int, default=1, help="save only every N-th chat request")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    counter = itertools.count()

    async def forward(request: web.Request) -> web.Response:
        body = await request.read()
        t0 = time.time()
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
        session: aiohttp.ClientSession = request.app["session"]
        async with session.request(
            request.method, a.target + request.path_qs, data=body, headers=headers
        ) as r:
            data = await r.read()
            status, ctype = r.status, r.headers.get("Content-Type", "application/json")
        if request.path == "/v1/chat/completions" and request.method == "POST":
            n = next(counter)
            if n % a.every == 0:
                rec = {"t0": t0, "t1": time.time(), "status": status, "body": json.loads(body)}
                try:
                    reply = json.loads(data)
                    rec["usage"] = reply.get("usage")
                    rec["finish_reason"] = reply["choices"][0].get("finish_reason")
                    rec["message"] = reply["choices"][0].get("message")  # (kv_probe.py's teacher text)
                except (ValueError, KeyError, IndexError):
                    pass
                (a.out / f"{n:06d}.json").write_text(json.dumps(rec))
        return web.Response(body=data, status=status, content_type=ctype.split(";")[0])

    async def on_startup(app: web.Application) -> None:
        app["session"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None))

    async def on_cleanup(app: web.Application) -> None:
        await app["session"].close()

    app = web.Application(client_max_size=1 << 30)
    app.router.add_route("*", "/{tail:.*}", forward)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    web.run_app(app, host="127.0.0.1", port=a.listen, print=None)


if __name__ == "__main__":
    main()
