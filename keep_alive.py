"""Keep the free Render instance awake.

Render's free plan puts a web service to sleep after 15 minutes without
inbound traffic, and the next visitor then waits about a minute for it to
wake up. While the app runs, this pings its own public /health address every
10 minutes, so the service always has recent traffic and never goes to sleep.

Off Render (no RENDER_EXTERNAL_URL) it does nothing, unless KEEP_ALIVE_URL is set.
"""

import asyncio
import logging
import os
import urllib.request
from contextlib import asynccontextmanager

log = logging.getLogger("chatbot.keep_alive")


def ping_url(env=os.environ):
    """KEEP_ALIVE_URL if set, else this service's own Render URL + /health, else None."""
    if env.get("KEEP_ALIVE_URL"):
        return env["KEEP_ALIVE_URL"]
    base = env.get("RENDER_EXTERNAL_URL")
    return base.rstrip("/") + "/health" if base else None


def interval_seconds(env=os.environ):
    return int(env.get("KEEP_ALIVE_SECONDS", "600"))  # 10 minutes, under Render's 15


def _get(url):
    with urllib.request.urlopen(url, timeout=30) as resp:
        return resp.status


async def run(url, every):
    while True:
        await asyncio.sleep(every)
        try:
            status = await asyncio.to_thread(_get, url)
            log.info("keep-alive ping %s -> %s", url, status)
        except Exception as exc:  # a failed ping must never stop the app or the loop
            log.warning("keep-alive ping %s failed: %s", url, exc)


@asynccontextmanager
async def lifespan(app):
    url, every = ping_url(), interval_seconds()
    task = None
    if url:
        log.info("keep-alive: pinging %s every %s s", url, every)
        task = asyncio.create_task(run(url, every))
    yield
    if task:
        task.cancel()
