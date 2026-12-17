"""A bot worker process: one asyncio loop flying a share of the fleet, events as JSON lines on stdout."""

import asyncio
import contextlib
import importlib
import json
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Self

from autobench.bot.client import TICK_SECONDS, Bot, emit
from autobench.bot.flight import Flight
from autobench.model import FlightPath, PathKind

STATS_SECONDS = 5
LAG_PERCENTILE = 99


@dataclass(frozen=True)
class Share:
    """What one worker flies: bots `first` to `first + count - 1` against `target`."""

    worker: int
    target: str
    protocol: int
    version: str
    seed: int
    first: int
    count: int
    view_distance: int
    path: FlightPath
    seconds: float
    join_concurrency: int | None

    @classmethod
    def parse(cls, text: str) -> Self:
        fields = json.loads(text)
        return cls(**fields | {"path": FlightPath(**fields["path"] | {"kind": PathKind(fields["path"]["kind"])})})


class Health:
    """The worker's CPU time and event-loop lag per interval."""

    def __init__(self) -> None:
        self.since = time.monotonic()
        self.cpu = time.process_time()
        self.lags: list[float] = []

    async def watch(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            due = loop.time() + TICK_SECONDS
            await asyncio.sleep(TICK_SECONDS)
            self.lags.append(loop.time() - due)

    def take(self) -> dict[str, float]:
        since, self.since = self.since, time.monotonic()
        cpu, self.cpu = self.cpu, time.process_time()
        lags, self.lags = self.lags, []
        p99 = statistics.quantiles(lags, n=100, method="inclusive")[LAG_PERCENTILE - 1] if len(lags) > 1 else 0.0
        return {
            "seconds": self.since - since,
            "cpu_s": self.cpu - cpu,
            "lag_p99_ms": p99 * 1000,
            "lag_max_ms": max(lags, default=0.0) * 1000,
        }


def report(worker: int, bots: list[Bot], health: Health) -> None:
    live = [bot for bot in bots if bot.live and bot.view is not None]
    for bot in live:
        emit("stats", **bot.stats())
    emit("worker", worker=worker, bots=len(live), **health.take())
    sys.stdout.flush()


async def fly(share: Share) -> None:
    codec = importlib.import_module(f"bedrock_protocol.v{share.protocol}")
    bots = [
        Bot(
            i,
            share.target,
            codec,
            share.version,
            share.seed,
            share.view_distance,
            Flight.seeded(share.path, share.seed ^ i),
        )
        for i in range(share.first, share.first + share.count)
    ]
    gate = asyncio.Semaphore(share.join_concurrency) if share.join_concurrency else contextlib.nullcontext()
    health = Health()
    loop = asyncio.get_running_loop()
    end = loop.time() + share.seconds
    async with asyncio.TaskGroup() as tasks:
        watch = tasks.create_task(health.watch())
        stats = tasks.create_task(every(STATS_SECONDS, report, share.worker, bots, health))
        await asyncio.gather(*(bot.run(end, gate) for bot in bots))
        watch.cancel()
        stats.cancel()
    report(share.worker, bots, health)


async def every(seconds: float, action: Callable[..., None], *args: Any) -> None:
    loop = asyncio.get_running_loop()
    due = loop.time()
    while True:
        due += seconds
        await asyncio.sleep(due - loop.time())
        action(*args)


def main() -> None:
    asyncio.run(fly(Share.parse(sys.argv[1])))


if __name__ == "__main__":
    main()
