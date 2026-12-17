"""The bot fleet: reads the server's ping, flies every bot in one asyncio loop and checks the run's health."""

import asyncio
import importlib
import json
import math
import statistics
import time
import urllib.request
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from autobench.bot.client import TICK_SECONDS, Bot, Events, Setup
from autobench.bot.flight import Flight
from autobench.model import FlightPath, Limits

PING_TIMEOUT = 30
PING_POLL_SECONDS = 1
STATS_SECONDS = 5
LAG_PERCENTILE = 99


def ping(target: str) -> dict[str, Any]:
    """The server's `GET /v1/join` answer, empty until it publishes its status."""
    deadline = time.monotonic() + PING_TIMEOUT
    while not (body := urllib.request.urlopen(f"http://{target}/v1/join").read()):
        if time.monotonic() > deadline:
            raise TimeoutError(f"{target} published no status in {PING_TIMEOUT} s")
        time.sleep(PING_POLL_SECONDS)
    return json.loads(body)


class Health:
    """The bot process's share of a core and its event-loop lag per interval."""

    def __init__(self) -> None:
        self.since = time.time()
        self.cpu = time.process_time()
        self.lags: list[float] = []

    async def watch(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            due = loop.time() + TICK_SECONDS
            await asyncio.sleep(TICK_SECONDS)
            self.lags.append(loop.time() - due)

    def take(self) -> dict[str, float]:
        since, self.since = self.since, time.time()
        cpu, self.cpu = self.cpu, time.process_time()
        lags, self.lags = self.lags, []
        p99 = statistics.quantiles(lags, n=100, method="inclusive")[LAG_PERCENTILE - 1] if len(lags) > 1 else 0.0
        return {
            "since": since,
            "share": (self.cpu - cpu) / (self.since - since),
            "lag_p99_ms": p99 * 1000,
            "lag_max_ms": max(lags, default=0.0) * 1000,
        }


def report(emit: Events, bots: list[Bot], health: Health) -> None:
    live = [bot for bot in bots if bot.live and bot.view is not None]
    for bot in live:
        emit("stats", **bot.stats())
    emit("health", bots=sum(bot.placed_tick is not None for bot in live), **health.take())


async def every(seconds: float, action: Callable[..., None], *args: Any) -> None:
    loop = asyncio.get_running_loop()
    due = loop.time()
    while True:
        due += seconds
        await asyncio.sleep(due - loop.time())
        action(*args)


async def fly_all(setup: Setup, players: int, path: FlightPath, seconds: float) -> None:
    bots = [Bot(i, setup, Flight.seeded(path, setup.seed ^ i)) for i in range(players)]
    health = Health()
    end = asyncio.get_running_loop().time() + seconds
    async with asyncio.TaskGroup() as tasks:
        watch = tasks.create_task(health.watch())
        stats = tasks.create_task(every(STATS_SECONDS, report, setup.emit, bots, health))
        async with asyncio.TaskGroup() as flights:
            for bot in bots:
                flights.create_task(bot.run(end))
        watch.cancel()
        stats.cancel()
    report(setup.emit, bots, health)


def fly(
    target: str,
    players: int,
    seed: int,
    view_distance: int,
    path: FlightPath,
    seconds: float,
    join_timeout: float,
    events: Path,
    spawned: Callable[[int], None],
) -> None:
    """Fly `players` bots against `target` for `seconds`, calling `spawned` per bot; events go to `events`."""
    answer = ping(target)
    codec = importlib.import_module(f"bedrock_protocol.v{answer['protocol']}")
    with events.open("w", encoding="utf-8", buffering=1) as out:
        setup = Setup(target, codec, answer["version"], seed, view_distance, join_timeout, Events(out), spawned)
        asyncio.run(fly_all(setup, players, path, seconds))


def summary(events: Path, players: int, limits: Limits) -> tuple[dict[str, Any], list[str]]:
    """Placements, losses, ready views, corrections and bot health over a run; and what breaks the run.

    Bot health is judged once every bot's view has been ready: joins and first view loads saturate the process.
    """
    lines = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    first_ready: dict[int, float] = {}
    for line in lines:
        if line["event"] == "view":
            first_ready.setdefault(line["bot"], line["t"])
    loaded = max(first_ready.values(), default=math.inf)
    health = [line for line in lines if line["event"] == "health" and line["bots"] and line["since"] >= loaded]
    stats = [line for line in lines if line["event"] == "stats"]
    result = {
        "placed": sum(line["event"] == "flight" for line in lines),
        "lost": Counter(f"{line['cause']}@{line['stage']}" for line in lines if line["event"] == "lost"),
        "ready": len({line["bot"] for line in lines if line["event"] == "view"}),
        "corrections": sum(line.get("corrections", 0) for line in stats),
        "resets": sum(line.get("resets", 0) for line in stats),
        "share_max": max((line["share"] for line in health), default=0.0),
        "lag_p99_ms_max": max((line["lag_p99_ms"] for line in health), default=0.0),
    }
    broken = []
    if result["placed"] < players:
        broken.append(f"{players - result['placed']} of {players} bots unplaced")
    if result["lost"]:
        broken.append(f"bots lost: {dict(result['lost'])}")
    if result["share_max"] > limits.bot_cpu_share:
        broken.append(f"bot cpu share {result['share_max']:.2f} over {limits.bot_cpu_share}")
    if result["lag_p99_ms_max"] > limits.loop_lag_p99_ms:
        broken.append(f"loop lag p99 {result['lag_p99_ms_max']:.0f} ms over {limits.loop_lag_p99_ms}")
    return result, broken
