"""The bot fleet: reads the server's ping, flies every bot in one asyncio loop and checks the run's health."""

import asyncio
import importlib
import json
import statistics
import time
import urllib.request
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TextIO

from autobench.bot.client import Bot, Emit, Setup, every
from autobench.bot.flight import Flight
from autobench.model import FlightPath, Limits, Phase
from autobench.servers import poll

PING_TIMEOUT = 30
STATS_SECONDS = 5
LAG_PERCENTILE = 99


def emitter(out: TextIO) -> Emit:
    """Write each event to `out` as one JSON line, stamped with the wall clock."""

    def emit(event: str, **fields: Any) -> None:
        out.write(json.dumps({"event": event, "t": time.time(), **fields}) + "\n")

    return emit


def ping(target: str) -> dict[str, Any]:
    """The server's `GET /v1/join` answer, empty until it publishes its status."""
    url = f"http://{target}/v1/join"
    return json.loads(poll(f"status from {target}", lambda: urllib.request.urlopen(url).read(), PING_TIMEOUT))


class Health:
    """The bot process's share of a core and its event-loop lag per interval."""

    def __init__(self, lags: list[float]) -> None:
        self.since = time.time()
        self.cpu = time.process_time()
        self.lags = lags

    def take(self) -> dict[str, float]:
        since, self.since = self.since, time.time()
        cpu, self.cpu = self.cpu, time.process_time()
        lags = self.lags.copy()
        self.lags.clear()
        p99 = statistics.quantiles(lags, n=100, method="inclusive")[LAG_PERCENTILE - 1] if len(lags) > 1 else 0.0
        return {
            "since": since,
            "share": (self.cpu - cpu) / (self.since - since),
            "lag_p99_ms": p99 * 1000,
            "lag_max_ms": max(lags, default=0.0) * 1000,
        }


async def report(emit: Emit, bots: list[Bot], health: Health) -> None:
    live = [bot for bot in bots if bot.live]
    for bot in live:
        if bot.view is not None:
            emit("stats", **bot.stats())
    emit("health", bots=len(live), **health.take())


async def fly_all(setup: Setup, players: int, path: FlightPath, seconds: float, join_rate: float | None) -> None:
    """Start a bot every 1/`join_rate` seconds, or all at once; once each flies or is lost, fly them `seconds` more."""
    bots = [Bot(i, setup, Flight.seeded(path, setup.seed ^ i)) for i in range(players)]
    health = Health(setup.lags)
    async with asyncio.TaskGroup() as tasks:
        stats = tasks.create_task(every(STATS_SECONDS, lambda: report(setup.emit, bots, health), setup.lags))
        async with asyncio.TaskGroup() as flights:
            for bot in bots:
                flights.create_task(bot.run())
                if join_rate:
                    await asyncio.sleep(1 / join_rate)
            for bot in bots:
                await bot.settled.wait()
            setup.emit("hold", seconds=seconds)
            end = asyncio.get_running_loop().time() + seconds
            for bot in bots:
                if bot.live:
                    bot.deadline.reschedule(end)
        stats.cancel()
    await report(setup.emit, bots, health)


def fly(target: str, parameters: Mapping[str, Any], path: FlightPath, join: Phase, events: Path) -> None:
    """Fly the parameters' players against `target` as `join` says, for their duration; events to `events`."""
    answer = ping(target)
    codec = importlib.import_module(f"bedrock_protocol.v{answer['protocol']}")
    with events.open("w", encoding="utf-8", buffering=1) as out:
        setup = Setup(
            target,
            codec,
            answer["version"],
            parameters["seed"],
            parameters["view_distance"],
            join.timeout,
            emitter(out),
            [],
        )
        asyncio.run(fly_all(setup, parameters["players"], path, parameters["duration"], join.rate))


def summary(events: Path, players: int, limits: Limits) -> tuple[dict[str, Any], list[str]]:
    """Flying bots, losses, ready views, corrections and bot health over a run; and what breaks the run."""
    lines = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    health = [line for line in lines if line["event"] == "health" and line["bots"]]
    corrections = Counter(line["kind"] for line in lines if line["event"] == "correction")
    result = {
        "flying": sum(line["event"] == "flight" for line in lines),
        "lost": Counter(f"{line['cause']}@{line['stage']}" for line in lines if line["event"] == "lost"),
        "ready": len({line["bot"] for line in lines if line["event"] == "view"}),
        "corrections_per_bot": corrections["prediction"] / players,
        "resets": corrections["reset"],
        "share_max": max((line["share"] for line in health), default=0.0),
        "lag_p99_ms_max": max((line["lag_p99_ms"] for line in health), default=0.0),
    }
    broken = []
    if result["flying"] < players:
        broken.append(f"{players - result['flying']} of {players} bots never flew")
    if result["lost"]:
        broken.append(f"bots lost: {dict(result['lost'])}")
    if result["ready"] < players:
        broken.append(f"{players - result['ready']} of {players} views never ready")
    if result["resets"]:
        broken.append(f"{result['resets']} resets: the server moved bots off their paths")
    if result["share_max"] > limits.bot_cpu_share:
        broken.append(f"bot cpu share {result['share_max']:.2f} over {limits.bot_cpu_share}")
    if result["lag_p99_ms_max"] > limits.loop_lag_p99_ms:
        broken.append(f"loop lag p99 {result['lag_p99_ms_max']:.0f} ms over {limits.loop_lag_p99_ms}")
    return result, broken
