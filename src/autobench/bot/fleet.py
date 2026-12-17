"""The bot fleet: reads the server's ping, flies every bot in one asyncio loop and checks the run's health."""

import asyncio
import contextlib
import gzip
import importlib
import json
import statistics
import time
import urllib.request
from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, TextIO

from autobench.bot.client import TICK_SECONDS, Bot, Emit, Setup, Stage, every
from autobench.bot.flight import Flight
from autobench.bot.view import CHUNK_BLOCKS
from autobench.metrics import percentile
from autobench.model import FlightPath, Limits, Scenario, Until
from autobench.servers import poll
from autobench.status import Faults, Status

PING_TIMEOUT = 30
STATS_SECONDS = 5
LAG_PERCENTILE = 99
PATH_PERCENTILE = 99
# Further than a chunk off its path, the server streams a bot a different view than the path's.
PATH_BOUND_BLOCKS = CHUNK_BLOCKS
# The bot lost by sending a packet the server rejected.
BOT_FAULT = "violation"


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
    """The bot event loop's lag per interval."""

    def __init__(self, lags: list[float]) -> None:
        self.since = time.time()
        self.lags = lags

    def take(self) -> dict[str, float]:
        since, self.since = self.since, time.time()
        lags = self.lags.copy()
        self.lags.clear()
        p99 = percentile(lags, LAG_PERCENTILE) if len(lags) > 1 else 0.0
        return {
            "since": since,
            "lag_p99_ms": p99 * 1000,
            "lag_max_ms": max(lags, default=0.0) * 1000,
        }


async def report(emit: Emit, bots: list[Bot], health: Health) -> None:
    live = [bot for bot in bots if bot.live]
    for bot in live:
        if bot.view is not None:
            emit("stats", **bot.stats())
    emit("health", bots=len(live), **health.take())


async def land(setup: Setup, bots: list[Bot]) -> None:
    """Wait until the server reports every mob the settled bots placed on the ground, within the load timeout."""
    settled = time.time()
    expected = sum(bot.stage in (Stage.HOVER, Stage.FLY) for bot in bots) * setup.mobs if setup.scenario.mob else 0
    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(setup.scenario.loading.timeout):
            while len(setup.placed) < expected or setup.placed - setup.landed:
                await asyncio.sleep(TICK_SECONDS)
    landed = len(setup.placed & setup.landed)
    setup.emit("mobs", placed=len(setup.placed), landed=landed, strays=len(setup.strays), seconds=time.time() - settled)


async def fly_all(
    setup: Setup, players: int, path: FlightPath | None, seconds: float, mark: Callable[[], int]
) -> tuple[int, int]:
    """Start bots at the join rate; once each has a ready view or is lost, hold `seconds`; returns both ends' marks."""
    bots = [Bot(i, setup, Flight.seeded(path, setup.seed ^ i) if path else None) for i in range(players)]
    health = Health(setup.lags)
    async with asyncio.TaskGroup() as tasks:
        stats = tasks.create_task(every(STATS_SECONDS, lambda: report(setup.emit, bots, health), setup.lags))
        async with asyncio.TaskGroup() as flights:
            for bot in bots:
                flights.create_task(bot.run())
                if setup.scenario.join.rate:
                    await asyncio.sleep(1 / setup.scenario.join.rate)
            for bot in bots:
                await bot.settled.wait()
            await land(setup, bots)
            hold = mark()
            setup.emit("hold", seconds=seconds)
            end = asyncio.get_running_loop().time() + seconds
            for bot in bots:
                if bot.live:
                    bot.deadline.reschedule(end)
        await asyncio.sleep(max(0.0, end - asyncio.get_running_loop().time()))
        held = mark()
        stats.cancel()
    await report(setup.emit, bots, health)
    return hold, held


def fly(
    target: str,
    parameters: Mapping[str, Any],
    scenario: Scenario,
    seconds: float,
    events: Path,
    mark: Callable[[], int],
) -> tuple[int, int]:
    """Join the parameters' players to `target` as `scenario` says, then hold; returns the `mark`s of both ends."""
    answer = ping(target)
    codec = importlib.import_module(f"bedrock_protocol.v{answer['protocol']}")
    with gzip.open(events, "wt", encoding="utf-8") as out:
        setup = Setup(
            target,
            codec,
            answer["version"],
            parameters["seed"],
            parameters["view_distance"],
            scenario,
            parameters["mobs_per_player"],
            emitter(out),
            [],
            set(),
            set(),
            set(),
        )
        return asyncio.run(fly_all(setup, parameters["players"], scenario.path, seconds, mark))


def view_ready(events: Path, begin: float) -> dict[str, float]:
    """Seconds from `begin` to each bot's first ready view: the median and the slowest, if any view was ready."""
    with gzip.open(events, "rt", encoding="utf-8") as f:
        first: dict[int, float] = {}
        for line in map(json.loads, f):
            if line["event"] == "view":
                first.setdefault(line["bot"], line["t"] - begin)
    seconds = list(first.values())
    return {"p50": statistics.median(seconds), "max": max(seconds)} if seconds else {}


def summary(
    events: Path,
    players: int,
    flies: bool,
    mobs: int,
    limits: Limits,
    window: tuple[float, float],
    until: Until,
    share: float,
) -> tuple[dict[str, Any], Faults]:
    """Flying bots, losses, ready views, placed mobs, path tracking, corrections, the bots' `share` of a core and
    their loop lag in the measured `window`; and the faults, with the share judged only in a duration window."""
    with gzip.open(events, "rt", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f]
    begin, end = window
    health = [line for line in lines if line["event"] == "health" and line["since"] < end and line["t"] > begin]
    stats = [line for line in lines if line["event"] == "stats"]
    losses = [line for line in lines if line["event"] == "lost"]
    path = [distance for line in stats for distance in line["path"]]
    corrections = Counter(line["kind"] for line in lines if line["event"] == "correction")
    [placing] = [line for line in lines if line["event"] == "mobs"]
    result = {
        "flying": sum(line["event"] == "flight" for line in lines),
        "lost": Counter(f"{line['cause']}@{line['stage']}" for line in losses if line["cause"] != BOT_FAULT),
        "rejected": sum(line["cause"] == BOT_FAULT for line in losses),
        "ready": len({line["bot"] for line in lines if line["event"] == "view"}),
        "placed": placing["placed"],
        "landed": placing["landed"],
        "landing_seconds": placing["seconds"],
        "strays": placing["strays"],
        "corrections_per_bot": corrections["prediction"] / players,
        "resets": corrections["reset"],
        "tracked": len({line["bot"] for line in stats if line["path"]}),
        "path_max": max(path, default=0.0),
        "path_p99": percentile(path, PATH_PERCENTILE) if len(path) > 1 else 0.0,
        "share": share,
        "lag_p99_ms_max": max((line["lag_p99_ms"] for line in health), default=0.0),
    }
    failed = []
    if result["lost"]:
        failed.append(f"bots lost: {dict(result['lost'])}")
    if result["ready"] < players:
        failed.append(f"{players - result['ready']} of {players} views never ready")
    if flies and result["flying"] < players:
        failed.append(f"{players - result['flying']} of {players} bots never flew")
    if flies and result["tracked"] < result["flying"]:
        failed.append(f"{result['flying'] - result['tracked']} flying bots never had their view moved by the server")
    if result["path_max"] > PATH_BOUND_BLOCKS:
        failed.append(f"server {result['path_max']:.1f} blocks off a bot's path, over {PATH_BOUND_BLOCKS}")
    if result["resets"]:
        failed.append(f"{result['resets']} resets: the server moved bots off their paths")
    invalid = []
    if result["placed"] != (expected := result["flying"] * mobs):
        invalid.append(f"placed {result['placed']} of {expected} mobs")
    if result["landed"] < result["placed"]:
        invalid.append(f"{result['placed'] - result['landed']} of {result['placed']} placed mobs never landed")
    if result["rejected"]:
        invalid.append(f"{result['rejected']} bots sent a packet the server rejected")
    if until is Until.DURATION and share > limits.bot_cpu_share:
        invalid.append(f"bot cpu share {share:.2f} over {limits.bot_cpu_share}")
    if result["lag_p99_ms_max"] > limits.loop_lag_p99_ms:
        invalid.append(f"loop lag p99 {result['lag_p99_ms_max']:.0f} ms over {limits.loop_lag_p99_ms}")
    return result, {Status.FAILED: failed, Status.INVALID: invalid}
