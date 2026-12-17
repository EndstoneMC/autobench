"""Tick probe lines and CPU readings into per-tick and per-second metrics."""

import re
import statistics
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable, Sequence
from itertools import pairwise
from typing import NamedTuple

TICKS = re.compile(r"autobench ticks (\d+) (\d+)((?: \d+)*)$")
POSITION = re.compile(r"autobench player (\d+) (\S+) (\S+) (\S+) (.+)$")


class Tick(NamedTuple):
    number: int
    ms: int


def ticks(lines: Iterable[str]) -> list[Tick]:
    """Every probed tick in console `lines`; raises where the probe skipped or repeated a tick."""
    result: list[Tick] = []
    for line in lines:
        if not (match := TICKS.search(line.rstrip())):
            continue
        number, ms = int(match[1]), int(match[2])
        if result and number != result[-1].number + 1:
            raise ValueError(f"tick {number} follows probed tick {result[-1].number}")
        result.append(Tick(number, ms))
        for delta in match[3].split():
            number += 1
            ms += int(delta)
            result.append(Tick(number, ms))
    return result


class Position(NamedTuple):
    tick: int
    x: float
    y: float
    z: float
    player: str


def position(line: str) -> Position | None:
    """A player's position at a tick, if `line` is a probe position line."""
    if not (match := POSITION.search(line.rstrip())):
        return None
    return Position(int(match[1]), float(match[2]), float(match[3]), float(match[4]), match[5])


def within(ticks: Sequence[Tick], start: int, end: int) -> Sequence[Tick]:
    """The ticks that started in [start, end) ms."""
    times = [tick.ms for tick in ticks]
    return ticks[bisect_left(times, start) : bisect_left(times, end)]


def periods(ticks: Sequence[Tick]) -> list[int]:
    """Milliseconds between consecutive tick starts: MSPT."""
    return [b.ms - a.ms for a, b in pairwise(ticks)]


def tps(ticks: Sequence[Tick]) -> list[float]:
    """1000 / mean period of the periods ending in each whole wall second from the first tick; 0 where none ends."""
    seconds: defaultdict[int, list[int]] = defaultdict(list)
    for a, b in pairwise(ticks):
        seconds[(b.ms - ticks[0].ms) // 1000].append(b.ms - a.ms)
    return [
        1000 * len(ended) / sum(ended) if (ended := seconds[second]) else 0.0
        for second in range((ticks[-1].ms - ticks[0].ms) // 1000)
    ]


def cost(cpu0: float, cpu1: float, ticks: Sequence[Tick]) -> float:
    """CPU per tick between two readings of a CPU counter."""
    return (cpu1 - cpu0) / len(ticks)


def percentile(values: Sequence[float], p: int) -> float:
    return statistics.quantiles(values, n=100, method="inclusive")[p - 1]
