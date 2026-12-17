"""Tick probe lines and CPU samples into per-tick and per-second metrics."""

import re
import statistics
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable, Sequence
from itertools import pairwise
from typing import NamedTuple

TICKS = re.compile(r"autobench ticks (\d+) (\d+)((?: \d+)*)$")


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


def cost(times: Sequence[int], cpu: Sequence[float], ticks: Sequence[Tick]) -> list[float]:
    """CPU milliseconds per tick between consecutive samples of CPU seconds taken at `times` ms."""
    return [
        (c1 - c0) * 1000 / len(within(ticks, t0, t1)) for (t0, c0), (t1, c1) in pairwise(zip(times, cpu, strict=True))
    ]


def percentile(values: Sequence[float], p: int) -> float:
    return statistics.quantiles(values, n=100, method="inclusive")[p - 1]
