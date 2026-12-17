"""A perf profile of the tick thread after the measured window: inclusive ms per tick of each named function."""

import functools
import math
import re
import statistics
import struct
import subprocess
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterator, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any, NamedTuple

from autobench.metrics import Tick

# One sample per 250 us of the thread's CPU.
PERIOD_NS = 250_000
PERIOD_MS = PERIOD_NS / 1_000_000
# The user stack copied with each sample, deep enough to unwind the tick thread.
STACK_BYTES = 16384
# The ring buffer that loses no sample, within the memory an unprivileged perf may lock by default.
BUFFER = "1M"
# glibc's entry of every thread: a call chain unwound to it is whole.
THREAD_ENTRY = "start_thread"
TRUSTED_UNWOUND = 0.9
# The longest perf's start, the bots' stop after the window and the processing of a profile take on ci.
PROFILE_SECONDS = 120
MS_PER_S = 1000

RECORD_MMAP2 = 10
PROT_EXEC = 4
PT_LOAD = 1
PAGE = 0x1000


def record(tid: int, seconds: float, data: Path) -> None:
    """Sample thread `tid` on CPU for `seconds` with DWARF call chains and wall-clock times into `data`."""
    command = ["perf", "record", "-q", "-N", "-m", BUFFER, "-e", "cpu-clock", "-c", str(PERIOD_NS)]
    command += ["--clockid", "realtime", "--call-graph", f"dwarf,{STACK_BYTES}", "-t", str(tid), "-o", str(data)]
    command += ["--", "sleep", str(seconds)]
    subprocess.run(command, check=True)


@functools.cache
def shifts(path: Path) -> list[tuple[int, int, int]]:
    """Each LOAD segment's file pages and how far its vaddr lies past its file offset."""
    with path.open("rb") as f:
        header = f.read(64)
        [table] = struct.unpack_from("<Q", header, 0x20)
        size, count = struct.unpack_from("<HH", header, 0x36)
        f.seek(table)
        headers = f.read(size * count)
    result = []
    for index in range(count):
        kind, _, offset, vaddr, _, length = struct.unpack_from("<IIQQQQ", headers, index * size)
        if kind == PT_LOAD:
            start = offset & ~(PAGE - 1)
            result.append((start, offset + length, (vaddr & ~(PAGE - 1)) - start))
    return result


def fix_mappings(data: Path) -> None:
    """Shift each executable file mapping's page offset in `data` to its segment's vaddr. perf's DWARF unwinder takes
    a binary's load base as mapping start minus page offset, which is wrong where a LOAD segment's vaddr differs from
    its file offset, as in BDS; its call chains then stop at the leaf."""
    with data.open("r+b") as f:
        header = f.read(56)
        start, size = struct.unpack_from("<QQ", header, 40)
        f.seek(start)
        records = bytearray(f.read(size))
        at = 0
        while at < len(records):
            kind, _, length = struct.unpack_from("<IHH", records, at)
            if kind == RECORD_MMAP2 and struct.unpack_from("<I", records, at + 64)[0] & PROT_EXEC:
                path = Path(records[at + 72 : records.index(0, at + 72)].decode())
                if path.is_file():
                    pgoff = struct.unpack_from("<Q", records, at + 32)[0]
                    for low, high, shift in shifts(path):
                        if low <= pgoff < high:
                            struct.pack_into("<Q", records, at + 32, pgoff + shift)
            at += length
        f.seek(start)
        f.write(records)


FRAME = re.compile(r"\s+[0-9a-f]+ (\S+) \(")
UNKNOWN = "[unknown]"


class Stack(NamedTuple):
    """A sample: its wall-clock ms and its frames' names, leaf first, None where unnamed."""

    ms: float
    frames: tuple[str | None, ...]


def stacks(data: Path) -> Iterator[Stack]:
    """The samples in `data`, oldest first."""
    script = ["perf", "script", "-i", str(data), "-F", "time,ip,sym,dsoff", "--no-demangle"]
    with subprocess.Popen(script, stdout=subprocess.PIPE, text=True) as perf:
        ms, frames = 0.0, []
        for line in perf.stdout:
            if frame := FRAME.match(line):
                frames.append(None if frame[1] == UNKNOWN else frame[1])
            elif line.strip():
                ms = float(line.strip().rstrip(":")) * MS_PER_S
            else:
                yield Stack(ms, tuple(frames))
                frames = []
    if perf.returncode:
        raise subprocess.CalledProcessError(perf.returncode, script)


def attribute(samples: Sequence[Stack], ticks: Sequence[Tick]) -> dict[str, Any]:
    """Each named function's ms per tick, inclusive, as mean and standard error over the ticks that start and end
    within the samples; the thread's ms per tick; the share of samples unwound to the thread's entry, and the share
    of those with a named frame below it."""
    spans = [(a.ms, b.ms) for a, b in pairwise(ticks) if samples[0].ms <= a.ms and b.ms <= samples[-1].ms]
    starts = [start for start, _ in spans]
    counts = [Counter[str]() for _ in spans]
    totals = [0] * len(spans)
    for sample in samples:
        index = bisect_right(starts, sample.ms) - 1
        if index >= 0 and sample.ms < spans[index][1]:
            totals[index] += 1
            counts[index].update({name for name in sample.frames if name})
    unwound = [sample.frames for sample in samples if THREAD_ENTRY in sample.frames]
    named = [frames for frames in unwound if any(frames[: frames.index(THREAD_ENTRY)])]
    names = {name for count in counts for name in count}
    functions = {name: per_tick([count[name] for count in counts]) for name in names}
    return {
        "ticks": len(spans),
        "samples": len(samples),
        "ms": statistics.fmean(totals) * PERIOD_MS,
        "unwound": len(unwound) / len(samples),
        "named": len(named) / len(unwound),
        "functions": dict(sorted(functions.items(), key=lambda item: -item[1]["ms"])),
    }


def per_tick(counts: Sequence[int]) -> dict[str, float]:
    """Mean ms per tick and its standard error from each tick's sample count."""
    ms = [count * PERIOD_MS for count in counts]
    return {"ms": statistics.fmean(ms), "se": statistics.stdev(ms) / math.sqrt(len(ms))}


def demangle(names: Sequence[str]) -> list[str]:
    """C++ names as the source spells them; c++filt passes other names through."""
    lines = "".join(f"{name}\n" for name in names)
    return subprocess.run(["c++filt"], input=lines, capture_output=True, text=True, check=True).stdout.splitlines()


def summarise(data: Path, ticks: Sequence[Tick]) -> dict[str, Any]:
    """The profile in `data`, split by `ticks`, with its functions' names demangled."""
    fix_mappings(data)
    profile = attribute(list(stacks(data)), ticks)
    functions = profile["functions"]
    profile["functions"] = dict(zip(demangle(list(functions)), functions.values(), strict=True))
    return profile
