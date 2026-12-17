"""A perf profile of the tick thread after the measured window: inclusive ms per tick of each named function."""

import functools
import hashlib
import math
import re
import statistics
import struct
import subprocess
import urllib.request
from array import array
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from itertools import pairwise, takewhile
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
TRUSTED_UNWOUND = 0.9
# Ten times what perf's start, the bots' stop after the window and the processing of a profile took on ci: 2 s.
PROFILE_SECONDS = 20
MS_PER_S = 1000

RECORD_MMAP2 = 10
PROT_EXEC = 4
PT_LOAD = 1
PT_GNU_EH_FRAME = 0x6474E550
PAGE = 0x1000
# Version 1, a pc-relative 4-byte pointer to .eh_frame, a 4-byte count and a table of 4-byte offsets from the header.
EH_FRAME_HDR = bytes((1, 0x1B, 0x03, 0x3B))


def record(tid: int, seconds: float, data: Path) -> None:
    """Sample thread `tid` on CPU for `seconds` with DWARF call chains and wall-clock times into `data`."""
    command = ["perf", "record", "-q", "-N", "-m", BUFFER, "-e", "cpu-clock", "-c", str(PERIOD_NS)]
    command += ["--clockid", "realtime", "--call-graph", f"dwarf,{STACK_BYTES}", "-t", str(tid), "-o", str(data)]
    command += ["--", "sleep", str(seconds)]
    subprocess.run(command, check=True)


class Segment(NamedTuple):
    kind: int
    offset: int
    vaddr: int
    size: int


@functools.cache
def segments(path: Path) -> list[Segment]:
    """An ELF file's program headers."""
    with path.open("rb") as f:
        header = f.read(64)
        [table] = struct.unpack_from("<Q", header, 0x20)
        size, count = struct.unpack_from("<HH", header, 0x36)
        f.seek(table)
        headers = f.read(size * count)
    return [Segment(*struct.unpack_from("<I4xQQ8xQ", headers, index * size)) for index in range(count)]


def shifts(path: Path) -> list[tuple[int, int, int]]:
    """Each LOAD segment's file pages and how far its vaddr lies past its file offset."""
    loads = [segment for segment in segments(path) if segment.kind == PT_LOAD]
    return [(s.offset & -PAGE, s.offset + s.size, (s.vaddr & -PAGE) - (s.offset & -PAGE)) for s in loads]


@functools.cache
def function_starts(path: Path) -> list[int]:
    """The vaddr of every function in an ELF file with unwind tables, ascending, from its .eh_frame_hdr's search
    table."""
    [header] = [segment for segment in segments(path) if segment.kind == PT_GNU_EH_FRAME]
    with path.open("rb") as f:
        f.seek(header.offset)
        data = f.read(header.size)
    if data[:4] != EH_FRAME_HDR:
        raise ValueError(f"{path}: .eh_frame_hdr encoded as {data[:4].hex()}")
    [count] = struct.unpack_from("<I", data, 8)
    table = array("i")
    table.frombytes(data[12 : 12 + 8 * count])
    return [header.vaddr + offset for offset in table[::2]]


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


FRAME = re.compile(r"\s+([0-9a-f]+) (\S+) \((.*?)(?:\+0x([0-9a-f]+))?\)$")
UNKNOWN = "[unknown]"
# An Endstone symbol table's functions: the mangled names, with their vaddrs in the BDS build it is for.
SYMBOL = re.compile(r'\{"(_Z\w+)", (\d+)\}')


@functools.cache
def symbols(url: str, sha256: str) -> dict[int, str]:
    """The functions of the Endstone symbol table at `url`, by vaddr, checked against its locked sha256."""
    with urllib.request.urlopen(url) as response:
        text = response.read()
    if (found := hashlib.sha256(text).hexdigest()) != sha256:
        raise ValueError(f"{url}: sha256 {found}, locked {sha256}")
    return {int(vaddr): name for name, vaddr in SYMBOL.findall(text.decode())}


class Names:
    """A symbol table's names of the functions in a binary it is for: one in which each of its functions starts a
    function."""

    def __init__(self, table: Mapping[int, str]) -> None:
        self.table = table
        self.starts: dict[str, list[int] | None] = {}

    def __call__(self, binary: str, vaddr: int) -> str | None:
        if binary not in self.starts:
            path = Path(binary)
            starts = function_starts(path) if path.is_file() else []
            self.starts[binary] = starts if self.table.keys() <= set(starts) else None
        if starts := self.starts[binary]:
            return self.table.get(starts[bisect_right(starts, vaddr) - 1])
        return None


class Stack(NamedTuple):
    """A sample: its wall-clock ms, its frames' names, None where unnamed, and their addresses, leaf first."""

    ms: float
    frames: tuple[str | None, ...]
    ips: tuple[int, ...]


def stacks(data: Path, names: Names) -> Iterator[Stack]:
    """The samples in `data`, oldest first, with the frames perf cannot name named by `names`. A caller's frame is
    looked up one byte before its return address, which a call at a function's end leaves past it."""
    script = ["perf", "script", "-i", str(data), "-F", "time,ip,sym,dsoff", "--no-demangle"]
    with subprocess.Popen(script, stdout=subprocess.PIPE, text=True) as perf:
        ms, frames, ips = 0.0, [], []
        for line in perf.stdout:
            if frame := FRAME.match(line):
                ip, symbol, binary, offset = frame.groups()
                if symbol == UNKNOWN:
                    symbol = offset and names(binary, int(offset, 16) - (1 if frames else 0))
                frames.append(symbol)
                ips.append(int(ip, 16))
            elif line.strip():
                ms = float(line.strip().rstrip(":")) * MS_PER_S
            else:
                yield Stack(ms, tuple(frames), tuple(ips))
                frames, ips = [], []
    if perf.returncode:
        raise subprocess.CalledProcessError(perf.returncode, script)


def attribute(samples: Sequence[Stack], ticks: Sequence[Tick]) -> dict[str, Any]:
    """Each named function's ms per tick, inclusive, as mean and standard error over the ticks that start and end
    within the samples; the thread's ms per tick; the share of samples unwound to the thread's entry, the outermost
    frame most samples end in; and the share of those with a named frame below the frames they all share."""
    spans = [(a.ms, b.ms) for a, b in pairwise(ticks) if samples[0].ms <= a.ms and b.ms <= samples[-1].ms]
    starts = [start for start, _ in spans]
    counts = [Counter[str]() for _ in spans]
    totals = [0] * len(spans)
    for sample in samples:
        index = bisect_right(starts, sample.ms) - 1
        if index >= 0 and sample.ms < spans[index][1]:
            totals[index] += 1
            counts[index].update({name for name in sample.frames if name})
    [(entry, _)] = Counter(sample.ips[-1] for sample in samples).most_common(1)
    unwound = [sample for sample in samples if sample.ips[-1] == entry]
    outermost = zip(*(sample.ips[::-1] for sample in unwound), strict=False)
    shared = sum(1 for _ in takewhile(lambda ips: len(set(ips)) == 1, outermost))
    named = [sample for sample in unwound if any(sample.frames[: len(sample.frames) - shared])]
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


def summarise(data: Path, ticks: Sequence[Tick], table: Mapping[int, str]) -> dict[str, Any]:
    """The profile in `data`, split by `ticks`, with the functions perf cannot name named from `table`, demangled."""
    fix_mappings(data)
    profile = attribute(list(stacks(data, Names(table))), ticks)
    functions = profile["functions"]
    profile["functions"] = dict(zip(demangle(list(functions)), functions.values(), strict=True))
    return profile
