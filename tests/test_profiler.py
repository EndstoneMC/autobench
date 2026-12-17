import struct
from pathlib import Path

import pytest

from autobench.metrics import Tick
from autobench.profiler import (
    EH_FRAME_HDR,
    PAGE,
    PERIOD_MS,
    PROT_EXEC,
    PT_GNU_EH_FRAME,
    PT_LOAD,
    RECORD_MMAP2,
    Names,
    Stack,
    attribute,
    fix_mappings,
)


def elf(path: Path, *segments: tuple[int, int, int, int], payload: bytes = b"") -> Path:
    """An ELF header, its program headers, each (kind, file offset, vaddr, file size), and `payload` after them."""
    header = bytearray(64)
    struct.pack_into("<Q", header, 0x20, 64)
    struct.pack_into("<HH", header, 0x36, 56, len(segments))
    table = b"".join(
        struct.pack("<IIQQQQQQ", kind, 5, offset, vaddr, vaddr, size, size, PAGE)
        for kind, offset, vaddr, size in segments
    )
    path.write_bytes(header + table + payload)
    return path


def mmap2(pgoff: int, prot: int, name: str) -> bytes:
    filename = name.encode() + b"\0" * (8 - len(name) % 8)
    body = struct.pack("<IIQQQ24xII", 1, 1, 0x7F0000000000, 0x1000, pgoff, prot, 0) + filename
    return struct.pack("<IHH", RECORD_MMAP2, 0, 8 + len(body)) + body


def perf_data(path: Path, *records: bytes) -> Path:
    data = b"".join(records)
    header = b"PERFILE2" + struct.pack("<QQQQQQ", 104, 0, 0, 0, 104, len(data)) + bytes(48)
    path.write_bytes(header + data)
    return path


def pgoffs(path: Path) -> list[int]:
    data = path.read_bytes()[104:]
    result, at = [], 0
    while at < len(data):
        result.append(struct.unpack_from("<Q", data, at + 32)[0])
        at += struct.unpack_from("<H", data, at + 6)[0]
    return result


def test_fix_mappings_moves_the_page_offset_of_an_executable_mapping_to_its_segment_s_vaddr(tmp_path: Path) -> None:
    binary = elf(tmp_path / "bedrock_server", (PT_LOAD, 0, 0, 0x3000), (PT_LOAD, 0x3580, 0x4580, 0x8000))
    data = perf_data(
        tmp_path / "perf.data",
        mmap2(0x3000, PROT_EXEC, str(binary)),
        mmap2(0x5000, PROT_EXEC, str(binary)),
        mmap2(0x3000, 1, str(binary)),
        mmap2(0x2000, PROT_EXEC, str(binary)),
        mmap2(0x3000, PROT_EXEC, "//anon"),
    )
    fix_mappings(data)
    assert pgoffs(data) == [0x4000, 0x6000, 0x3000, 0x2000, 0x3000]


CLONE, START = 0x7F00, 0x7F01


def stack(ms: float, *frames: str | None) -> Stack:
    """A sample unwound to the thread's entry through glibc's unnamed start and clone frames."""
    return Stack(ms, (*frames, None, None), (*range(len(frames)), START, CLONE))


def test_attribute_counts_each_named_function_once_per_sample_in_each_whole_tick() -> None:
    ticks = [Tick(n, 1000 + 50 * n) for n in range(4)]
    samples = [
        stack(1000, "tick", "tick"),
        stack(1010, None, "tick"),
        stack(1060, "send"),
        Stack(1070, ("send", None), (1, 2)),
        stack(1149, "tick"),
        stack(1160, None),
    ]
    profile = attribute(samples, ticks)
    assert (profile["ticks"], profile["samples"]) == (3, 6)
    assert profile["ms"] == pytest.approx(5 / 3 * PERIOD_MS)
    assert profile["functions"]["tick"]["ms"] == pytest.approx(PERIOD_MS)
    assert profile["functions"]["send"]["ms"] == pytest.approx(2 / 3 * PERIOD_MS)
    assert profile["functions"]["send"]["se"] == pytest.approx(PERIOD_MS * (4 / 3) ** 0.5 / 3**0.5)
    assert profile["unwound"] == pytest.approx(5 / 6)
    assert profile["named"] == pytest.approx(4 / 5)


def test_named_leaves_out_the_frames_every_unwound_sample_shares() -> None:
    samples = [Stack(ms, (None, "start_thread", "clone3"), (ms, START, CLONE)) for ms in (1000, 1001)]
    samples.append(Stack(1002, ("tick", "start_thread", "clone3"), (1, START, CLONE)))
    assert attribute(samples, [Tick(0, 1000), Tick(1, 1001), Tick(2, 1002)])["named"] == pytest.approx(1 / 3)


def test_names_name_functions_only_in_a_binary_where_every_function_of_the_table_starts_one(tmp_path: Path) -> None:
    starts = (0x2000, 0x2100, 0x2200)
    at = 64 + 56
    table = b"".join(struct.pack("<ii", start - 0x1000, 0) for start in starts)
    hdr = EH_FRAME_HDR + struct.pack("<iI", 0, len(starts)) + table
    binary = str(elf(tmp_path / "bedrock_server", (PT_GNU_EH_FRAME, at, 0x1000, len(hdr)), payload=hdr))
    names = Names({0x2100: "_ZN5Level4tickEv", 0x2200: "_ZN5Level7_subTickEv"})
    assert [names(binary, vaddr) for vaddr in (0x2000, 0x2100, 0x21FF, 0x2250)] == [
        None,
        "_ZN5Level4tickEv",
        "_ZN5Level4tickEv",
        "_ZN5Level7_subTickEv",
    ]
    assert Names({0x2180: "_ZN5Level4tickEv"})(binary, 0x2190) is None
    assert names("[kernel.kallsyms]", 0x2100) is None
