"""CPU of a server's process tree and of its tick thread, sampled once a second."""

import ctypes
import time
from ctypes import wintypes
from pathlib import Path
from typing import NamedTuple

import psutil

from autobench.model import Platform
from autobench.servers import PLATFORM

THREAD_QUERY_LIMITED_INFORMATION = 0x0800


class Sample(NamedTuple):
    ms: int
    process: float
    thread: float | None


class Thread(NamedTuple):
    process: psutil.Process
    id: int
    name: str


def linux_thread_name(process: psutil.Process, tid: int) -> str:
    return Path(f"/proc/{process.pid}/task/{tid}/comm").read_text().strip()


def windows_thread_name(_: psutil.Process, tid: int) -> str:
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.OpenThread.restype = wintypes.HANDLE
    handle = kernel32.OpenThread(THREAD_QUERY_LIMITED_INFORMATION, False, tid)
    description = ctypes.c_wchar_p()
    kernel32.GetThreadDescription(wintypes.HANDLE(handle), ctypes.byref(description))
    name = description.value
    kernel32.LocalFree(description)
    kernel32.CloseHandle(wintypes.HANDLE(handle))
    return name


thread_name = {Platform.LINUX: linux_thread_name, Platform.WINDOWS: windows_thread_name}[PLATFORM]


def tree(root: psutil.Process) -> list[psutil.Process]:
    return [root, *root.children(recursive=True)]


def threads(root: psutil.Process) -> dict[Thread, float]:
    """CPU seconds of every thread in the process tree."""
    return {
        Thread(process, thread.id, thread_name(process, thread.id)): thread.user_time + thread.system_time
        for process in tree(root)
        for thread in process.threads()
    }


def process_cpu(root: psutil.Process) -> float:
    return sum(sum(process.cpu_times()[:2]) for process in tree(root))


def thread_cpu(thread: Thread) -> float:
    [times] = [t for t in thread.process.threads() if t.id == thread.id]
    return times.user_time + times.system_time


def sample(root: psutil.Process, tick_thread: str | None, seconds: int) -> list[Sample]:
    """Process tree and tick thread CPU seconds at each whole second for `seconds` seconds."""
    thread = None
    if tick_thread:
        [thread] = [thread for thread in threads(root) if thread.name == tick_thread]
    start = time.monotonic()
    samples = []
    for second in range(seconds + 1):
        time.sleep(max(start + second - time.monotonic(), 0))
        samples.append(Sample(time.time_ns() // 1_000_000, process_cpu(root), thread_cpu(thread) if thread else None))
    return samples
