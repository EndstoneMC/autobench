"""CPU of a server's process tree and of its tick thread, from each platform's exact counters."""

import ctypes
import time
from collections.abc import Callable
from ctypes import wintypes
from pathlib import Path
from typing import NamedTuple

import psutil

from autobench.model import Platform
from autobench.servers import PLATFORM

THREAD_QUERY_LIMITED_INFORMATION = 0x0800
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
NS_PER_MS = 1_000_000
CYCLES_PER_MCYCLE = 1_000_000
# Microsoft advises against converting cycles to time; ratios between arms on one machine need no conversion.
UNIT = {Platform.LINUX: "ms", Platform.WINDOWS: "Mcycles"}[PLATFORM]

if PLATFORM is Platform.WINDOWS:
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.OpenThread.restype = kernel32.OpenProcess.restype = wintypes.HANDLE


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
    handle = wintypes.HANDLE(kernel32.OpenThread(THREAD_QUERY_LIMITED_INFORMATION, False, tid))
    description = ctypes.c_wchar_p()
    kernel32.GetThreadDescription(handle, ctypes.byref(description))
    name = description.value
    kernel32.LocalFree(description)
    kernel32.CloseHandle(handle)
    return name


def windows_cycles(open_: Callable[..., int], query: Callable[..., int], access: int, id: int) -> float:
    handle = wintypes.HANDLE(open_(access, False, id))
    cycles = ctypes.c_uint64()
    if not query(handle, ctypes.byref(cycles)):
        raise ctypes.WinError()
    kernel32.CloseHandle(handle)
    return cycles.value / CYCLES_PER_MCYCLE


def linux_process_cpu(process: psutil.Process) -> float:
    return sum(process.cpu_times()[:2]) * 1000


def windows_process_cpu(process: psutil.Process) -> float:
    return windows_cycles(
        kernel32.OpenProcess, kernel32.QueryProcessCycleTime, PROCESS_QUERY_LIMITED_INFORMATION, process.pid
    )


def linux_thread_cpu(thread: Thread) -> float:
    schedstat = Path(f"/proc/{thread.process.pid}/task/{thread.id}/schedstat").read_text()
    return int(schedstat.split()[0]) / NS_PER_MS


def windows_thread_cpu(thread: Thread) -> float:
    return windows_cycles(
        kernel32.OpenThread, kernel32.QueryThreadCycleTime, THREAD_QUERY_LIMITED_INFORMATION, thread.id
    )


thread_name = {Platform.LINUX: linux_thread_name, Platform.WINDOWS: windows_thread_name}[PLATFORM]
process_cpu = {Platform.LINUX: linux_process_cpu, Platform.WINDOWS: windows_process_cpu}[PLATFORM]
thread_cpu = {Platform.LINUX: linux_thread_cpu, Platform.WINDOWS: windows_thread_cpu}[PLATFORM]


def tree(root: psutil.Process) -> list[psutil.Process]:
    return [root, *root.children(recursive=True)]


def threads(root: psutil.Process) -> dict[Thread, float]:
    """CPU seconds of every thread in the process tree."""
    return {
        Thread(process, thread.id, thread_name(process, thread.id)): thread.user_time + thread.system_time
        for process in tree(root)
        for thread in process.threads()
    }


def named(root: psutil.Process, name: str | None) -> Thread | None:
    """The one thread called `name` in the process tree, if a name is given."""
    if not name:
        return None
    [thread] = [thread for thread in threads(root) if thread.name == name]
    return thread


def sample(root: psutil.Process, thread: Thread | None) -> Sample:
    """The wall clock in ms and the CPU, in `UNIT`, of the process tree and of `thread`."""
    return Sample(time.time_ns() // 1_000_000, sum(map(process_cpu, tree(root))), thread and thread_cpu(thread))
