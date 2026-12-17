"""CPU of a server's process tree and of its tick thread, from Linux's exact counters."""

import time
from pathlib import Path
from typing import NamedTuple

import psutil

NS_PER_MS = 1_000_000


class Sample(NamedTuple):
    ms: int
    process: float
    thread: float | None


class Thread(NamedTuple):
    process: psutil.Process
    id: int
    name: str


def thread_name(process: psutil.Process, tid: int) -> str:
    return Path(f"/proc/{process.pid}/task/{tid}/comm").read_text().strip()


def process_cpu(process: psutil.Process) -> float:
    return sum(process.cpu_times()[:2]) * 1000


def thread_cpu(thread: Thread) -> float:
    schedstat = Path(f"/proc/{thread.process.pid}/task/{thread.id}/schedstat").read_text()
    return int(schedstat.split()[0]) / NS_PER_MS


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
    """The wall clock in ms and the CPU in ms of the process tree and of `thread`."""
    return Sample(time.time_ns() // 1_000_000, sum(map(process_cpu, tree(root))), thread and thread_cpu(thread))
