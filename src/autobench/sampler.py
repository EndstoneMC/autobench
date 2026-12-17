"""CPU and memory of a server's process tree and CPU of its tick thread, from Linux's exact counters."""

import threading
import time
from pathlib import Path
from typing import NamedTuple, Self

import psutil

NS_PER_MS = 1_000_000
MS_PER_S = 1000
SAMPLE_SECONDS = 1


class Sample(NamedTuple):
    """CPU ms at wall clock `ms` of the server and its tick thread, and the server's resident bytes."""

    ms: int
    process: float
    thread: float | None
    rss: int


class Thread(NamedTuple):
    process: psutil.Process
    id: int
    name: str | None


def thread_name(process: psutil.Process, tid: int) -> str | None:
    """A thread's name, or None once it has exited: the server starts and ends threads while it loads."""
    try:
        return Path(f"/proc/{process.pid}/task/{tid}/comm").read_text().strip()
    except FileNotFoundError:
        return None


def process_cpu(process: psutil.Process) -> float:
    return sum(process.cpu_times()[:2]) * MS_PER_S


def thread_cpu(thread: Thread) -> float:
    schedstat = Path(f"/proc/{thread.process.pid}/task/{thread.id}/schedstat").read_text()
    return int(schedstat.split()[0]) / NS_PER_MS


def tree(root: psutil.Process) -> list[psutil.Process]:
    return [root, *root.children(recursive=True)]


def threads(root: psutil.Process) -> list[Thread]:
    return [
        Thread(process, thread.id, thread_name(process, thread.id))
        for process in tree(root)
        for thread in process.threads()
    ]


def named(root: psutil.Process, name: str | None) -> Thread | None:
    """The one thread called `name` in the process tree, if a name is given."""
    if not name:
        return None
    [thread] = [thread for thread in threads(root) if thread.name == name]
    return thread


def sample(root: psutil.Process, thread: Thread | None) -> Sample:
    processes = tree(root)
    return Sample(
        time.time_ns() // NS_PER_MS,
        sum(map(process_cpu, processes)),
        thread and thread_cpu(thread),
        sum(process.memory_info().rss for process in processes),
    )


class Sampler(threading.Thread):
    """Samples a server into `samples` once a second while open, until it exits."""

    def __init__(self, root: psutil.Process, thread: Thread | None, samples: list[Sample]) -> None:
        super().__init__()
        self.root = root
        self.thread = thread
        self.samples = samples
        self.stopped = threading.Event()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stopped.set()
        self.join()

    def mark(self) -> Sample:
        """Take a reading now, at a phase boundary."""
        reading = sample(self.root, self.thread)
        self.samples.append(reading)
        return reading

    def run(self) -> None:
        while not self.stopped.is_set():
            try:
                self.samples.append(sample(self.root, self.thread))
            except (psutil.NoSuchProcess, FileNotFoundError):
                return
            self.stopped.wait(SAMPLE_SECONDS)
