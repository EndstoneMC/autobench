"""Sessions: a warm-up run, then blocks of every arm in a seeded order, each run judged into its own directory."""

import csv
import gzip
import hashlib
import json
import os
import platform
import random
import re
import socket
import statistics
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

from autobench import metrics
from autobench.bot import fleet
from autobench.metrics import Tick
from autobench.model import Arm, Experiment, Machine, Scenario, Server, Until
from autobench.resolve import Package, entry
from autobench.sampler import Sample, Sampler, named
from autobench.servers import READY_LINE, READY_TIMEOUT, Console, Exited, install, poll
from autobench.status import Faults, Status, judge

RESULTS = Path("results")
WORK = Path("work")
CACHE = Path("cache")
SCHEMA = 1
SERVER_PORT = 19132
LOOPBACK = "127.0.0.1"
# Sockets the bots leave in TIME_WAIT hold the server port for 60 s on Linux.
PORT_FREE_TIMEOUT = 120
# The level ticks within seconds of the ready line and the probe prints its ticks each second.
PROBE_TIMEOUT = 15
TPS_PERCENTILE = 5
MSPT_PERCENTILES = (50, 95, 99)


@dataclass(frozen=True)
class Run:
    id: str
    arm: Arm
    block: int | None


def plan(arms: Sequence[Arm], blocks: int, seed: int) -> list[Run]:
    """A warm-up run outside any block, then `blocks` blocks of every arm once, in orders drawn from `seed`."""
    rng = random.Random(seed)
    order = [(None, rng.choice(arms))]
    order += [(block, arm) for block in range(1, blocks + 1) for arm in rng.sample(arms, len(arms))]
    return [Run(f"{index:02}-{arm.name}", arm, block) for index, (block, arm) in enumerate(order)]


def bindable(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("", port))
        except OSError:
            return False
    return True


def start(console: Console) -> None:
    """Wait for the server's ready line, then its first probed tick."""
    console.wait_for(READY_LINE, READY_TIMEOUT)
    console.wait("the first tick", lambda line: bool(metrics.ticks([line])), PROBE_TIMEOUT)


def act(scenario: Scenario, parameters: Mapping[str, Any], events: Path) -> tuple[int, int]:
    """Fly the players if the scenario joins any, else hold the server idle; returns the duration's window in ms."""
    seconds = parameters["duration"]
    if any(phase.until is Until.JOINED for phase in scenario.phases):
        [path] = [phase.path for phase in scenario.phases if phase.path]
        [join] = [phase for phase in scenario.phases if phase.until is Until.JOINED]
        begin = fleet.fly(f"{LOOPBACK}:{SERVER_PORT}", parameters, path, join, events)
    else:
        begin = time.time()
        time.sleep(seconds)
    return round(begin * 1000), round((begin + seconds) * 1000)


def summarise(ticks: Sequence[Tick], samples: Sequence[Sample], start: int, end: int) -> dict[str, Any]:
    """Tick timing, server cost and steal between the first and last sample in [start, end] ms."""
    inside = [sample for sample in samples if start <= sample.ms <= end]
    first, last = inside[0], inside[-1]
    window = metrics.within(ticks, first.ms, last.ms)
    periods = metrics.periods(window)
    tps = metrics.tps(window)
    return {
        "start": first.ms,
        "end": last.ms,
        "ticks": len(window),
        "tps": {"mean": statistics.fmean(tps), f"p{TPS_PERCENTILE}": metrics.percentile(tps, TPS_PERCENTILE)},
        "mspt": {f"p{p}": metrics.percentile(periods, p) for p in MSPT_PERCENTILES} | {"max": max(periods)},
        "cost": {
            "process": metrics.cost(first.process, last.process, window),
            "tick": None if first.thread is None else metrics.cost(first.thread, last.thread, window),
        },
        "steal": (last.steal - first.steal) / (last.cpu - first.cpu),
    }


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def digest(path: Path) -> dict[str, str]:
    return {"name": path.stem, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def provenance(experiment: Path, scenario: Path, machine: Path, lock: Sequence[Package]) -> dict[str, Any]:
    """The config files a session runs by their hashes, the host's CPU and kernel, and the locked versions."""
    cpu = re.search(r"^model name\s*: (.*)$", Path("/proc/cpuinfo").read_text(), re.MULTILINE)[1]
    return {
        "experiment": digest(experiment),
        "scenario": digest(scenario),
        "machine": digest(machine) | {"cpu": cpu, "cores": os.cpu_count(), "kernel": platform.release()},
        "lock": list(map(entry, lock)),
    }


@dataclass(frozen=True)
class Session:
    experiment: Experiment
    scenario: Scenario
    machine: Machine
    servers: Mapping[str, Server]
    lock: Sequence[Package]
    parameters: Mapping[str, Any]
    provenance: Mapping[str, Any]

    def execute(self, run: Run, directory: Path, work: Path) -> dict[str, Any]:
        """Install, start, load and stop the run's server in `work`; judge the run and record it in `directory`."""
        directory.mkdir()
        server = self.servers[run.arm.server]
        events = directory / "bots.jsonl.gz"
        command = install(run.arm, server, self.parameters, self.lock, CACHE, work)
        poll(f"free port {SERVER_PORT}", lambda: bindable(SERVER_PORT), PORT_FREE_TIMEOUT)
        faults: Faults = defaultdict(list)
        samples: list[Sample] = []
        with Console(command, work / "server", work / "server.log") as console:
            try:
                start(console)
                root = psutil.Process(console.process.pid)
                with Sampler(root, named(root, server.tick_thread), samples):
                    begin, end = act(self.scenario, self.parameters, events)
                console.wait(
                    f"tick at {end} ms", lambda line: any(t.ms >= end for t in metrics.ticks([line])), PROBE_TIMEOUT
                )
                if code := console.stop():
                    faults[Status.CRASHED].append(f"server exited with {code} on stop")
            except Exited as exited:
                faults[Status.CRASHED].append(str(exited))
        ticks = metrics.ticks((work / "server.log").read_text(encoding="utf-8").splitlines())
        write_csv(directory / "ticks.csv.gz", Tick._fields, ticks)
        write_csv(directory / "samples.csv.gz", Sample._fields, samples)
        summaries = {}
        if not faults[Status.CRASHED]:
            [measured] = [phase.name for phase in self.scenario.phases if phase.measure]
            summaries["phases"] = {measured: summarise(ticks, samples, begin, end)}
            limits = self.machine.limits
            if (steal := summaries["phases"][measured]["steal"]) > limits.steal_share:
                faults[Status.INVALID].append(f"steal {steal:.3f} over {limits.steal_share}")
            if events.exists():
                summaries["bots"], bot_faults = fleet.summary(events, self.parameters["players"], limits)
                for status, reasons in bot_faults.items():
                    faults[status] += reasons
        record = {
            "schema": SCHEMA,
            **self.provenance,
            "run": {"id": run.id, "session": directory.parent.name, "block": run.block},
            "order_seed": self.experiment.order_seed,
            "arm": asdict(run.arm),
            "parameters": self.parameters,
            "status": judge(faults),
            "reasons": {status: reasons for status, reasons in faults.items() if reasons},
            **summaries,
        }
        (directory / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        return record

    def run(self) -> list[Status]:
        """Every run of the plan into a new session directory; returns their statuses."""
        name = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{self.experiment.name}-{self.scenario.name}"
        results = RESULTS.absolute() / name
        results.mkdir(parents=True)
        statuses = []
        for run in plan(self.experiment.arms, self.experiment.repeats, self.experiment.order_seed):
            record = self.execute(run, results / run.id, WORK.absolute() / name / run.id)
            print(f"{run.id}: {record['status']} {json.dumps(record['reasons'])} {json.dumps(record.get('phases'))}")
            statuses.append(record["status"])
        return statuses
