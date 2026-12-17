"""Sessions: a warm-up run, then blocks of every arm in a seeded order, each run judged into its own directory."""

import csv
import gzip
import json
import os
import platform
import random
import re
import shutil
import socket
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

from autobench import metrics
from autobench.bot import fleet
from autobench.metrics import Tick
from autobench.model import (
    EXPERIMENTS,
    MACHINES,
    SCENARIOS,
    SERVERS,
    Arm,
    Experiment,
    Machine,
    Phase,
    Scenario,
    Server,
    Until,
)
from autobench.resolve import Package, checkout, entry, runtime, sha256, tree_digest
from autobench.sampler import MS_PER_S, Sample, Sampler, named
from autobench.servers import CACHE, PACK, READY_LINE, READY_TIMEOUT, Console, Exited, Hung, install, poll
from autobench.status import Faults, Status, judge
from autobench.world import World, terrain

RESULTS = Path("results")
WORK = Path("work")
SCHEMA = 1
SERVER_PORT = 19132
LOOPBACK = "127.0.0.1"
# Sockets the bots leave in TIME_WAIT hold the server port for 60 s on Linux.
PORT_FREE_TIMEOUT = 120
# The level ticks within seconds of the ready line and the probe prints its ticks each second.
PROBE_TIMEOUT = 15
CENSUS_EVENT = "autobench:census"
CENSUS = re.compile(r"autobench census (\d+) ([0-9a-f]{8})$")
TPS_PERCENTILE = 5
PERIOD_PERCENTILES = (50, 95, 99)
ORDER_SEED_BITS = 32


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


def act(scenario: Scenario, parameters: Mapping[str, Any], events: Path) -> tuple[float, dict[Until, float]]:
    """Join the players if the scenario has any, else hold idle; returns its start and each realised phase's end."""
    start = time.time()
    seconds = parameters["duration"] if any(phase.until is Until.DURATION for phase in scenario.phases) else 0
    if scenario.join:
        ready = fleet.fly(f"{LOOPBACK}:{SERVER_PORT}", parameters, scenario, seconds, events)
        return start, {Until.VIEWS_READY: ready, Until.DURATION: ready + seconds}
    time.sleep(seconds)
    return start, {Until.DURATION: start + seconds}


def census(console: Console) -> dict[str, Any]:
    """How many mobs the pack placed and a hash of where."""
    console.send(f"scriptevent {CENSUS_EVENT}")
    line = console.wait("the census", lambda line: bool(CENSUS.search(line.rstrip())), PROBE_TIMEOUT)
    placed, positions = CENSUS.search(line.rstrip()).groups()
    return {"placed": int(placed), "positions": positions}


def window(phases: Sequence[Phase], start: float, ends: Mapping[Until, float]) -> tuple[str, int, int]:
    """The measured phase's name and span in ms: from the end of the phase before it, or `start`, to its own end."""
    [index] = [index for index, phase in enumerate(phases) if phase.measure]
    begin = ends[phases[index - 1].until] if index else start
    return phases[index].name, round(begin * MS_PER_S), round(ends[phases[index].until] * MS_PER_S)


def summarise(ticks: Sequence[Tick], samples: Sequence[Sample], start: int, end: int) -> dict[str, Any]:
    """Tick timing, server cost and peak memory between the first and last sample in [start, end] ms."""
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
        "period": {f"p{p}": metrics.percentile(periods, p) for p in PERIOD_PERCENTILES} | {"max": max(periods)},
        "cost": {
            "process": metrics.cost(first.process, last.process, window),
            "tick": None if first.thread is None else metrics.cost(first.thread, last.thread, window),
        },
        "rss": max(sample.rss for sample in inside),
    }


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def digest(directory: Path, name: str) -> dict[str, str]:
    return {"name": name, "sha256": sha256(directory / f"{name}.toml")}


def lineage(server: Server, servers: Mapping[str, Server]) -> list[str]:
    """A server's name and the names of the files it is based on."""
    return [server.name, *(lineage(servers[server.base], servers) if server.base else [])]


@dataclass(frozen=True)
class Session:
    experiment: Experiment
    scenario: Scenario
    machine: Machine
    servers: Mapping[str, Server]
    lock: Sequence[Package]
    parameters: Mapping[str, Any]
    world: World | None

    def provenance(self) -> dict[str, Any]:
        """The config, server and pack files by their hashes, the host, and the versions of everything that runs."""
        cpu = re.search(r"^model name\s*: (.*)$", Path("/proc/cpuinfo").read_text(), re.MULTILINE)[1]
        servers = {name for arm in self.experiment.arms for name in lineage(self.servers[arm.server], self.servers)}
        return {
            "experiment": digest(EXPERIMENTS, self.experiment.name),
            "scenario": digest(SCENARIOS, self.scenario.name),
            "machine": digest(MACHINES, self.machine.name)
            | {"cpu": cpu, "cores": os.cpu_count(), "kernel": platform.release()},
            "servers": [digest(SERVERS, name) for name in sorted(servers)],
            "pack": {"name": PACK.name, "sha256": tree_digest(PACK)},
            "autobench": checkout(),
            "lock": list(map(entry, self.lock)),
            "runtime": list(map(entry, runtime())),
        }

    def execute(self, run: Run, directory: Path, work: Path, header: Mapping[str, Any]) -> dict[str, Any]:
        """Install, start, load and stop the run's server in `work`; judge the run and record it after `header`."""
        directory.mkdir()
        server = self.servers[run.arm.server]
        events = directory / "bots.jsonl.gz"
        pregen = self.world.directory / "world" if self.world else None
        command = install(run.arm, server, self.parameters, self.lock, CACHE, work, pregen)
        poll(f"free port {SERVER_PORT}", lambda: bindable(SERVER_PORT), PORT_FREE_TIMEOUT)
        faults: Faults = defaultdict(list)
        samples: list[Sample] = []
        summaries: dict[str, Any] = {}
        log = directory / "server.log"
        with Console(command, work / "server", log) as console:
            try:
                start(console)
                if self.world and (read := terrain(console, self.world)) != (built := self.world.built()["digest"]):
                    faults[Status.INVALID].append(f"terrain digest {read}, built {built}")
                for rule, value in self.scenario.gamerules.items():
                    console.send(f"gamerule {rule} {str(value).lower()}")
                root = psutil.Process(console.process.pid)
                with Sampler(root, named(root, server.tick_thread), samples):
                    measured, begin, end = window(self.scenario.phases, *act(self.scenario, self.parameters, events))
                console.wait(
                    f"tick at {end} ms", lambda line: any(t.ms >= end for t in metrics.ticks([line])), PROBE_TIMEOUT
                )
                if self.scenario.mob:
                    summaries["mobs"] = census(console)
                if code := console.stop():
                    faults[Status.CRASHED].append(f"server exited with {code} on stop")
            except (Exited, Hung) as fault:
                faults[Status.CRASHED].append(str(fault))
        ticks = metrics.ticks(log.read_text(encoding="utf-8").splitlines())
        write_csv(directory / "ticks.csv.gz", Tick._fields, ticks)
        write_csv(directory / "samples.csv.gz", Sample._fields, samples)
        if not faults[Status.CRASHED]:
            summaries["phases"] = {measured: summarise(ticks, samples, begin, end)}
            if events.exists():
                flies = self.scenario.path is not None
                summaries["bots"], bot_faults = fleet.summary(
                    events, self.parameters["players"], flies, self.machine.limits
                )
                for status, reasons in bot_faults.items():
                    faults[status] += reasons
            if self.scenario.mob:
                expected = summaries["bots"]["flying"] * self.parameters["mobs_per_player"]
                if summaries["mobs"]["placed"] != expected:
                    faults[Status.INVALID].append(f"placed {summaries['mobs']['placed']} of {expected} mobs")
        record = {
            **header,
            "run": {"id": run.id, "block": run.block},
            "arm": asdict(run.arm),
            "parameters": self.parameters,
            "status": judge(faults),
            "reasons": {status: reasons for status, reasons in faults.items() if reasons},
            **summaries,
        }
        (directory / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        if record["status"] is Status.PASSED:
            shutil.rmtree(work)
        return record

    def run(self) -> Counter[Status]:
        """Every run of a plan in a freshly drawn order into a new session directory; returns their statuses' counts."""
        name = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{self.experiment.name}-{self.scenario.name}"
        results = RESULTS.absolute() / name
        results.mkdir(parents=True)
        seed = random.getrandbits(ORDER_SEED_BITS)
        header = {"schema": SCHEMA, **self.provenance(), "order_seed": seed}
        statuses: defaultdict[str, Counter[Status]] = defaultdict(Counter)
        for run in plan(self.experiment.arms, self.experiment.repeats, seed):
            record = self.execute(run, results / run.id, WORK.absolute() / name / run.id, header)
            print(f"{run.id}: {record['status']} {json.dumps(record['reasons'])} {json.dumps(record.get('phases'))}")
            statuses[run.arm.name][record["status"]] += 1
        for arm, counts in statuses.items():
            print(f"{arm}: {', '.join(f'{count} {status}' for status, count in counts.items())}")
        return sum(statuses.values(), Counter())
