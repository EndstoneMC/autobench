"""Sessions: a warm-up run, then blocks of every arm in a seeded order, each run judged into its own directory."""

import csv
import gzip
import json
import os
import platform
import random
import re
import shutil
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import psutil

from autobench import metrics, profiler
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
from autobench.resolve import Package, checkout, entry, runtime, sha256, symbols, tree_digest
from autobench.sampler import MS_PER_S, NS_PER_MS, Sample, Sampler, named
from autobench.servers import (
    CACHE,
    PACK,
    READY_LINE,
    READY_TIMEOUT,
    Console,
    Exited,
    Hung,
    free_port,
    install,
)
from autobench.status import SERVER_FAULTS, Faults, Status, judge
from autobench.world import World

RESULTS = Path("results")
WORK = Path("work")
SCHEMA = 1
LOOPBACK = "127.0.0.1"
# The level ticks within seconds of the ready line and the probe prints its ticks each second.
PROBE_TIMEOUT = 15
TPS_PERCENTILE = 5
PERIOD_PERCENTILES = (50, 95, 99)
ORDER_SEED_BITS = 32


@dataclass(frozen=True)
class Run:
    id: str
    arm: Arm
    block: int | None


def schedule(arms: Sequence[Arm], blocks: int, seed: int) -> list[Run]:
    """A warm-up run outside any block, then `blocks` blocks of every arm once, in orders drawn from `seed`."""
    rng = random.Random(seed)
    order = [(None, rng.choice(arms))]
    order += [(block, arm) for block in range(1, blocks + 1) for arm in rng.sample(arms, len(arms))]
    return [Run(f"{index:02}-{arm.name}", arm, block) for index, (block, arm) in enumerate(order)]


def start(console: Console) -> None:
    """Wait for the server's ready line, then its first probed tick."""
    console.wait_for(READY_LINE, READY_TIMEOUT)
    console.wait("the first tick", lambda line: bool(metrics.ticks([line])), PROBE_TIMEOUT)


def act(
    target: str,
    scenario: Scenario,
    parameters: Mapping[str, Any],
    events: Path,
    mark: Callable[[], int],
    surface: Mapping[tuple[int, int], int],
    after: Callable[[], None] | None,
) -> tuple[int, dict[Until, int]]:
    """Join the players if the scenario has any, else hold idle, then run `after` under the same load; returns the
    `mark` of its start and phases' ends."""
    start = mark()
    seconds = scenario.held(parameters["duration"])
    if scenario.join:
        ready, end = fleet.fly(target, parameters, scenario, seconds, events, mark, surface, after)
        return start, {Until.VIEWS_READY: ready, Until.DURATION: end}
    time.sleep(seconds)
    end = mark()
    if after:
        after()
    return start, {Until.DURATION: end}


def window(phases: Sequence[Phase], start: int, ends: Mapping[Until, int]) -> tuple[str, int, int]:
    """The measured phase's name and span in ms: from the end of the phase before it, or `start`, to its own end."""
    [index] = [index for index, phase in enumerate(phases) if phase.measure]
    begin = ends[phases[index - 1].until] if index else start
    return phases[index].name, begin, ends[phases[index].until]


def summarise(ticks: Sequence[Tick], samples: Sequence[Sample], start: int, end: int) -> dict[str, Any]:
    """Tick timing, server cost and peak memory between the readings at `start` and `end` ms."""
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


def cpu() -> str:
    """This machine's CPU model."""
    return re.search(r"^model name\s*: (.*)$", Path("/proc/cpuinfo").read_text(), re.MULTILINE)[1]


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
        """The config, server, pack and world files by their hashes, the host, and the versions of all that runs."""
        servers = {name for arm in self.experiment.arms for name in lineage(self.servers[arm.server], self.servers)}
        return {
            "experiment": digest(EXPERIMENTS, self.experiment.name),
            "scenario": digest(SCENARIOS, self.scenario.name),
            "machine": digest(MACHINES, self.machine.name)
            | {"cpu": cpu(), "cores": os.cpu_count(), "kernel": platform.release()},
            "servers": [digest(SERVERS, name) for name in sorted(servers)],
            "pack": {"name": PACK.name, "sha256": tree_digest(PACK)},
            "world": self.world and {"key": self.world.key, "sha256": self.world.sha256},
            "autobench": checkout(),
            "lock": list(map(entry, self.lock)),
            "runtime": list(map(entry, runtime())),
        }

    def execute(self, run: Run, directory: Path, work: Path, header: Mapping[str, Any]) -> dict[str, Any]:
        """Install, start, load and stop the run's server in `work`; judge the run and record it after `header`, with
        its wall seconds."""
        began = time.monotonic()
        directory.mkdir()
        server = self.servers[run.arm.server]
        events = directory / "bots.jsonl.gz"
        faults: Faults = defaultdict(list)
        if self.world and (files := tree_digest(self.world.files)) != (built := self.world.sha256):
            faults[Status.INVALID].append(f"pregenerated world files {files}, built {built}")
        surface = self.world.surface() if self.world else {}
        port = free_port()
        world = self.world and self.world.level
        command = install(run.arm, server, self.parameters, self.lock, CACHE, work, port, world)
        samples: list[Sample] = []
        log = directory / "server.log"
        perf = work / "perf.data"
        with Console(command, work / "server", log) as console:
            try:
                start(console)
                root = psutil.Process(console.process.pid)
                cpu: dict[int, float] = {}
                thread = named(root, server.tick_thread)
                with Sampler(root, thread, samples) as sampler:

                    def mark() -> int:
                        ms = sampler.mark().ms
                        cpu[ms] = time.process_time()
                        return ms

                    after = partial(profiler.record, thread.id, run.arm.profile, perf) if run.arm.profile else None
                    ends = act(f"{LOOPBACK}:{port}", self.scenario, self.parameters, events, mark, surface, after)
                samples.sort()
                measured, begin, end = window(self.scenario.phases, *ends)
                acted = time.time_ns() // NS_PER_MS
                console.wait(
                    f"tick at {acted} ms", lambda line: any(t.ms >= acted for t in metrics.ticks([line])), PROBE_TIMEOUT
                )
                if code := console.stop():
                    faults[Status.CRASHED].append(f"server exited with {code} on stop")
            except (Exited, Hung) as fault:
                faults[Status.CRASHED].append(str(fault))
        ticks = metrics.ticks(log.read_text(encoding="utf-8").splitlines())
        write_csv(directory / "ticks.csv.gz", Tick._fields, ticks)
        write_csv(directory / "samples.csv.gz", Sample._fields, samples)
        summaries = {}
        if not faults[Status.CRASHED]:
            summaries["phases"] = {measured: summarise(ticks, samples, begin, end)}
            if events.exists():
                flies = self.scenario.path is not None
                mobs = self.parameters["mobs_per_player"] if self.scenario.mob else 0
                span = (begin / MS_PER_S, end / MS_PER_S)
                [until] = [phase.until for phase in self.scenario.phases if phase.measure]
                share = (cpu[end] - cpu[begin]) / (span[1] - span[0])
                summaries["bots"], bot_faults = fleet.summary(
                    events, self.parameters["players"], flies, mobs, self.machine.limits, span, until, share
                )
                for status, reasons in bot_faults.items():
                    faults[status] += reasons
                if f"{measured}.view-ready" in self.scenario.metrics:
                    summaries["phases"][measured]["view-ready"] = fleet.view_ready(events, span[0])
            if run.arm.profile:
                package = next((p for p in self.lock if p.name == symbols(run.arm.name)), None)
                table = profiler.symbols(package.url, package.hashes["sha256"]) if package else {}
                summaries["profile"] = profiler.summarise(perf, ticks, table)
        record = {
            **header,
            "run": {"id": run.id, "block": run.block, "port": port},
            "arm": asdict(run.arm),
            "parameters": self.parameters,
            "seconds": time.monotonic() - began,
            "status": judge(faults),
            "reasons": {status: reasons for status, reasons in faults.items() if reasons},
            **summaries,
        }
        (directory / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        if record["status"] is Status.PASSED:
            shutil.rmtree(work)
        return record

    def run(self) -> Counter[Status]:
        """Every run in a freshly drawn schedule, into a new session directory, up to the first failed or crashed one,
        which already fails every gate on its arm; returns their statuses' counts."""
        name = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{self.experiment.name}-{self.scenario.name}"
        results = RESULTS.absolute() / name
        results.mkdir(parents=True)
        seed = random.getrandbits(ORDER_SEED_BITS)
        header = {"schema": SCHEMA, **self.provenance(), "order_seed": seed}
        statuses: defaultdict[str, Counter[Status]] = defaultdict(Counter)
        for run in schedule(self.experiment.arms, self.experiment.repeats, seed):
            record = self.execute(run, results / run.id, WORK.absolute() / name / run.id, header)
            print(f"{run.id}: {record['status']} {json.dumps(record['reasons'])} {json.dumps(record.get('phases'))}")
            statuses[run.arm.name][record["status"]] += 1
            if record["status"] in SERVER_FAULTS:
                break
        for arm, counts in statuses.items():
            print(f"{arm}: {', '.join(f'{count} {status}' for status, count in counts.items())}")
        return sum(statuses.values(), Counter())
