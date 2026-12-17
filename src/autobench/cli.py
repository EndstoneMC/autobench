"""The `autobench` command."""

import argparse
import json
import socket
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

from autobench import metrics
from autobench.bot import fleet
from autobench.model import Arm, Experiment, Machine, Scenario, Server, Until, load_all
from autobench.resolve import lock, read_lock, write_lock
from autobench.sampler import Sample, Thread, named, sample, threads
from autobench.servers import PLATFORM, READY_LINE, READY_TIMEOUT, Console, download_name, install

LOCK_FILE = Path("autobench.lock")
CACHE = Path("cache")
RUNS = Path("runs")
SERVER_PORT = 19132
LOOPBACK = "127.0.0.1"
# Sockets the bots leave in TIME_WAIT hold the server port for 60 s on Linux.
PORT_FREE_TIMEOUT = 120
PORT_POLL_SECONDS = 1
THREADS_SHOWN = 5
# The level ticks within seconds of the ready line and the probe prints its ticks each second.
PROBE_TIMEOUT = 15
# Blocks from the path's height within which a player counts as placed on it.
PATH_BAND = 1


def summary(server: Server, start: Sample, end: Sample, log: Path) -> str:
    """Tick timing and CPU cost over the window between two samples."""
    window = metrics.within(metrics.ticks(log.read_text(encoding="utf-8").splitlines()), start.ms, end.ms)
    periods = metrics.periods(window)
    lines = [
        f"{len(window)} ticks in {(end.ms - start.ms) / 1000:.1f} s",
        f"TPS p5 {metrics.percentile(metrics.tps(window), 5):.1f}",
        f"MSPT p50 {metrics.percentile(periods, 50):.0f} p99 {metrics.percentile(periods, 99):.0f} max {max(periods)}",
        f"process {metrics.cost(start.process, end.process, window):.2f} ms/tick",
    ]
    if server.tick_thread:
        lines.append(f"{server.tick_thread} {metrics.cost(start.thread, end.thread, window):.2f} ms/tick")
    return ", ".join(lines)


def start(console: Console) -> int:
    """Wait for the server's ready line, then its first probed tick; returns the milliseconds between them."""
    console.wait_for(READY_LINE, READY_TIMEOUT)
    ready = time.time_ns() // 1_000_000
    line = console.wait("the first tick", lambda line: bool(metrics.ticks([line])), PROBE_TIMEOUT)
    return metrics.ticks([line])[0].ms - ready


def run_arms[T](
    experiment: Experiment,
    servers: Mapping[str, Server],
    parameters: Mapping[str, Any],
    run: Callable[[Server, Path, Console], T],
) -> list[tuple[Arm, Path, T]]:
    """Install each arm's server, start it, `run` it and stop it, in turn; returns each arm's directory and result."""
    packages = read_lock(LOCK_FILE)
    session = RUNS.absolute() / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    results = []
    for arm in experiment.arms:
        server = servers[arm.server]
        directory = session / arm.name
        command = install(arm, server, parameters, packages, CACHE, directory)
        wait_until_free(SERVER_PORT)
        with Console(command, directory / "server", directory / "server.log") as console:
            print(f"{arm.name}: first tick {start(console)} ms after the ready line")
            results.append((arm, directory, run(server, directory, console)))
            if code := console.stop():
                raise SystemExit(f"{server.name} exited with {code}")
    return results


def first_levels(experiment: Experiment) -> dict[str, Any]:
    return {name: levels[0] for name, levels in asdict(experiment.parameters).items()}


def hold(server: Server, console: Console, seconds: int) -> tuple[Sample, Sample, dict[Thread, float]]:
    """Hold the server idle for `seconds`; returns its CPU at both ends and CPU seconds per thread."""
    root = psutil.Process(console.process.pid)
    before = threads(root)
    thread = named(root, server.tick_thread)
    start = sample(root, thread)
    time.sleep(seconds)
    end = sample(root, thread)
    after = threads(root)
    console.wait(
        f"tick at {end.ms} ms", lambda line: any(tick.ms >= end.ms for tick in metrics.ticks([line])), PROBE_TIMEOUT
    )
    return start, end, {thread: after[thread] - before.get(thread, 0) for thread in after}


def hold_idle(experiment: Experiment, servers: Mapping[str, Server]) -> None:
    """Hold each arm's server idle for the experiment's first duration and print its tick timing and cost."""
    parameters = first_levels(experiment)
    seconds = int(parameters["duration"])
    for arm, directory, (start, end, spent) in run_arms(
        experiment, servers, parameters, lambda server, _, console: hold(server, console, seconds)
    ):
        print(f"{arm.name}: {summary(servers[arm.server], start, end, directory / 'server.log')}")
        busiest = sorted(spent, key=spent.__getitem__, reverse=True)[:THREADS_SHOWN]
        print(f"{arm.name} threads: " + ", ".join(f"{t.name} {spent[t] * 1000:.0f} ms" for t in busiest))


def wait_until_free(port: int) -> None:
    """Wait until a server can bind `port` over TCP again."""
    deadline = time.monotonic() + PORT_FREE_TIMEOUT
    while not bindable(port):
        if time.monotonic() > deadline:
            raise TimeoutError(f"port {port} still in use after {PORT_FREE_TIMEOUT} s")
        time.sleep(PORT_POLL_SECONDS)


def bindable(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("", port))
        except OSError:
            return False
    return True


def fly_arms(experiment: Experiment, scenario: Scenario, machine: Machine, servers: Mapping[str, Server]) -> None:
    """Fly the scenario's path with the most players and the first other levels on each arm; print the summaries."""
    parameters = first_levels(experiment) | {"players": max(experiment.parameters.players)}
    [path] = [phase.path for phase in scenario.phases if phase.path]
    [join] = [phase for phase in scenario.phases if phase.until is Until.JOINED]

    def fly(server: Server, directory: Path, console: Console) -> Path:
        """Fly every player along `path` for the duration, placing each at the path's height."""
        events = directory / "bots.jsonl"
        lift = f"execute as @a at @s unless entity @s[y={path.y - PATH_BAND},dy={2 * PATH_BAND}] run tp @s ~ {path.y} ~"
        below = False

        def place(line: str) -> None:
            """Once a probe second shows a player off the path's height, lift every such player in one command."""
            nonlocal below
            if seen := metrics.position(line):
                below |= abs(seen.y - path.y) > PATH_BAND
            elif below and metrics.ticks([line]):
                console.send(lift)
                below = False

        console.watch = place
        fleet.fly(
            f"{LOOPBACK}:{SERVER_PORT}",
            parameters["players"],
            parameters["seed"],
            parameters["view_distance"],
            path,
            parameters["duration"],
            join.timeout,
            events,
        )
        console.watch = None
        return events

    failures = []
    for arm, _, events in run_arms(experiment, servers, parameters, fly):
        result, broken = fleet.summary(events, parameters["players"], machine.limits)
        print(f"{arm.name}: {json.dumps(result)}")
        failures += [f"{arm.name}: {reason}" for reason in broken]
    if failures:
        raise SystemExit("\n".join(failures))


def main() -> None:
    parser = argparse.ArgumentParser(prog="autobench")
    commands = parser.add_subparsers(dest="command", required=True)
    resolve = commands.add_parser("resolve", help=f"lock the latest versions an experiment runs in {LOCK_FILE}")
    resolve.add_argument("experiment")
    idle = commands.add_parser("idle", help="hold the server of each arm of an experiment idle and print its ticks")
    idle.add_argument("experiment")
    fly_parser = commands.add_parser("fly", help="fly every player of an experiment along a scenario's path")
    fly_parser.add_argument("experiment")
    fly_parser.add_argument("scenario")
    fly_parser.add_argument("--machine", required=True)
    commands.add_parser("downloads", help=f"the file names of this platform's server downloads in {LOCK_FILE}")
    args = parser.parse_args()
    if args.command == "downloads":
        print(" ".join(sorted({download_name(p) for p in read_lock(LOCK_FILE) if p.platform == PLATFORM})))
        return
    experiment = load_all(Experiment.load, Path("experiments"))[args.experiment]
    servers = load_all(Server.load, Path("servers"))
    if args.command == "resolve":
        write_lock(lock(experiment, servers), LOCK_FILE)
        return
    if args.command == "idle":
        hold_idle(experiment, servers)
    else:
        machine = load_all(Machine.load, Path("machines"))[args.machine]
        fly_arms(experiment, load_all(Scenario.load, Path("scenarios"))[args.scenario], machine, servers)
