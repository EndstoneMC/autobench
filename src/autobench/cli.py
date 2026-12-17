"""The `autobench` command."""

import argparse
import json
import socket
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

from autobench import metrics
from autobench.bot import fleet
from autobench.model import Experiment, FlightPath, Machine, Scenario, Server, load_all
from autobench.resolve import lock, read_lock, write_lock
from autobench.sampler import Sample, Thread, sample, threads
from autobench.servers import PLATFORM, READY_LINE, READY_TIMEOUT, Console, download_name, install

LOCK_FILE = Path("autobench.lock")
CACHE = Path("cache")
RUNS = Path("runs")
SERVER_PORT = 19132
# Sockets the bots leave in TIME_WAIT hold the server port for 60 s on Linux.
PORT_FREE_TIMEOUT = 120
PORT_POLL_SECONDS = 1
THREADS_SHOWN = 5
# The level ticks within seconds of the ready line and the probe prints its ticks each second.
PROBE_TIMEOUT = 15


def summary(server: Server, samples: Sequence[Sample], log: Path) -> str:
    """Tick timing and CPU cost over the sampled window."""
    window = metrics.within(metrics.ticks(log.read_text(encoding="utf-8").splitlines()), samples[0].ms, samples[-1].ms)
    periods = metrics.periods(window)
    ends = [samples[0].ms, samples[-1].ms]
    [process] = metrics.cost(ends, [samples[0].process, samples[-1].process], window)
    lines = [
        f"{len(window)} ticks in {(samples[-1].ms - samples[0].ms) / 1000:.1f} s",
        f"TPS p5 {metrics.percentile(metrics.tps(window), 5):.0f}",
        f"MSPT p50 {metrics.percentile(periods, 50):.0f} p99 {metrics.percentile(periods, 99):.0f} max {max(periods)}",
        f"process {process:.2f} ms/tick",
        f"process {(samples[-1].process - samples[0].process) * 1000 / len(samples[1:]):.1f} ms/s",
    ]
    if server.tick_thread:
        [thread] = metrics.cost(ends, [samples[0].thread, samples[-1].thread], window)
        lines.append(f"{server.tick_thread} {thread:.2f} ms/tick")
    return ", ".join(lines)


def hold(
    server: Server, command: Sequence[str], directory: Path, seconds: int
) -> tuple[list[Sample], dict[Thread, float]]:
    """Run the server idle for `seconds`, then stop it; returns its CPU samples and CPU seconds per thread."""
    with Console(command, directory / "server", directory / "server.log") as console:
        console.wait_for(READY_LINE, READY_TIMEOUT)
        console.wait("the first tick", lambda line: bool(metrics.ticks([line])), PROBE_TIMEOUT)
        root = psutil.Process(console.process.pid)
        before = threads(root)
        samples = sample(root, server.tick_thread, seconds)
        after = threads(root)
        end = samples[-1].ms
        console.wait(
            f"tick at {end} ms", lambda line: any(tick.ms >= end for tick in metrics.ticks([line])), PROBE_TIMEOUT
        )
        if code := console.stop():
            raise SystemExit(f"{server.name} exited with {code}")
    return samples, {thread: after[thread] - before.get(thread, 0) for thread in after}


def hold_idle(experiment: Experiment, servers: Mapping[str, Server]) -> None:
    """Hold each arm's server idle for the experiment's first duration and print its tick timing and cost."""
    parameters = {name: levels[0] for name, levels in asdict(experiment.parameters).items()}
    packages = read_lock(LOCK_FILE)
    session = RUNS.absolute() / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    for arm in experiment.arms:
        server = servers[arm.server]
        directory = session / arm.name
        command = install(arm, server, parameters, packages, CACHE, directory)
        samples, spent = hold(server, command, directory, int(parameters["duration"]))
        print(f"{arm.name}: {summary(server, samples, directory / 'server.log')}")
        busiest = sorted(spent, key=spent.__getitem__, reverse=True)[:THREADS_SHOWN]
        print(f"{arm.name} threads: " + ", ".join(f"{t.name} {spent[t] * 1000:.0f} ms" for t in busiest))


def wait_until_free(port: int) -> None:
    """Wait until a server can bind `port` over TCP and UDP again."""
    deadline = time.monotonic() + PORT_FREE_TIMEOUT
    while not all(bindable(kind, port) for kind in (socket.SOCK_STREAM, socket.SOCK_DGRAM)):
        if time.monotonic() > deadline:
            raise TimeoutError(f"port {port} still in use after {PORT_FREE_TIMEOUT} s")
        time.sleep(PORT_POLL_SECONDS)


def bindable(kind: socket.SocketKind, port: int) -> bool:
    with socket.socket(socket.AF_INET, kind) as s:
        try:
            s.bind(("", port))
        except OSError:
            return False
    return True


def fly(
    server: Server,
    command: Sequence[str],
    directory: Path,
    parameters: Mapping[str, Any],
    path: FlightPath,
    machine: Machine,
) -> list[Path]:
    """Fly every player along `path` for the duration, placing each at the path's height, then stop the server."""
    wait_until_free(SERVER_PORT)
    with Console(command, directory / "server", directory / "server.log") as console:
        console.wait_for(READY_LINE, READY_TIMEOUT)
        events = fleet.fly(
            f"{fleet.outbound_address()}:{SERVER_PORT}",
            parameters["players"],
            machine,
            server,
            parameters["seed"],
            parameters["view_distance"],
            path,
            parameters["duration"],
            directory,
            lambda bot: console.send(f"execute as b{bot} at @s run tp @s ~ {path.y} ~"),
        )
        if code := console.stop():
            raise SystemExit(f"{server.name} exited with {code}")
    return events


def fly_arms(experiment: Experiment, scenario: Scenario, machine: Machine, servers: Mapping[str, Server]) -> None:
    """Fly the scenario's path with the most players and the first other levels on each arm; print the summaries."""
    parameters = {name: levels[0] for name, levels in asdict(experiment.parameters).items()}
    parameters["players"] = max(experiment.parameters.players)
    [path] = [phase.path for phase in scenario.phases if phase.path]
    packages = read_lock(LOCK_FILE)
    session = RUNS.absolute() / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    for arm in experiment.arms:
        server = servers[arm.server]
        directory = session / arm.name
        command = install(arm, server, parameters, packages, CACHE, directory)
        events = fly(server, command, directory, parameters, path, machine)
        print(f"{arm.name}: {json.dumps(fleet.summary(events))}")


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
    elif args.command == "idle":
        hold_idle(experiment, servers)
    else:
        scenario = load_all(Scenario.load, Path("scenarios"))[args.scenario]
        machine = load_all(Machine.load, Path("machines"))[args.machine]
        fly_arms(experiment, scenario, machine, servers)
