"""The `autobench` command."""

import argparse
import signal
import traceback
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from autobench.model import EXPERIMENTS, MACHINES, SCENARIOS, SERVERS, Experiment, Machine, Scenario, Server, load_all
from autobench.resolve import lock, read_lock, write_lock
from autobench.runner import Session
from autobench.servers import download_name
from autobench.status import Status

LOCK_FILE = Path("autobench.lock")
# Faults of the code under test; an invalid run is reported but says nothing about the code.
RED = {Status.FAILED, Status.CRASHED}
HARNESS_ERROR = 2


def main() -> None:
    """Exit 1 when a run failed or crashed and 2 on an error of the harness itself; stop on SIGTERM as on Ctrl+C."""
    signal.signal(signal.SIGTERM, lambda *_: signal.raise_signal(signal.SIGINT))
    try:
        command()
    except Exception:
        traceback.print_exc()
        raise SystemExit(HARNESS_ERROR) from None


def command() -> None:
    parser = argparse.ArgumentParser(prog="autobench")
    commands = parser.add_subparsers(dest="command", required=True)
    resolve = commands.add_parser("resolve", help=f"lock the latest versions an experiment runs in {LOCK_FILE}")
    resolve.add_argument("experiment")
    resolve.add_argument("--machine", required=True)
    run = commands.add_parser("run", help="run a session of an experiment's arms in each of its scenarios")
    run.add_argument("experiment")
    run.add_argument("--machine", required=True)
    commands.add_parser("downloads", help=f"the file names of the server downloads in {LOCK_FILE}")
    args = parser.parse_args()
    if args.command == "downloads":
        print(" ".join(sorted({download_name(p) for p in read_lock(LOCK_FILE) if p.url and p.url.endswith(".zip")})))
        return
    experiment = load_all(Experiment.load, EXPERIMENTS)[args.experiment]
    servers = load_all(Server.load, SERVERS)
    machine = load_all(Machine.load, MACHINES)[args.machine]
    if args.command == "resolve":
        if (most := max(experiment.parameters.players)) > machine.max_players:
            raise SystemExit(f"{most} players is over {machine.name}'s max-players {machine.max_players}")
        write_lock(lock(experiment, servers), LOCK_FILE)
        return
    scenarios = load_all(Scenario.load, SCENARIOS)
    packages = read_lock(LOCK_FILE)
    parameters = {name: levels[0] for name, levels in asdict(experiment.parameters).items()}
    parameters["players"] = max(experiment.parameters.players)
    statuses = Counter[Status]()
    for name in experiment.scenarios:
        statuses += Session(experiment, scenarios[name], machine, servers, packages, parameters).run()
    if red := sum(statuses[status] for status in RED):
        raise SystemExit(f"{red} runs failed or crashed")
