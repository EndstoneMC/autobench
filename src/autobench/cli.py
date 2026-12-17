"""The `autobench` command."""

import argparse
from dataclasses import asdict
from pathlib import Path

from autobench.model import Experiment, Machine, Scenario, Server, load_all
from autobench.resolve import lock, read_lock, write_lock
from autobench.runner import Session, provenance
from autobench.servers import download_name
from autobench.status import Status

LOCK_FILE = Path("autobench.lock")
EXPERIMENTS = Path("experiments")
SCENARIOS = Path("scenarios")
MACHINES = Path("machines")
SERVERS = Path("servers")
# Faults of the code under test; an invalid run is reported but says nothing about the code.
RED = {Status.FAILED, Status.CRASHED}


def main() -> None:
    parser = argparse.ArgumentParser(prog="autobench")
    commands = parser.add_subparsers(dest="command", required=True)
    resolve = commands.add_parser("resolve", help=f"lock the latest versions an experiment runs in {LOCK_FILE}")
    resolve.add_argument("experiment")
    resolve.add_argument("--machine", required=True)
    run = commands.add_parser("run", help="run a session of an experiment's arms in a scenario")
    run.add_argument("experiment")
    run.add_argument("scenario")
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
    scenario = load_all(Scenario.load, SCENARIOS)[args.scenario]
    packages = read_lock(LOCK_FILE)
    # The most players and the first level of every other parameter.
    parameters = {name: levels[0] for name, levels in asdict(experiment.parameters).items()}
    parameters["players"] = max(experiment.parameters.players)
    files = (
        EXPERIMENTS / f"{args.experiment}.toml",
        SCENARIOS / f"{args.scenario}.toml",
        MACHINES / f"{args.machine}.toml",
    )
    session = Session(experiment, scenario, machine, servers, packages, parameters, provenance(*files, packages))
    if red := [status for status in session.run() if status in RED]:
        raise SystemExit(f"{len(red)} runs failed or crashed")
