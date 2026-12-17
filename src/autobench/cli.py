"""The `autobench` command."""

import argparse
import json
import math
import os
import signal
import traceback
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from autobench.compare import markdown, report
from autobench.model import EXPERIMENTS, MACHINES, SCENARIOS, SERVERS, Experiment, Machine, Scenario, Server, load_all
from autobench.plan import cell_seconds, summary
from autobench.resolve import lock, read_lock, write_lock
from autobench.runner import RESULTS, WORK, Session, cpu
from autobench.servers import download_name
from autobench.status import SERVER_FAULTS, Status
from autobench.world import build, pregen_world

LOCK_FILE = Path("autobench.lock")
HARNESS_ERROR = 2


def main() -> None:
    """Exit 1 when a run failed or crashed and 2 on an error of the harness itself; stop on SIGTERM as on Ctrl+C."""
    signal.signal(signal.SIGTERM, lambda *_: signal.raise_signal(signal.SIGINT))
    try:
        command()
    except Exception:
        traceback.print_exc()
        raise SystemExit(HARNESS_ERROR) from None


def cell(scenarios: Sequence[Scenario], name: str | None) -> list[Scenario]:
    """The scenarios a cell runs: the one named, else all."""
    return [{scenario.name: scenario for scenario in scenarios}[name]] if name else list(scenarios)


def command() -> None:
    parser = argparse.ArgumentParser(prog="autobench")
    commands = parser.add_subparsers(dest="command", required=True)
    resolve = commands.add_parser("resolve", help=f"lock the latest versions an experiment runs in {LOCK_FILE}")
    resolve.add_argument("experiment")
    resolve.add_argument("--machine", required=True)
    run = commands.add_parser("run", help="run a session of an experiment's arms in each of its scenarios")
    run.add_argument("experiment")
    run.add_argument("--machine", required=True)
    run.add_argument("--scenario", help="run this scenario only")
    plan = commands.add_parser(
        "plan",
        help="the repeats an experiment's gates need and the longest its job can run",
    )
    plan.add_argument("experiment")
    plan.add_argument("--machine", required=True)
    plan.add_argument("--scenario", help="plan a cell of this scenario only")
    compare = commands.add_parser("compare", help="compare a run's sessions with their experiment's gates")
    compare.add_argument("sessions", nargs="+", type=Path)
    model = commands.add_parser("cpu", help="print this runner's CPU model and fail unless it is the machine's")
    model.add_argument("--machine", required=True)
    listed = commands.add_parser("scenarios", help="an experiment's scenarios as a JSON array")
    listed.add_argument("experiment")
    commands.add_parser("downloads", help=f"the file names of the server downloads in {LOCK_FILE}")
    world = commands.add_parser("world", help="the cache key of an experiment's pregenerated world, if it has one")
    world.add_argument("experiment")
    args = parser.parse_args()
    if args.command == "compare":
        result = report(args.sessions)
        text = markdown(result)
        path = RESULTS / result["experiment"]["name"]
        path.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        path.with_suffix(".md").write_text(text, encoding="utf-8")
        print(text)
        if not result["passed"]:
            raise SystemExit("a gate failed")
        return
    if args.command == "cpu":
        print(found := cpu())
        if found != (wanted := load_all(Machine.load, MACHINES)[args.machine].cpu):
            raise SystemExit(f"not {wanted}")
        return
    if args.command == "downloads":
        print(" ".join(sorted({download_name(p) for p in read_lock(LOCK_FILE) if p.url and p.url.endswith(".zip")})))
        return
    experiment = load_all(Experiment.load, EXPERIMENTS)[args.experiment]
    if args.command == "scenarios":
        print(json.dumps(experiment.scenarios))
        return
    servers = load_all(Server.load, SERVERS)
    if args.command == "resolve":
        machine = load_all(Machine.load, MACHINES)[args.machine]
        if (most := max(experiment.parameters.players)) > machine.max_players:
            raise ValueError(f"{most} players is over {machine.name}'s max-players {machine.max_players}")
        write_lock(lock(experiment, servers), LOCK_FILE)
        return
    known = load_all(Scenario.load, SCENARIOS)
    scenarios = [known[name] for name in experiment.scenarios]
    parameters = {name: levels[0] for name, levels in asdict(experiment.parameters).items()}
    parameters["players"] = max(experiment.parameters.players)
    if args.command == "plan":
        machine = load_all(Machine.load, MACHINES)[args.machine]
        planned = cell(scenarios, args.scenario)
        lines, faults = summary(experiment, planned, machine, parameters)
        print("\n".join(lines))
        if output := os.environ.get("GITHUB_OUTPUT"):
            with open(output, "a", encoding="utf-8") as f:
                f.write(f"minutes={math.ceil(cell_seconds(experiment, planned, machine, parameters) / 60)}\n")
                f.write(f"profile={str(any(arm.profile for arm in experiment.arms)).lower()}\n")
        if faults:
            raise SystemExit("; ".join(faults))
        return
    packages = read_lock(LOCK_FILE)
    pregen = [scenario for scenario in scenarios if scenario.pregen]
    pregenerated = pregen_world(experiment, pregen, packages, parameters) if pregen else None
    if args.command == "world":
        print(pregenerated.key if pregenerated else "")
        return
    machine = load_all(Machine.load, MACHINES)[args.machine]
    if pregenerated and not pregenerated.directory.exists():
        build(pregenerated, servers, parameters, WORK.absolute() / f"pregen-{pregenerated.key}")
    statuses = Counter[Status]()
    for scenario in cell(scenarios, args.scenario):
        world = pregenerated if scenario.pregen else None
        statuses += Session(experiment, scenario, machine, servers, packages, parameters, world).run()
    if red := sum(statuses[status] for status in SERVER_FAULTS):
        raise SystemExit(f"{red} runs failed or crashed")
