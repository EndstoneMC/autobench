"""The `autobench` command."""

import argparse
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from autobench.model import Experiment, Server, load_all
from autobench.resolve import lock, read_lock, write_lock
from autobench.servers import PLATFORM, boot, download_name, install

LOCK_FILE = Path("autobench.lock")


def boot_arms(experiment: Experiment, cache: Path, runs: Path) -> None:
    """Boot each arm's server at the first level of every parameter, wait until it accepts players and stop it."""
    servers = load_all(Server.load, Path("servers"))
    parameters = {name.replace("_", "-"): levels[0] for name, levels in asdict(experiment.parameters).items()}
    packages = read_lock(LOCK_FILE)
    session = runs.absolute() / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    for arm in experiment.arms:
        directory = session / arm.name
        command = install(arm, servers[arm.server], parameters, packages, cache, directory)
        code = boot(command, directory)
        print(f"{arm.name}: exit code {code}")
        if code:
            raise SystemExit(code)


def main() -> None:
    parser = argparse.ArgumentParser(prog="autobench")
    commands = parser.add_subparsers(dest="command", required=True)
    resolve = commands.add_parser("resolve", help=f"lock the latest versions an experiment runs in {LOCK_FILE}")
    resolve.add_argument("experiment")
    boot = commands.add_parser("boot", help="boot and stop the server of each arm of an experiment")
    boot.add_argument("experiment")
    boot.add_argument("--cache", type=Path, default=Path("cache"), help="server downloads, by file name")
    boot.add_argument("--runs", type=Path, default=Path("runs"))
    commands.add_parser("downloads", help=f"the file names of this platform's server downloads in {LOCK_FILE}")
    args = parser.parse_args()
    if args.command == "downloads":
        print(" ".join(sorted({download_name(p) for p in read_lock(LOCK_FILE) if p.platform == PLATFORM})))
        return
    experiment = load_all(Experiment.load, Path("experiments"))[args.experiment]
    if args.command == "resolve":
        write_lock(lock(experiment, load_all(Server.load, Path("servers"))), LOCK_FILE)
    else:
        boot_arms(experiment, args.cache, args.runs)
