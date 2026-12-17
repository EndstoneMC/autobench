"""The `autobench` command."""

import argparse
from pathlib import Path

from autobench.model import Experiment, Server, load_all
from autobench.resolve import lock, write_lock

LOCK_FILE = Path("autobench.lock")


def main() -> None:
    parser = argparse.ArgumentParser(prog="autobench")
    commands = parser.add_subparsers(dest="command", required=True)
    resolve = commands.add_parser("resolve", help=f"lock the latest versions an experiment runs in {LOCK_FILE}")
    resolve.add_argument("experiment")
    args = parser.parse_args()
    experiment = load_all(Experiment.load, Path("experiments"))[args.experiment]
    write_lock(lock(experiment, load_all(Server.load, Path("servers"))), LOCK_FILE)
