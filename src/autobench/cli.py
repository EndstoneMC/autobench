"""The `autobench` command."""

import argparse
from pathlib import Path

from autobench.model import ServerKind, load_all
from autobench.resolve import LIBRARIES, resolve


def print_resolved() -> None:
    sources = {name: kind.source for name, kind in load_all(ServerKind, Path("servers")).items()} | LIBRARIES
    rows = []
    for name, spec in sources.items():
        release = resolve(spec)
        rows.append((name, release.version))
        rows += [(f"{name}/{pin}", pinned.version) for pin, pinned in release.pins.items()]
    width = max(len(name) for name, _ in rows)
    for name, version in rows:
        print(f"{name:<{width}}  {version}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="autobench")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("resolve", help="print the latest version of every server kind and library")
    args = parser.parse_args()
    match args.command:
        case "resolve":
            print_resolved()
