"""The pregenerated world: its cache key and its build by the pack."""

import hashlib
import json
import math
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from autobench.bot.view import CHUNK_BLOCKS
from autobench.model import SERVERS, Arm, Experiment, Scenario, Server, merge
from autobench.resolve import VANILLA, Package, sha256, tree_digest
from autobench.servers import CACHE, PACK, READY_LINE, READY_TIMEOUT, Console, install, level, locked

WORLDS = Path("worlds")
PREGEN_EVENT = "autobench:pregen"
MARGIN_CHUNKS = 1
PREGEN_LINE = "autobench pregen "
PREGEN_DONE = "autobench pregen done"
# A ticking area loads tens of chunks a second.
PREGEN_CHUNK_SECONDS = 1
# The build loads its whole chunk set as one ticking area.
ONE_AREA = {"server.properties": {"transient-ticking-area-max-chunks": "unlimited"}}


@dataclass(frozen=True)
class World:
    """Every chunk within `radius` of chunk (0, 0) of a world from `seed`, built by `build` with the pack."""

    build: Package
    seed: int
    radius: int

    @property
    def key(self) -> str:
        identity = {
            "build": self.build.version,
            "server": sha256(SERVERS / f"{VANILLA}.toml"),
            "procedure": sha256(Path(__file__)),
            "pack": tree_digest(PACK),
            "seed": self.seed,
            "radius": self.radius,
        }
        return hashlib.sha256(json.dumps(identity).encode()).hexdigest()

    @property
    def directory(self) -> Path:
        return WORLDS / self.key

    @property
    def level(self) -> Path:
        return self.directory / "world"

    @property
    def sha256(self) -> str:
        """The sha256 of the world's files when it was built."""
        return (self.directory / "sha256").read_text(encoding="utf-8")


def plan(
    experiment: Experiment, scenarios: Sequence[Scenario], lock: Sequence[Package], parameters: Mapping[str, Any]
) -> World:
    """The world the lock's vanilla BDS builds for the scenarios: each bot's view over its whole loop, at the widest
    view distance, and a margin."""
    loop = max((math.ceil(2 * s.path.radius / CHUNK_BLOCKS) for s in scenarios if s.path), default=0)
    radius = max(experiment.parameters.view_distance) + loop + MARGIN_CHUNKS
    return World(locked(lock, VANILLA), parameters["seed"], radius)


def build(world: World, servers: Mapping[str, Server], parameters: Mapping[str, Any], work: Path) -> None:
    """Build the world on vanilla BDS by the pack's pregen event and record it under the world's key."""
    partial = world.directory.with_suffix(".partial")
    for stale in (work, partial):
        shutil.rmtree(stale, ignore_errors=True)
    server = replace(servers[VANILLA], config=merge(servers[VANILLA].config, ONE_AREA))
    command = install(Arm(world.build.name, VANILLA), server, parameters, [world.build], CACHE, work)
    with Console(command, work / "server", work / "server.log") as console:
        console.wait_for(READY_LINE, READY_TIMEOUT)
        console.send(f"scriptevent {PREGEN_EVENT} {json.dumps({'radius': world.radius})}")
        timeout = PREGEN_CHUNK_SECONDS * (2 * world.radius + 1) ** 2
        if PREGEN_DONE not in (line := console.wait("the pregen", lambda line: PREGEN_LINE in line, timeout)):
            raise RuntimeError(line)
        print(line)
        if code := console.stop():
            raise RuntimeError(f"the pregen server exited with {code}")
    shutil.copytree(level(work / "server"), partial / "world")
    (partial / "sha256").write_text(tree_digest(partial / "world"), encoding="utf-8")
    partial.replace(world.directory)
    shutil.rmtree(work)
