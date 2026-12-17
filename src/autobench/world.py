"""The pregenerated world: its chunk set, cache key and build by the pack."""

import hashlib
import json
import math
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from autobench.bot.view import CHUNK_BLOCKS, ChunkPos, disc
from autobench.model import Arm, Experiment, Scenario, Server
from autobench.resolve import HOSTED_BDS, Package, hosted_bds, tree_digest
from autobench.servers import CACHE, PACK, READY_LINE, READY_TIMEOUT, Console, install, level, locked

WORLDS = Path("worlds")
VANILLA = "bds"
PREGEN_EVENT = "autobench:pregen"
PREGEN_LINE = "autobench pregen "
PREGEN_DONE = "autobench pregen done"
# A ticking area loads tens of chunks a second.
PREGEN_CHUNK_SECONDS = 1


@dataclass(frozen=True)
class World:
    """Every chunk within `radius` of chunk (0, 0) of a world from `seed`, built by `build` with the pack."""

    build: Package
    seed: int
    radius: int

    @property
    def chunks(self) -> list[ChunkPos]:
        """The chunk set as offsets from chunk (0, 0)."""
        return sorted(disc((0, 0), self.radius))

    @property
    def key(self) -> str:
        identity = {"build": self.build.version, "pack": tree_digest(PACK), "seed": self.seed, "chunks": self.chunks}
        return hashlib.sha256(json.dumps(identity).encode()).hexdigest()

    @property
    def directory(self) -> Path:
        return WORLDS / self.key

    @property
    def level(self) -> Path:
        return self.directory / "world"

    def built(self) -> dict[str, Any]:
        """The build's record: the sha256 of its files, chunk count and build time."""
        return json.loads((self.directory / "pregen.json").read_text(encoding="utf-8"))


def plan(
    experiment: Experiment, scenarios: Sequence[Scenario], lock: Sequence[Package], parameters: Mapping[str, Any]
) -> World:
    """The world that serves the scenarios: each bot's view over its whole loop, at the widest view distance."""
    names = {hosted_bds(arm.name) if arm.server in HOSTED_BDS else arm.name for arm in experiment.arms}
    builds = [locked(lock, name) for name in sorted(names)]
    [build] = {build.version: build for build in builds}.values()
    loop = max((math.ceil(2 * s.path.radius / CHUNK_BLOCKS) for s in scenarios if s.path), default=0)
    return World(build, parameters["seed"], max(experiment.parameters.view_distance) + loop)


def build(world: World, servers: Mapping[str, Server], parameters: Mapping[str, Any], work: Path) -> None:
    """Build the world on vanilla BDS by the pack's pregen event and record it under the world's key."""
    began = time.time()
    partial = world.directory.with_suffix(".partial")
    for stale in (work, partial):
        shutil.rmtree(stale, ignore_errors=True)
    command = install(Arm(world.build.name, VANILLA), servers[VANILLA], parameters, [world.build], CACHE, work)
    with Console(command, work / "server", work / "server.log") as console:
        console.wait_for(READY_LINE, READY_TIMEOUT)
        console.send(f"scriptevent {PREGEN_EVENT} {json.dumps({'radius': world.radius})}")
        timeout = PREGEN_CHUNK_SECONDS * (2 * world.radius + 1) ** 2
        if PREGEN_DONE not in (line := console.wait("the pregen", lambda line: PREGEN_LINE in line, timeout)):
            raise RuntimeError(line)
        if code := console.stop():
            raise RuntimeError(f"the pregen server exited with {code}")
    shutil.copytree(level(work / "server"), partial / "world")
    record = {
        "sha256": tree_digest(partial / "world"),
        "chunks": len(world.chunks),
        "seconds": round(time.time() - began),
    }
    (partial / "pregen.json").write_text(json.dumps(record) + "\n", encoding="utf-8")
    partial.replace(world.directory)
    shutil.rmtree(work)
