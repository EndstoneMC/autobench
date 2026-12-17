"""The pregenerated world: its chunk set, cache key, build by the pack and terrain digest."""

import hashlib
import json
import math
import random
import re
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
DIGEST_SAMPLES = 16
DIGEST = re.compile(r"autobench digest ((?:[0-9a-f]{8} ?)+)$")
DIGEST_EVENT = "autobench:digest"
PREGEN_EVENT = "autobench:pregen"
# Reading the samples takes a few seconds; generating a world of a few hundred chunks takes about a minute.
DIGEST_TIMEOUT = 60
PREGEN_TIMEOUT = 1800


@dataclass(frozen=True)
class World:
    """Every chunk within `radius` of the spawn chunk of a world from `seed`, built by `build` with the pack."""

    build: Package
    seed: int
    radius: int

    @property
    def chunks(self) -> list[ChunkPos]:
        """The chunk set as offsets from the spawn chunk."""
        return sorted(disc((0, 0), self.radius))

    @property
    def key(self) -> str:
        identity = {"build": self.build.version, "pack": tree_digest(PACK), "seed": self.seed, "chunks": self.chunks}
        return hashlib.sha256(json.dumps(identity).encode()).hexdigest()

    @property
    def directory(self) -> Path:
        return WORLDS / self.key

    @property
    def samples(self) -> list[ChunkPos]:
        """The chunks the terrain digest reads, drawn from the set by the seed."""
        return random.Random(self.seed).sample(self.chunks, DIGEST_SAMPLES)

    def built(self) -> dict[str, Any]:
        """The build's record: its terrain digest, chunk count and build time."""
        return json.loads((self.directory / "pregen.json").read_text(encoding="utf-8"))


def plan(
    experiment: Experiment, scenarios: Sequence[Scenario], lock: Sequence[Package], parameters: Mapping[str, Any]
) -> World:
    """The world that serves the scenarios: each bot's view over its whole loop, at the most players and view."""
    names = {hosted_bds(arm.name) if arm.server in HOSTED_BDS else arm.name for arm in experiment.arms}
    builds = [locked(lock, name) for name in sorted(names)]
    [build] = {build.version: build for build in builds}.values()
    loop = max((math.ceil(2 * s.path.radius / CHUNK_BLOCKS) for s in scenarios if s.path), default=0)
    return World(build, parameters["seed"], max(experiment.parameters.view_distance) + loop)


def terrain(console: Console, world: World, event: str = DIGEST_EVENT, timeout: float = DIGEST_TIMEOUT) -> str:
    """The digest the server's pack reads from the world's sample chunks."""
    console.send(f"scriptevent {event} {json.dumps({'radius': world.radius, 'samples': world.samples})}")
    line = console.wait("the terrain digest", lambda line: bool(DIGEST.search(line.rstrip())), timeout)
    return DIGEST.search(line.rstrip())[1]


def build(world: World, servers: Mapping[str, Server], parameters: Mapping[str, Any], work: Path) -> None:
    """Build the world on vanilla BDS by the pack's pregen event and record it under the world's key."""
    began = time.time()
    command = install(Arm(world.build.name, VANILLA), servers[VANILLA], parameters, [world.build], CACHE, work)
    with Console(command, work / "server", work / "server.log") as console:
        console.wait_for(READY_LINE, READY_TIMEOUT)
        digest = terrain(console, world, PREGEN_EVENT, PREGEN_TIMEOUT)
        if code := console.stop():
            raise RuntimeError(f"the pregen server exited with {code}")
    partial = world.directory.with_suffix(".partial")
    shutil.copytree(level(work / "server"), partial / "world")
    record = {"digest": digest, "chunks": len(world.chunks), "seconds": round(time.time() - began)}
    (partial / "pregen.json").write_text(json.dumps(record) + "\n", encoding="utf-8")
    partial.replace(world.directory)
    shutil.rmtree(work)
