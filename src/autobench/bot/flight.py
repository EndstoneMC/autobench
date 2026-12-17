"""Seeded loops at constant height, and the look of a player moving along one."""

import math
import random
from dataclasses import dataclass
from typing import Self

from autobench.model import FlightPath


@dataclass(frozen=True)
class Flight:
    path: FlightPath
    seed: int
    heading: float
    turn: int

    @classmethod
    def seeded(cls, path: FlightPath, seed: int) -> Self:
        """The path with a heading and turning direction drawn from `seed`."""
        rng = random.Random(seed)
        return cls(path, seed, rng.uniform(0, math.tau), rng.choice((-1, 1)))

    def around(self, count: int) -> list[tuple[int, int]]:
        """`count` block (x, z) offsets from the start, uniform over the loop's disc, drawn from the seed."""
        rng = random.Random(f"around {self.seed}")
        r = self.path.radius
        cx, cz = -r * math.cos(self.heading), -r * math.sin(self.heading)
        offsets = []
        for _ in range(count):
            distance, angle = r * math.sqrt(rng.random()), rng.uniform(0, math.tau)
            offsets.append((round(cx + distance * math.cos(angle)), round(cz + distance * math.sin(angle))))
        return offsets

    def offset(self, t: float) -> tuple[float, float]:
        """The (x, z) offset from the start after `t` seconds."""
        r = self.path.radius
        angle = self.heading + self.turn * self.path.speed / r * t
        return r * (math.cos(angle) - math.cos(self.heading)), r * (math.sin(angle) - math.sin(self.heading))


def yaw(dx: float, dz: float) -> float:
    """The Minecraft yaw in degrees of a step: 0 faces +z, 90 faces -x."""
    return math.degrees(math.atan2(-dx, dz))


def look(pitch: float, yaw: float) -> tuple[float, float, float]:
    """The unit vector a player at `pitch` and `yaw`, in degrees, looks along."""
    p, y = math.radians(pitch), math.radians(yaw)
    return -math.sin(y) * math.cos(p), -math.sin(p), math.cos(y) * math.cos(p)
