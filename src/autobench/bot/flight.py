"""Seeded loops at constant height, and the look of a player moving along one."""

import math
import random
from dataclasses import dataclass
from typing import Self

from autobench.model import FlightPath


@dataclass(frozen=True)
class Flight:
    path: FlightPath
    heading: float
    turn: int

    @classmethod
    def seeded(cls, path: FlightPath, seed: int) -> Self:
        """The path with a heading and turning direction drawn from `seed`."""
        rng = random.Random(seed)
        return cls(path, rng.uniform(0, math.tau), rng.choice((-1, 1)))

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
