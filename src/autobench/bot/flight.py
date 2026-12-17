"""Seeded flight paths at constant height, as offsets from where the flight starts."""

import math
import random
from dataclasses import dataclass
from typing import Self

from autobench.model import FlightPath, PathKind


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
        match self.path.kind:
            case PathKind.LOOP:
                r = self.path.radius
                angle = self.heading + self.turn * self.path.speed / r * t
                return r * (math.cos(angle) - math.cos(self.heading)), r * (math.sin(angle) - math.sin(self.heading))
            case PathKind.LINE:
                distance = self.path.speed * t
                return distance * math.cos(self.heading), distance * math.sin(self.heading)
            case PathKind.HOVER:
                return 0.0, 0.0


def yaw(dx: float, dz: float) -> float:
    """The Minecraft yaw in degrees of a step: 0 faces +z, 90 faces -x."""
    return math.degrees(math.atan2(-dx, dz))
