"""Seeded loops at constant height, and a flying player's motion as the server simulates it per input."""

import math
import random
from dataclasses import dataclass
from typing import Self

from autobench.model import FlightPath

# A flying player's acceleration per tick at full input: the fly speed ability times the client's input scale.
FLY_ACCELERATION = 0.05 * 0.98
AIR_FRICTION = 0.91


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


@dataclass
class Body:
    """A flying player's horizontal position and velocity, in blocks and blocks per tick."""

    x: float
    z: float
    vx: float = 0.0
    vz: float = 0.0

    def steer(self, x: float, z: float) -> tuple[float, float]:
        """The acceleration that reaches (x, z) at the next step, capped at full input."""
        ax, az = x - self.x - self.vx, z - self.z - self.vz
        scale = min(1.0, FLY_ACCELERATION / (math.hypot(ax, az) or 1.0))
        return ax * scale, az * scale

    def step(self, ax: float, az: float) -> None:
        """One tick: accelerate, move, then lose speed to air friction."""
        self.vx += ax
        self.vz += az
        self.x += self.vx
        self.z += self.vz
        self.vx *= AIR_FRICTION
        self.vz *= AIR_FRICTION


def yaw(dx: float, dz: float) -> float:
    """The Minecraft yaw in degrees of a step: 0 faces +z, 90 faces -x."""
    return math.degrees(math.atan2(-dx, dz))


def look(pitch: float, yaw: float) -> tuple[float, float, float]:
    """The unit vector a player at `pitch` and `yaw`, in degrees, looks along."""
    p, y = math.radians(pitch), math.radians(yaw)
    return -math.sin(y) * math.cos(p), -math.sin(p), math.cos(y) * math.cos(p)
