"""Seeded loops at constant height, and a flying player's motion as the server simulates it per input."""

import math
import random
from collections.abc import Iterable
from dataclasses import dataclass
from typing import NamedTuple, Self

import bedrock_protocol as bp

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


@dataclass(frozen=True)
class Body:
    """A flying player's eye position and horizontal velocity, in blocks and blocks per tick."""

    x: float
    y: float
    z: float
    vx: float = 0.0
    vz: float = 0.0

    @classmethod
    def at(cls, pos: bp.Vec3, delta: bp.Vec3) -> Self:
        """The body the server reports by its position and its velocity after friction."""
        return cls(pos.x, pos.y, pos.z, delta.x, delta.z)

    def steer(self, x: float, z: float) -> tuple[float, float]:
        """The horizontal acceleration that reaches (x, z) at the next step, capped at full input."""
        ax, az = x - self.x - self.vx, z - self.z - self.vz
        scale = min(1.0, FLY_ACCELERATION / (math.hypot(ax, az) or 1.0))
        return ax * scale, az * scale

    def step(self, ax: float, az: float) -> Self:
        """One tick: accelerate, move, then lose speed to air friction."""
        vx, vz = self.vx + ax, self.vz + az
        return type(self)(self.x + vx, self.y, self.z + vz, vx * AIR_FRICTION, vz * AIR_FRICTION)


class Sent(NamedTuple):
    """One input as sent: its tick, its acceleration and the body it claims."""

    tick: int
    ax: float
    az: float
    body: Body


def replay(body: Body, inputs: Iterable[Sent]) -> list[Sent]:
    """`inputs` stepped again from `body`."""
    replayed = []
    for sent in inputs:
        body = body.step(sent.ax, sent.az)
        replayed.append(sent._replace(body=body))
    return replayed


def yaw(dx: float, dz: float) -> float:
    """The Minecraft yaw in degrees of a step: 0 faces +z, 90 faces -x."""
    return math.degrees(math.atan2(-dx, dz))


def look(pitch: float, yaw: float) -> tuple[float, float, float]:
    """The unit vector a player at `pitch` and `yaw`, in degrees, looks along."""
    p, y = math.radians(pitch), math.radians(yaw)
    return -math.sin(y) * math.cos(p), -math.sin(p), math.cos(y) * math.cos(p)
