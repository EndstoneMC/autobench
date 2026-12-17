"""Scenarios, experiments, machines and server kinds, loaded from TOML."""

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, Self

type Value = str | int | float | bool


def snake(table: Mapping[str, Any]) -> dict[str, Any]:
    """`table` with its kebab-case keys as field names."""
    return {key.replace("-", "_"): value for key, value in table.items()}


def read(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return snake(tomllib.load(f))


class Loadable(Protocol):
    @classmethod
    def load(cls, path: Path) -> Self: ...


def load_all[T: Loadable](cls: type[T], directory: Path) -> dict[str, T]:
    """Every `*.toml` in `directory`, keyed by file stem."""
    return {path.stem: cls.load(path) for path in sorted(directory.glob("*.toml"))}


@dataclass(frozen=True)
class FlightPath:
    kind: Literal["loop", "line", "tour"]
    speed: float
    radius: float | None = None


@dataclass(frozen=True)
class Phase:
    name: str
    seconds: float | None = None
    until: Literal["joined", "views-ready"] | None = None
    timeout: float | None = None
    players: int | None = None
    measure: bool = False
    path: FlightPath | None = None

    def __post_init__(self) -> None:
        if (self.seconds is None) == (self.until is None):
            raise ValueError(f"phase {self.name!r} needs exactly one of seconds and until")

    @classmethod
    def parse(cls, table: Mapping[str, Any]) -> Self:
        fields = snake(table)
        if "path" in fields:
            fields["path"] = FlightPath(**fields["path"])
        return cls(**fields)


@dataclass(frozen=True)
class Layout:
    kind: Literal["spread", "cluster"]
    y: int
    spacing: int = 0


@dataclass(frozen=True)
class Scenario:
    name: str
    question: str
    metrics: tuple[str, ...]
    seed: int
    players: int
    phases: tuple[Phase, ...]
    server: Mapping[str, Value] = field(default_factory=dict)
    layout: Layout | None = None

    @classmethod
    def load(cls, path: Path) -> Self:
        fields = read(path)
        fields["metrics"] = tuple(fields["metrics"])
        fields["phases"] = tuple(Phase.parse(phase) for phase in fields["phases"])
        if "layout" in fields:
            fields["layout"] = Layout(**fields["layout"])
        return cls(name=path.stem, **fields)


@dataclass(frozen=True)
class Arm:
    name: str
    server: str
    pinned_by: str | None = None


@dataclass(frozen=True)
class Experiment:
    name: str
    question: str
    scenarios: tuple[str, ...]
    arms: tuple[Arm, ...]
    blocks: int
    order_seed: int
    factors: Mapping[str, tuple[Value, ...]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> Self:
        fields = read(path)
        fields["scenarios"] = tuple(fields["scenarios"])
        fields["arms"] = tuple(Arm(name=name, **snake(arm)) for name, arm in fields["arms"].items())
        fields["factors"] = {name: tuple(levels) for name, levels in fields.get("factors", {}).items()}
        return cls(name=path.stem, **fields)


@dataclass(frozen=True)
class Limits:
    bot_cpu_share: float
    loop_lag_p99_ms: float
    foreign_load_cores: float
    steal_share: float
    mhz_tolerance: float


@dataclass(frozen=True)
class Machine:
    name: str
    platform: Literal["linux", "windows"]
    server_cores: int
    bot_cores: int
    limits: Limits

    @classmethod
    def load(cls, path: Path) -> Self:
        fields = read(path)
        fields["limits"] = Limits(**snake(fields["limits"]))
        return cls(name=path.stem, **fields)


@dataclass(frozen=True)
class ServerKind:
    name: str
    source: str
    config: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls(name=path.stem, **read(path))
