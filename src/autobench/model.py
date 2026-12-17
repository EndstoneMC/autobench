"""Scenarios, experiments, machines and servers, loaded from TOML."""

import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from enum import StrEnum
from pathlib import Path
from typing import Any, Self


class Platform(StrEnum):
    LINUX = "linux"
    WINDOWS = "windows"


class Until(StrEnum):
    JOINED = "joined"
    VIEWS_READY = "views-ready"
    DURATION = "duration"


class Layout(StrEnum):
    SPREAD = "spread"
    CLUSTER = "cluster"


class PathKind(StrEnum):
    LOOP = "loop"
    LINE = "line"
    HOVER = "hover"


def snake(table: Mapping[str, Any]) -> dict[str, Any]:
    """`table` with its kebab-case keys as field names."""
    return {key.replace("-", "_"): value for key, value in table.items()}


def read(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return snake(tomllib.load(f))


def load_all[T](load: Callable[[Path], T], directory: Path) -> dict[str, T]:
    """Every `*.toml` in `directory`, keyed by file stem."""
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    return {path.stem: load(path) for path in sorted(directory.glob("*.toml"))}


@dataclass(frozen=True)
class FlightPath:
    """A flight path at height `y`: `speed` in blocks per second, `radius` of a loop in blocks."""

    kind: PathKind
    y: float
    speed: float = 0.0
    radius: float = 0.0


@dataclass(frozen=True)
class Phase:
    name: str
    until: Until
    timeout: float | None = None
    measure: bool = False
    path: FlightPath | None = None

    @classmethod
    def load(cls, table: Mapping[str, Any]) -> Self:
        fields = snake(table) | {"until": Until(table["until"])}
        if path := fields.get("path"):
            fields["path"] = FlightPath(**snake(path) | {"kind": PathKind(path["kind"])})
        return cls(**fields)


@dataclass(frozen=True)
class Scenario:
    """What the players do."""

    name: str
    question: str
    metrics: tuple[str, ...]
    phases: tuple[Phase, ...]

    @classmethod
    def load(cls, path: Path) -> Self:
        fields = read(path)
        fields["metrics"] = tuple(fields["metrics"])
        fields["phases"] = tuple(map(Phase.load, fields["phases"]))
        return cls(name=path.stem, **fields)


@dataclass(frozen=True)
class Parameters:
    """The levels of each parameter an experiment runs."""

    players: tuple[int, ...]
    layout: tuple[Layout, ...]
    view_distance: tuple[int, ...]
    mobs_per_player: tuple[int, ...]
    duration: tuple[float, ...]
    seed: tuple[int, ...]


PARAMETERS = {parameter.name for parameter in fields(Parameters)}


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
    parameters: Parameters
    repeats: int
    order_seed: int

    @classmethod
    def load(cls, path: Path) -> Self:
        fields = read(path)
        fields["scenarios"] = tuple(fields["scenarios"])
        fields["arms"] = tuple(Arm(name=name, **snake(arm)) for name, arm in fields["arms"].items())
        levels = {name: tuple(values) for name, values in snake(fields["parameters"]).items()}
        fields["parameters"] = Parameters(**levels | {"layout": tuple(map(Layout, levels["layout"]))})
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
    platform: Platform
    server_cpus: int
    bot_cpus: int
    bots_per_worker: int
    limits: Limits

    @classmethod
    def load(cls, path: Path) -> Self:
        fields = read(path)
        fields["platform"] = Platform(fields["platform"])
        fields["limits"] = Limits(**snake(fields["limits"]))
        return cls(name=path.stem, **fields)


type Files = Mapping[str, Mapping[str, Any]]


def merge(base: Mapping[str, Any], top: Mapping[str, Any]) -> dict[str, Any]:
    """`top` over `base`, recursively where both hold a table."""
    merged = dict(base)
    for key, value in top.items():
        both = isinstance(value, Mapping) and isinstance(base.get(key), Mapping)
        merged[key] = merge(base[key], value) if both else value
    return merged


@dataclass(frozen=True)
class Server:
    """How to install, configure and launch a server.

    `settings` maps parameters to the server's own keys, by file; `config` holds its fixed keys, by file.
    `tick-thread` names the thread that runs the server's ticks; `join-concurrency` caps the joins in flight from
    one address.
    """

    name: str
    source: str
    tick_thread: str | None = None
    join_concurrency: int | None = None
    settings: Files = field(default_factory=dict)
    config: Files = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> Self:
        fields = read(path)
        fields["settings"] = {name: snake(keys) for name, keys in fields.get("settings", {}).items()}
        for keys in fields["settings"].values():
            if unknown := keys.keys() - PARAMETERS:
                raise ValueError(f"{path.name}: unknown parameters {sorted(unknown)}")
        if base := fields.pop("base", None):
            inherited = cls.load(path.with_stem(base))
            fields["settings"] = merge(inherited.settings, fields["settings"])
            fields["config"] = merge(inherited.config, fields.get("config", {}))
            fields.setdefault("tick_thread", inherited.tick_thread)
        return cls(name=path.stem, **fields)
