"""Scenarios, experiments, machines and servers, loaded from TOML."""

import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from enum import StrEnum
from pathlib import Path
from typing import Any, Self

EXPERIMENTS = Path("experiments")
SCENARIOS = Path("scenarios")
MACHINES = Path("machines")
SERVERS = Path("servers")


class Until(StrEnum):
    VIEWS_READY = "views-ready"
    DURATION = "duration"


class Layout(StrEnum):
    CLUSTER = "cluster"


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
    """A loop: `speed` in blocks per second, `radius` in blocks."""

    speed: float
    radius: float


@dataclass(frozen=True)
class Join:
    """How bots join: each within `timeout` seconds, placed at height `y`, `rate` per second or all at once."""

    timeout: float
    y: float
    rate: float | None = None


@dataclass(frozen=True)
class Phase:
    name: str
    until: Until
    timeout: float | None = None
    measure: bool = False

    @classmethod
    def load(cls, table: Mapping[str, Any]) -> Self:
        return cls(**snake(table) | {"until": Until(table["until"])})


@dataclass(frozen=True)
class Scenario:
    """What the players do: how they join, the path they fly, the phases measured, the world and its mobs."""

    name: str
    question: str
    metrics: tuple[str, ...]
    phases: tuple[Phase, ...]
    join: Join | None = None
    path: FlightPath | None = None
    pregen: bool = False
    mob: str | None = None
    gamerules: Mapping[str, bool | int] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> Self:
        fields = read(path)
        fields["metrics"] = tuple(fields["metrics"])
        fields["phases"] = tuple(map(Phase.load, fields["phases"]))
        if join := fields.get("join"):
            fields["join"] = Join(**join)
        if flight := fields.get("path"):
            fields["path"] = FlightPath(**flight)
        return cls(name=path.stem, **fields)

    def held(self, duration: float) -> float:
        """The seconds the scenario holds after loading: `duration` if a phase lasts it, else none."""
        return duration if any(phase.until is Until.DURATION for phase in self.phases) else 0

    @property
    def loading(self) -> Phase:
        """The phase that ends once every view is ready."""
        [load] = [phase for phase in self.phases if phase.until is Until.VIEWS_READY]
        return load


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
class Gate:
    """Passes when the interval of `arm`'s ratio to the baseline in a scenario's metric lies within its bounds."""

    scenario: str
    metric: str
    arm: str
    at_least: float | None = None
    at_most: float | None = None


@dataclass(frozen=True)
class Experiment:
    """The arms run in each scenario, `repeats` blocks each, compared with `baseline` and judged by `gates`."""

    name: str
    question: str
    scenarios: tuple[str, ...]
    arms: tuple[Arm, ...]
    baseline: str
    parameters: Parameters
    repeats: int
    gates: tuple[Gate, ...] = ()

    @classmethod
    def load(cls, path: Path) -> Self:
        fields = read(path)
        fields["scenarios"] = tuple(fields["scenarios"])
        fields["arms"] = tuple(Arm(name=name, **snake(arm)) for name, arm in fields["arms"].items())
        fields["gates"] = tuple(Gate(**snake(gate)) for gate in fields.get("gates", ()))
        levels = {name: tuple(values) for name, values in snake(fields["parameters"]).items()}
        fields["parameters"] = Parameters(**levels | {"layout": tuple(map(Layout, levels["layout"]))})
        return cls(name=path.stem, **fields)


@dataclass(frozen=True)
class Limits:
    bot_cpu_share: float
    loop_lag_p99_ms: float


@dataclass(frozen=True)
class Overhead:
    """Seconds measured on a machine, at most: a job's setup before its first run, the pregenerated world's build,
    and a run's install and start to its first tick, by server."""

    job: float
    world: float
    run: Mapping[str, float]


@dataclass(frozen=True)
class Spread:
    """The standard deviation of per-block log ratios, with its degrees of freedom."""

    sd: float
    df: int


@dataclass(frozen=True)
class Machine:
    """A runner class: the most players its bot process carries, the limits that judge a run, the longest a job may
    run, in seconds, its measured overhead, and pilot spreads by scenario and metric."""

    name: str
    max_players: int
    limits: Limits
    job_limit: float
    overhead: Overhead
    pilot: Mapping[str, Mapping[str, Spread]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> Self:
        fields = read(path)
        fields["limits"] = Limits(**snake(fields["limits"]))
        fields["overhead"] = Overhead(**fields["overhead"])
        pilot = fields.get("pilot", {})
        fields["pilot"] = {name: {m: Spread(**s) for m, s in metrics.items()} for name, metrics in pilot.items()}
        return cls(name=path.stem, **fields)


type Files = Mapping[str, Mapping[str, Any]]


def merge(base: Mapping[str, Any], top: Mapping[str, Any]) -> dict[str, Any]:
    """`top` over `base`, recursively where both hold a table."""
    merged = dict(base)
    for key, value in top.items():
        both = isinstance(value, Mapping) and isinstance(base.get(key), Mapping)
        merged[key] = merge(base[key], value) if both else value
    return merged


def read_based(path: Path) -> dict[str, Any]:
    """A file's fields over those of its `base` file."""
    fields = read(path)
    if base := fields.get("base"):
        return merge(read_based(path.with_stem(base)), fields)
    return fields


@dataclass(frozen=True)
class Server:
    """How to install, configure and launch a server.

    `settings` maps parameters to the server's own keys, by file; `config` holds its fixed keys, by file.
    `tick-thread` names the thread that runs the server's ticks; `base` names the server file this one is over.
    """

    name: str
    source: str
    base: str | None = None
    tick_thread: str | None = None
    settings: Files = field(default_factory=dict)
    config: Files = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> Self:
        fields = read_based(path)
        fields["settings"] = {name: snake(keys) for name, keys in fields.get("settings", {}).items()}
        for keys in fields["settings"].values():
            if unknown := keys.keys() - PARAMETERS:
                raise ValueError(f"{path.name}: unknown parameters {sorted(unknown)}")
        return cls(name=path.stem, **fields)
