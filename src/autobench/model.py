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


# Ten times the slowest load on ci: BDS and Endstone, 20 players, view distance 6.
LOAD_TIMEOUT = 120


@dataclass(frozen=True)
class Phase:
    """A phase of a run, ending at `until`; a phase that loads fails after `timeout` seconds."""

    name: str
    until: Until
    timeout: float = LOAD_TIMEOUT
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

    def lists(self, metric: str) -> bool:
        """Whether `metric` is one of the scenario's metrics or under one."""
        return any(metric == listed or metric.startswith(f"{listed}.") for listed in self.metrics)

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


# A server file maps these to its own keys; `port` and `port_v6` are a run's own server port.
PARAMETERS = {parameter.name for parameter in fields(Parameters)} | {"port", "port_v6"}


@dataclass(frozen=True)
class Arm:
    """A server to compare; `source` replaces the server file's own; `profile` is how many seconds its tick thread is
    profiled after the measured window."""

    name: str
    server: str
    pinned_by: str | None = None
    source: str | None = None
    profile: float | None = None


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
        arms = {arm.name for arm in fields["arms"]}
        if fields["baseline"] not in arms:
            raise ValueError(f"{path.name}: the baseline {fields['baseline']} is not an arm")
        if fields["gates"] and fields["repeats"] < 2:
            raise ValueError(f"{path.name}: a gate's interval needs 2 repeats or more")
        for gate in fields["gates"]:
            scenario = path.parents[1] / SCENARIOS / f"{gate.scenario}.toml"
            known = gate.scenario in fields["scenarios"] and Scenario.load(scenario).lists(gate.metric)
            if not known or gate.arm not in arms - {fields["baseline"]}:
                raise ValueError(f"{path.name}: {gate} names no arm, scenario or metric of the experiment")
        levels = {name: tuple(values) for name, values in snake(fields["parameters"]).items()}
        fields["parameters"] = Parameters(**levels | {"layout": tuple(map(Layout, levels["layout"]))})
        return cls(name=path.stem, **fields)


@dataclass(frozen=True)
class Limits:
    bot_cpu_share: float
    loop_lag_p99_ms: float


@dataclass(frozen=True)
class Machine:
    """A runner class of one CPU model: its players, run limits, job limit, longest run by scenario and pilot sds."""

    name: str
    cpu: str
    max_players: int
    limits: Limits
    job_limit: float
    longest_run: Mapping[str, float]
    pilot: Mapping[str, Mapping[str, float]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> Self:
        fields = read(path)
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
