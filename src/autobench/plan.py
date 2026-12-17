"""Repeats from the t distribution, and the longest a CI cell can run."""

import math
from collections.abc import Mapping, Sequence
from datetime import timedelta
from typing import Any

from scipy import stats

from autobench.bot.fleet import PING_TIMEOUT
from autobench.model import Experiment, Gate, Machine, Scenario
from autobench.profiler import PROFILE_SECONDS
from autobench.runner import PROBE_TIMEOUT
from autobench.servers import READY_TIMEOUT, STOP_TIMEOUT

LEVEL = 0.95
POWER = 0.8


def power(gate: Gate, sd: float, n: int) -> float:
    """A lower bound on the chance that n blocks at a true ratio of 1 put the t interval within the gate's bounds:
    one minus the chance of missing each bound, each exact from the noncentral t."""
    if (gate.at_least or 0) >= 1 or (gate.at_most or math.inf) <= 1:
        raise ValueError(f"{gate}: a plan at a true ratio of 1 needs at-least under 1 and at-most over 1")
    bounds = [bound for bound in (gate.at_least, gate.at_most) if bound is not None]
    critical = stats.t.ppf((1 + LEVEL) / 2, n - 1)
    return 1 - sum(stats.nct.cdf(critical, n - 1, abs(math.log(bound)) * math.sqrt(n) / sd) for bound in bounds)


def repeats(gate: Gate, sd: float, gates: int) -> int:
    """The fewest blocks for which every one of `gates` gates passes at a true ratio of 1 with POWER, at least."""
    n = 2
    while power(gate, sd, n) < 1 - (1 - POWER) / gates:
        n += 1
    return n


def timeouts_seconds(scenario: Scenario, parameters: Mapping[str, Any]) -> float:
    """The longest a run of the scenario can take with every wait at its timeout."""
    seconds = READY_TIMEOUT + PROBE_TIMEOUT + scenario.held(parameters["duration"])
    seconds += PROBE_TIMEOUT + STOP_TIMEOUT
    if join := scenario.join:
        spacing = (parameters["players"] - 1) / join.rate if join.rate else 0
        seconds += PING_TIMEOUT + spacing + join.timeout + scenario.loading.timeout
    return seconds


def session_seconds(
    experiment: Experiment, scenario: Scenario, machine: Machine, parameters: Mapping[str, Any]
) -> float:
    """The longest a session can take: it stops at its first failed or crashed run, so every run but one takes at
    most the machine's longest run of the scenario, and that one waits out every timeout; each profiled run adds its
    window and the profile's processing."""
    runs = 1 + experiment.repeats * len(experiment.arms)
    profiles = [arm.profile + PROFILE_SECONDS for arm in experiment.arms if arm.profile]
    seconds = (runs - 1) * machine.longest_run[scenario.name] + timeouts_seconds(scenario, parameters)
    return seconds + experiment.repeats * sum(profiles) + max(profiles, default=0)


def cell_seconds(
    experiment: Experiment, scenarios: Sequence[Scenario], machine: Machine, parameters: Mapping[str, Any]
) -> float:
    """The longest a cell of the scenarios' sessions can take."""
    return sum(session_seconds(experiment, scenario, machine, parameters) for scenario in scenarios)


def clock(seconds: float) -> str:
    return str(timedelta(seconds=round(seconds)))


def summary(
    experiment: Experiment,
    scenarios: Sequence[Scenario],
    machine: Machine,
    parameters: Mapping[str, Any],
) -> tuple[list[str], list[str]]:
    """The plan's lines, and why it is rejected if it is: each gate's pilot sd with the repeats it needs, then each
    session's and the cell's longest wall time."""
    lines, faults = [], []
    for gate in experiment.gates:
        key = gate.scenario, gate.metric, gate.arm
        sd = machine.pilot[gate.scenario][gate.metric]
        n = repeats(gate, sd, len(experiment.gates))
        lines.append(f"{' '.join(key)}: pilot sd {sd:.4f}, {n} repeats")
        if n > experiment.repeats:
            faults.append(f"{' '.join(key)} needs {n} repeats, the experiment runs {experiment.repeats}")
    for scenario in scenarios:
        lines.append(f"{scenario.name}: at most {clock(session_seconds(experiment, scenario, machine, parameters))}")
    cell = cell_seconds(experiment, scenarios, machine, parameters)
    lines.append(f"cell: at most {clock(cell)} of {clock(machine.job_limit)}")
    if cell > machine.job_limit:
        faults.append(f"the cell may run {clock(cell)}, over {machine.name}'s job limit {clock(machine.job_limit)}")
    return lines, faults
