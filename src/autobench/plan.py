"""Repeats from the t distribution, and the longest a CI cell can run."""

import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import timedelta
from typing import Any

from scipy import stats

from autobench.bot.fleet import PING_TIMEOUT
from autobench.compare import LEVEL, Record, compare
from autobench.model import Experiment, Gate, Machine, Scenario, Spread
from autobench.runner import PROBE_TIMEOUT
from autobench.servers import STOP_TIMEOUT

POWER = 0.8
# Plan from this upper confidence limit of a measured sd, so an sd the measurement underestimates still meets POWER.
SD_CONFIDENCE = 0.8


def pooled(samples: Sequence[Sequence[float]]) -> Spread:
    """The standard deviation within samples of log ratios, pooled over them."""
    samples = [sample for sample in samples if len(sample) > 1]
    df = sum(len(sample) - 1 for sample in samples)
    return Spread(math.sqrt(sum((len(s) - 1) * statistics.variance(s) for s in samples) / df), df)


def upper(spread: Spread) -> float:
    """The SD_CONFIDENCE upper confidence limit of a measured standard deviation."""
    return spread.sd * math.sqrt(spread.df / stats.chi2.ppf(1 - SD_CONFIDENCE, spread.df))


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


def run_seconds(scenario: Scenario, parameters: Mapping[str, Any]) -> float:
    """The longest a run of the scenario can take from its server's first tick to its exit: every wait at its
    timeout."""
    seconds = scenario.held(parameters["duration"]) + PROBE_TIMEOUT + STOP_TIMEOUT
    if join := scenario.join:
        spacing = (parameters["players"] - 1) / join.rate if join.rate else 0
        seconds += PING_TIMEOUT + spacing + join.timeout + scenario.loading.timeout
    return seconds


def session_seconds(
    experiment: Experiment, scenario: Scenario, machine: Machine, parameters: Mapping[str, Any]
) -> float:
    """The longest a session can take: the warm-up run on the slowest arm, then every arm in every block."""
    runs = [machine.overhead.run[arm.server] + run_seconds(scenario, parameters) for arm in experiment.arms]
    return max(runs) + experiment.repeats * sum(runs)


def cell_seconds(
    experiment: Experiment, scenarios: Sequence[Scenario], machine: Machine, parameters: Mapping[str, Any]
) -> float:
    """The longest a CI cell, one job running a session of each scenario, can take."""
    world = machine.overhead.world if any(scenario.pregen for scenario in scenarios) else 0
    sessions = sum(session_seconds(experiment, scenario, machine, parameters) for scenario in scenarios)
    return machine.overhead.job + world + sessions


def spreads(
    experiment: Experiment, scenarios: Mapping[str, Scenario], sessions: Sequence[Sequence[Record]]
) -> dict[tuple[str, str, str], Spread]:
    """Each arm's spread of log ratios to the baseline, pooled over sessions, by scenario, metric and arm."""
    arms = [arm.name for arm in experiment.arms if arm.name != experiment.baseline]
    samples: defaultdict[tuple[str, str, str], list[Sequence[float]]] = defaultdict(list)
    for runs in sessions:
        for c in compare(scenarios[runs[0]["scenario"]["name"]], runs, arms, experiment.baseline):
            samples[c.scenario, c.metric, c.arm].append(c.logs)
    return {key: pooled(logs) for key, logs in samples.items()}


def clock(seconds: float) -> str:
    return str(timedelta(seconds=round(seconds)))


def summary(
    experiment: Experiment,
    scenarios: Sequence[Scenario],
    machine: Machine,
    parameters: Mapping[str, Any],
    measured: Mapping[tuple[str, str, str], Spread] | None,
) -> tuple[list[str], list[str]]:
    """The plan's lines, and why it is rejected if it is: each gate's spread, from `measured` or else the machine's
    pilot, with the repeats it needs, then each session's and the cell's longest wall time."""
    lines, faults = [], []
    for gate in experiment.gates:
        key = gate.scenario, gate.metric, gate.arm
        spread = measured[key] if measured is not None else machine.pilot[gate.scenario][gate.metric]
        sd = upper(spread)
        n = repeats(gate, sd, len(experiment.gates))
        lines.append(f"{' '.join(key)}: sd {spread.sd:.4f} on {spread.df} df, upper {sd:.4f}, {n} repeats")
        if n > experiment.repeats:
            faults.append(f"{' '.join(key)} needs {n} repeats, the experiment runs {experiment.repeats}")
    for scenario in scenarios:
        lines.append(f"{scenario.name}: at most {clock(session_seconds(experiment, scenario, machine, parameters))}")
    cell = cell_seconds(experiment, scenarios, machine, parameters)
    lines.append(f"cell: at most {clock(cell)} of {clock(machine.job_limit)}")
    if cell > machine.job_limit:
        faults.append(f"the cell may run {clock(cell)}, over {machine.name}'s job limit {clock(machine.job_limit)}")
    return lines, faults
