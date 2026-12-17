import math
import statistics

import numpy as np
import pytest
from scipy import stats

from autobench.compare import LEVEL
from autobench.model import (
    Arm,
    Experiment,
    Gate,
    Join,
    Layout,
    Limits,
    Machine,
    Overhead,
    Parameters,
    Phase,
    Scenario,
    Spread,
    Until,
)
from autobench.plan import SD_CONFIDENCE, cell_seconds, pooled, power, repeats, run_seconds, summary, upper

SIMULATED = 200_000
EQUIVALENT = Gate("movement", "hold.cost.process", "b", at_least=0.9, at_most=1.1)
NOT_WORSE = Gate("movement", "hold.cost.process", "b", at_most=1.05)


def simulated_power(gate: Gate, sd: float, n: int) -> float:
    """The share of simulated n-block experiments at a true ratio of 1 whose t interval lies within the gate."""
    logs = np.random.default_rng(19990528).normal(0, sd, (SIMULATED, n))
    half = stats.t.ppf((1 + LEVEL) / 2, n - 1) * logs.std(axis=1, ddof=1) / math.sqrt(n)
    mean = logs.mean(axis=1)
    within = np.ones(SIMULATED, dtype=bool)
    if gate.at_least is not None:
        within &= mean - half >= math.log(gate.at_least)
    if gate.at_most is not None:
        within &= mean + half <= math.log(gate.at_most)
    return within.mean()


@pytest.mark.parametrize(("gate", "sd", "n"), [(NOT_WORSE, 0.04, 5), (NOT_WORSE, 0.02, 3), (EQUIVALENT, 0.05, 6)])
def test_power_matches_a_simulation_of_the_t_interval(gate: Gate, sd: float, n: int) -> None:
    assert power(gate, sd, n) == pytest.approx(simulated_power(gate, sd, n), abs=0.005)


def test_repeats_is_the_fewest_blocks_with_the_family_s_power() -> None:
    n = repeats(EQUIVALENT, 0.05, 3)
    assert power(EQUIVALENT, 0.05, n) >= 1 - 0.2 / 3 > power(EQUIVALENT, 0.05, n - 1)


def test_power_refuses_a_gate_a_true_ratio_of_1_cannot_pass() -> None:
    with pytest.raises(ValueError, match="true ratio of 1"):
        power(Gate("movement", "hold.cost.process", "b", at_most=0.9), 0.05, 5)


def test_pooled_spread_weights_each_sample_s_variance_by_its_degrees_of_freedom() -> None:
    a, b = [0.1, 0.2, 0.4], [0.0, 0.3]
    spread = pooled([a, b, [0.5]])
    assert spread.df == 3
    assert spread.sd == pytest.approx(math.sqrt((2 * statistics.variance(a) + statistics.variance(b)) / 3))


def test_upper_is_the_chi_square_confidence_limit_of_the_sd() -> None:
    sd = upper(Spread(0.05, 4))
    assert stats.chi2.cdf(4 * 0.05**2 / sd**2, 4) == pytest.approx(1 - SD_CONFIDENCE)


LOADS = (Phase("load", Until.VIEWS_READY, timeout=120), Phase("hold", Until.DURATION, measure=True))
IDLE = Scenario("idle", "?", (), (Phase("hold", Until.DURATION, measure=True),), pregen=True)
MOVEMENT = Scenario("movement", "?", (), LOADS, join=Join(timeout=60, y=160, rate=1))
PARAMETERS = {"players": 20, "duration": 60}


def experiment(repeats: int, gates: tuple[Gate, ...] = ()) -> Experiment:
    arms = (Arm("a", "bds"), Arm("b", "endstone"))
    parameters = Parameters((20,), (Layout.CLUSTER,), (6,), (0,), (60,), (1,))
    return Experiment("e", "?", ("idle", "movement"), arms, "a", parameters, repeats, gates)


def machine(job_limit: float) -> Machine:
    overhead = Overhead(job=20, world=30, run={"bds": 10, "endstone": 40})
    pilot = {"movement": {"hold.cost.process": Spread(0.05, 12)}}
    return Machine("m", 20, Limits(0.7, 20), job_limit, overhead, pilot)


def test_a_run_waits_out_every_timeout_and_the_join_spacing() -> None:
    assert run_seconds(IDLE, PARAMETERS) == 60 + 15 + 60
    assert run_seconds(MOVEMENT, PARAMETERS) == 30 + 19 + 60 + 120 + 60 + 15 + 60


def test_a_cell_is_the_job_the_world_and_every_session_s_runs_with_a_warm_up_on_the_slowest_arm() -> None:
    idle, movement = 135, 364
    sessions = sum(40 + run + 3 * (10 + run + 40 + run) for run in (idle, movement))
    assert cell_seconds(experiment(3), [IDLE, MOVEMENT], machine(21600), PARAMETERS) == 20 + 30 + sessions


def test_summary_rejects_a_cell_over_the_job_limit_and_fewer_repeats_than_the_gates_need() -> None:
    gated = experiment(3, (EQUIVALENT,))
    _, faults = summary(gated, [IDLE, MOVEMENT], machine(3600), PARAMETERS, None)
    needed = repeats(EQUIVALENT, upper(Spread(0.05, 12)), 1)
    assert faults == [
        f"movement hold.cost.process b needs {needed} repeats, the experiment runs 3",
        "the cell may run 1:05:23, over m's job limit 1:00:00",
    ]
    _, faults = summary(experiment(needed, (EQUIVALENT,)), [IDLE], machine(21600), PARAMETERS, None)
    assert faults == []
