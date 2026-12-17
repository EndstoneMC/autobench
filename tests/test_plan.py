import math
from dataclasses import replace

import pytest
from scipy import stats

from autobench.model import (
    Arm,
    Experiment,
    Gate,
    Join,
    Layout,
    Limits,
    Machine,
    Parameters,
    Phase,
    Scenario,
    Until,
)
from autobench.plan import LEVEL, power, repeats, session_seconds, summary, timeouts_seconds
from autobench.profiler import PROFILE_SECONDS

SIMULATED = 200_000
EQUIVALENT = Gate("movement", "hold.cost.process", "b", at_least=0.9, at_most=1.1)
NOT_WORSE = Gate("movement", "hold.cost.process", "b", at_most=1.05)


def simulated_power(gate: Gate, sd: float, n: int) -> float:
    """The share of simulated n-block experiments at a true ratio of 1 whose t interval lies within the gate."""
    logs = stats.norm.rvs(0, sd, (SIMULATED, n), random_state=19990528)
    half = stats.t.ppf((1 + LEVEL) / 2, n - 1) * logs.std(axis=1, ddof=1) / math.sqrt(n)
    mean = logs.mean(axis=1)
    low = math.log(gate.at_least) if gate.at_least else -math.inf
    high = math.log(gate.at_most or math.inf)
    return ((mean - half >= low) & (mean + half <= high)).mean()


@pytest.mark.parametrize(("gate", "sd", "n"), [(NOT_WORSE, 0.04, 5), (NOT_WORSE, 0.02, 3), (EQUIVALENT, 0.05, 6)])
def test_power_matches_a_simulation_of_the_t_interval(gate: Gate, sd: float, n: int) -> None:
    assert power(gate, sd, n) == pytest.approx(simulated_power(gate, sd, n), abs=0.005)


def test_repeats_is_the_fewest_blocks_with_the_family_s_power() -> None:
    n = repeats(EQUIVALENT, 0.05, 3)
    assert power(EQUIVALENT, 0.05, n) >= 1 - 0.2 / 3 > power(EQUIVALENT, 0.05, n - 1)


def test_power_refuses_a_gate_a_true_ratio_of_1_cannot_pass() -> None:
    with pytest.raises(ValueError, match="true ratio of 1"):
        power(Gate("movement", "hold.cost.process", "b", at_most=0.9), 0.05, 5)


LOADS = (Phase("load", Until.VIEWS_READY), Phase("hold", Until.DURATION, measure=True))
IDLE = Scenario("idle", "?", (), (Phase("hold", Until.DURATION, measure=True),), pregen=True)
MOVEMENT = Scenario("movement", "?", (), LOADS, join=Join(timeout=60, y=160, rate=1))
PARAMETERS = {"players": 20, "duration": 60}


def experiment(repeats: int, gates: tuple[Gate, ...] = ()) -> Experiment:
    arms = (Arm("a", "bds"), Arm("b", "endstone"))
    parameters = Parameters((20,), (Layout.CLUSTER,), (6,), (0,), (60,), (1,))
    return Experiment("e", "?", ("idle", "movement"), arms, "a", parameters, repeats, gates)


def machine(job_limit: float) -> Machine:
    pilot = {"movement": {"hold.cost.process": 0.05}}
    return Machine("m", "EPYC", 20, Limits(0.7, 20), job_limit, {"idle": 70, "movement": 100}, pilot)


def test_a_run_at_its_timeouts_waits_out_the_start_and_the_join_spacing() -> None:
    start, end = 300 + 15, 15 + 60
    assert timeouts_seconds(IDLE, PARAMETERS) == start + 60 + end
    assert timeouts_seconds(MOVEMENT, PARAMETERS) == start + 30 + 19 + 60 + 120 + 60 + end


def test_a_session_is_its_longest_runs_but_one_and_one_run_at_its_timeouts() -> None:
    seconds = session_seconds(experiment(3), MOVEMENT, machine(21600), PARAMETERS)
    assert seconds == 6 * 100 + timeouts_seconds(MOVEMENT, PARAMETERS)


def test_a_profiled_arm_adds_its_window_and_processing_to_each_of_its_runs_and_the_warm_up() -> None:
    profiled = replace(experiment(3), arms=(Arm("a", "bds"), Arm("b", "bds", profile=10)))
    seconds = session_seconds(profiled, MOVEMENT, machine(21600), PARAMETERS)
    assert seconds == session_seconds(experiment(3), MOVEMENT, machine(21600), PARAMETERS) + 4 * (10 + PROFILE_SECONDS)


def test_summary_rejects_a_cell_over_the_job_limit_and_fewer_repeats_than_the_gates_need() -> None:
    _, faults = summary(experiment(3, (EQUIVALENT,)), [IDLE, MOVEMENT], machine(1800), PARAMETERS)
    assert [fault.split()[:2] for fault in faults] == [["movement", "hold.cost.process"], ["the", "cell"]]
    needed = repeats(EQUIVALENT, 0.05, 1)
    _, faults = summary(experiment(needed, (EQUIVALENT,)), [IDLE], machine(21600), PARAMETERS)
    assert faults == []
