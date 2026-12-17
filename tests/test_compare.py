import math

import pytest
from scipy import stats

from autobench.compare import Comparison, check, compare, interval, measures
from autobench.model import Gate, Phase, Scenario, Until

LOGS = (0.031, -0.012, 0.054, 0.008, 0.022)
SCENARIO = Scenario("idle", "?", ("hold.cost",), (Phase("hold", Until.DURATION, measure=True),))


def test_interval_matches_scipy_s_one_sample_t_interval_on_the_log_ratios() -> None:
    expected = stats.ttest_1samp(LOGS, 0).confidence_interval(0.95)
    result = interval(LOGS)
    assert (math.log(result.low), math.log(result.high)) == pytest.approx((expected.low, expected.high))
    assert result.ratio == pytest.approx(math.exp(sum(LOGS) / len(LOGS)))


def run(block: int | None, arm: str, status: str, cost: float) -> dict:
    phases = {"hold": {"ticks": 1200, "cost": {"process": cost, "tick": None}, "rss": 1}}
    return {"run": {"block": block}, "arm": {"name": arm}, "status": status, "phases": phases}


def test_measures_takes_the_scenario_s_metrics_and_skips_what_the_server_does_not_report() -> None:
    assert measures(run(1, "a", "passed", 2.0), SCENARIO.metrics) == {"hold.cost.process": 2.0}


def test_compare_pairs_arms_within_blocks_voids_invalid_blocks_and_counts_failed_ones() -> None:
    runs = [
        run(None, "b", "passed", 9.0),
        *(run(1, "a", "passed", 2.0), run(1, "b", "passed", 2.2)),
        *(run(2, "a", "passed", 4.0), run(2, "b", "passed", 3.6)),
        *(run(3, "a", "invalid", 1.0), run(3, "b", "failed", 1.0)),
        *(run(4, "a", "passed", 1.0), run(4, "b", "crashed", 1.0)),
    ]
    [result] = compare(SCENARIO, runs, ["b"], "a")
    assert (result.metric, result.void, result.censored) == ("hold.cost.process", 1, 1)
    assert result.logs == pytest.approx((math.log(1.1), math.log(0.9)))


def comparison(logs: tuple[float, ...], censored: int = 0) -> Comparison:
    return Comparison("idle", "hold.cost.process", "b", logs, 0, censored)


def test_a_gate_passes_only_with_its_interval_within_its_bounds_and_no_failed_block() -> None:
    bounds = interval(LOGS)
    assert check(Gate("idle", "hold.cost.process", "b", at_least=0.9, at_most=1.1), comparison(LOGS)) == []
    assert check(Gate("idle", "hold.cost.process", "b", at_most=1.0), comparison(LOGS)) == [
        f"upper bound {bounds.high:.3f} over 1.0"
    ]
    assert check(Gate("idle", "hold.cost.process", "b", at_least=1.0), comparison(LOGS, censored=1)) == [
        "1 blocks failed or crashed",
        f"lower bound {bounds.low:.3f} under 1.0",
    ]
    assert check(Gate("idle", "hold.cost.process", "b", at_most=1.1), comparison(LOGS[:1])) == ["1 blocks with a ratio"]
    assert check(Gate("idle", "hold.cost.process", "b", at_most=1.1), None) == ["no block with a ratio"]
