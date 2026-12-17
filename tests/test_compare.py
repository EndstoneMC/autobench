import json
import math
from pathlib import Path

import pytest

from autobench.compare import check, compare, interval, markdown, measures, profiles, report
from autobench.model import Gate, Phase, Scenario, Until
from autobench.resolve import sha256

ROOT = Path(__file__).parent.parent

LOGS = (0.031, -0.012, 0.054, 0.008, 0.022)
SCENARIO = Scenario("idle", "?", ("hold.cost",), (Phase("hold", Until.DURATION, measure=True),))


def run(block: int | None, arm: str, status: str, cost: float) -> dict:
    phases = {"hold": {"ticks": 1200, "cost": {"process": cost, "tick": None}, "rss": 1}}
    return {"run": {"block": block}, "arm": {"name": arm}, "status": status, "phases": phases}


def test_measures_takes_the_scenario_s_metrics_and_skips_what_the_server_does_not_report() -> None:
    assert measures(run(1, "a", "passed", 2.0), SCENARIO) == {"hold.cost.process": 2.0}


def test_compare_pairs_passed_arms_within_blocks_and_leaves_out_blocks_with_an_invalid_run() -> None:
    runs = [
        run(None, "b", "passed", 9.0),
        *(run(1, "a", "passed", 2.0), run(1, "b", "passed", 2.2)),
        *(run(2, "a", "passed", 4.0), run(2, "b", "passed", 3.6)),
        *(run(3, "a", "invalid", 1.0), run(3, "b", "passed", 1.0)),
        *(run(4, "a", "passed", 1.0), run(4, "b", "failed", 1.0)),
        run(5, "a", "crashed", 1.0),
    ]
    [result] = compare(SCENARIO, runs, ["b"], "a")
    assert result.metric == "hold.cost.process"
    assert result.logs == pytest.approx((math.log(1.1), math.log(0.9)))


def profiled(block: int | None, status: str, unwound: float, tick: float, se: float) -> dict:
    functions = {"Level::tick()": {"ms": tick, "se": se}}
    profile = {"ms": tick + 1, "unwound": unwound, "named": 0.95, "functions": functions}
    return run(block, "b", status, 1.0) | {"profile": profile}


def test_profiles_average_an_arm_s_trusted_passed_block_profiles() -> None:
    session = [
        profiled(None, "passed", 0.99, 9.0, 0.1),
        profiled(1, "passed", 0.98, 2.0, 0.03),
        profiled(2, "passed", 0.96, 3.0, 0.04),
        profiled(3, "passed", 0.5, 9.0, 0.1),
        profiled(4, "failed", 0.99, 9.0, 0.1),
        run(1, "a", "passed", 1.0),
    ]
    [profile] = profiles("idle", session, ["a", "b"])
    assert (profile["arm"], profile["runs"], profile["trusted"], profile["ms"]) == ("b", 3, 2, 3.5)
    assert (profile["unwound"], profile["named"]) == ((0.5, 0.98), (0.95, 0.95))
    assert profile["functions"]["Level::tick()"] == {"ms": 2.5, "se": pytest.approx(0.025)}


GATE = Gate("idle", "hold.cost.process", "b", at_least=0.9, at_most=1.1)


def test_a_gate_passes_only_on_every_planned_block_with_its_interval_within_its_bounds_and_no_fault() -> None:
    bounds = interval(LOGS)
    assert check(GATE, LOGS, {"b": 0, "a": 0}, 5) == []
    assert check(Gate("idle", "hold.cost.process", "b", at_most=1.0), LOGS, {}, 5) == [
        f"upper bound {bounds.high:.3f} over 1.0"
    ]
    assert check(Gate("idle", "hold.cost.process", "b", at_least=1.0), LOGS, {"a": 1}, 5) == [
        "a failed or crashed in 1 runs",
        f"lower bound {bounds.low:.3f} under 1.0",
    ]
    assert check(GATE, LOGS[:4], {}, 5) == ["too few blocks: 4 with a ratio, 5 planned"]


EXPERIMENT = """\
question = "?"
scenarios = ["idle"]
repeats = 2
baseline = "a"
gates = [{ scenario = "idle", metric = "hold.cost.process", arm = "b", at-least = 0.9, at-most = 1.1 }]

[parameters]
players = [1]
layout = ["cluster"]
view-distance = [6]
mobs-per-player = [0]
duration = [60]
seed = [1]

[arms]
a = { server = "bds" }
b = { server = "bds" }
"""


MACHINE = """\
cpu = "EPYC"
max-players = 1
job-limit = 3600
longest-run = { idle = 70 }
limits = { bot-cpu-share = 0.7, loop-lag-p99-ms = 20 }
pilot.idle = { "hold.cost.process" = 0.001 }
"""


def write_session(root: Path, name: str, runs: list[dict], cpu: str = "EPYC") -> Path:
    header = {
        "experiment": {"name": "aa", "sha256": sha256(root / "experiments" / "aa.toml")},
        "scenario": {"name": "idle", "sha256": sha256(root / "scenarios" / "idle.toml")},
        "machine": {"name": "m", "sha256": sha256(root / "machines" / "m.toml"), "cpu": cpu},
    }
    for index, record in enumerate(runs):
        directory = root / "results" / name / f"{index:02}"
        directory.mkdir(parents=True)
        (directory / "run.json").write_text(json.dumps(header | record))
    return root / "results" / name


def test_report_judges_gates_from_the_files_the_runs_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "aa.toml").write_text(EXPERIMENT)
    (tmp_path / "scenarios").mkdir()
    (tmp_path / "scenarios" / "idle.toml").write_text((ROOT / "scenarios" / "idle.toml").read_text())
    (tmp_path / "machines").mkdir()
    (tmp_path / "machines" / "m.toml").write_text(MACHINE)
    monkeypatch.chdir(tmp_path)
    blocks = [run(1, "a", "passed", 2.0), run(1, "b", "passed", 2.002), run(2, "a", "passed", 2.0)]
    passing = write_session(tmp_path, "pass", [run(None, "b", "passed", 9.0), *blocks, run(2, "b", "passed", 1.998)])
    result = report([passing])
    assert result["passed"]
    assert markdown(result).startswith("# aa: 1 of 1 gates passed")
    crashed = write_session(tmp_path, "crash", [run(None, "b", "crashed", 9.0), *blocks, run(2, "b", "invalid", 1.0)])
    [gate] = report([crashed])["gates"]
    assert gate["reasons"] == ["b failed or crashed in 1 runs", "too few blocks: 1 with a ratio, 2 planned"]
    with pytest.raises(ValueError, match="CPU models"):
        report([passing, write_session(tmp_path, "xeon", blocks, cpu="Xeon")])
    (tmp_path / "experiments" / "aa.toml").write_text(EXPERIMENT.replace("1.1", "1.2"))
    with pytest.raises(ValueError, match="the runs record"):
        report([passing])
