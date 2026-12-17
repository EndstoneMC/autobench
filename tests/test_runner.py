import gzip
import json
from collections import Counter
from pathlib import Path

import pytest

from autobench.bot import fleet
from autobench.metrics import Tick
from autobench.model import Arm, Limits, Phase, Until
from autobench.runner import plan, summarise, window
from autobench.sampler import Sample
from autobench.status import Status, judge

ARMS = (Arm("bds", "bds"), Arm("endstone", "endstone"))
LIMITS = Limits(bot_cpu_share=0.7, loop_lag_p99_ms=20)


def test_plan_warms_up_then_runs_every_arm_once_per_block_in_a_seeded_order() -> None:
    runs = plan(ARMS, 3, 7)
    assert runs[0].block is None
    assert [run.id for run in runs[:2]] == ["00-" + runs[0].arm.name, "01-" + runs[1].arm.name]
    for block in (1, 2, 3):
        assert Counter(run.arm for run in runs if run.block == block) == Counter(ARMS)
    assert runs == plan(ARMS, 3, 7)


def test_window_runs_from_the_previous_phase_s_end_or_the_start_to_the_measured_phase_s_end() -> None:
    hold = Phase("hold", Until.DURATION, measure=True)
    ends = {Until.VIEWS_READY: 5000, Until.DURATION: 65000}
    assert window((Phase("load", Until.VIEWS_READY), hold), 1000, ends) == ("hold", 5000, 65000)
    assert window((hold,), 1000, ends) == ("hold", 1000, 65000)


def test_judge_puts_a_crash_before_the_harness_and_the_harness_before_the_server() -> None:
    assert judge({}) is Status.PASSED
    assert judge({Status.FAILED: ["lost"], Status.INVALID: []}) is Status.FAILED
    assert judge({Status.FAILED: ["lost"], Status.INVALID: ["lag"]}) is Status.INVALID
    assert judge({Status.CRASHED: ["exited"], Status.INVALID: ["lag"]}) is Status.CRASHED


def test_summarise_takes_ticks_cpu_and_memory_between_the_window_s_outer_samples() -> None:
    ticks = [Tick(n, 1000 + 50 * n) for n in range(100)]
    samples = [Sample(1000 * s, 10.0 * s, 9.0 * s, 100 + s) for s in range(6)]
    phase = summarise(ticks, samples, 1500, 4000)
    assert (phase["start"], phase["end"], phase["ticks"]) == (2000, 4000, 40)
    assert phase["cost"] == {"process": 0.5, "tick": pytest.approx(0.45)}
    assert phase["period"]["max"] == 50
    assert phase["rss"] == 104


def write_events(path: Path, *events: dict) -> Path:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(event) + "\n" for event in events)
    return path


def flown(bot: int) -> list[dict]:
    return [
        {"event": "flight", "bot": bot},
        {"event": "view", "bot": bot},
        {"event": "stats", "bot": bot, "path": [1.0, 2.0]},
        {"event": "correction", "bot": bot, "kind": "prediction"},
    ]


def mobs(placed: int, landed: int) -> dict:
    return {"event": "mobs", "placed": placed, "landed": landed, "strays": 0, "seconds": 1.0}


def test_fleet_faults_the_server_for_losses_and_resets_and_the_harness_for_rejected_packets(tmp_path: Path) -> None:
    health = {"event": "health", "bots": 3, "since": 10.0, "t": 15.0, "lag_p99_ms": 5.0}
    healthy = write_events(tmp_path / "a.jsonl.gz", *flown(0), *flown(1), mobs(4, 4), health)
    result, faults = fleet.summary(healthy, 2, True, 2, LIMITS, (0.0, 100.0), Until.DURATION, 0.4)
    assert result["corrections_per_bot"] == 1
    assert result["placed"] == 4
    assert judge(faults) is Status.PASSED
    lost = {"event": "lost", "bot": 1, "cause": "disconnect", "stage": "fly"}
    reset = {"event": "correction", "bot": 0, "kind": "reset"}
    server = write_events(tmp_path / "b.jsonl.gz", *flown(0), *flown(1), mobs(4, 4), lost, reset, health)
    _, faults = fleet.summary(server, 2, True, 2, LIMITS, (0.0, 100.0), Until.DURATION, 0.4)
    assert judge(faults) is Status.FAILED
    assert len(faults[Status.FAILED]) == 2
    violation = {"event": "lost", "bot": 1, "cause": "violation", "stage": "fly"}
    harness = write_events(tmp_path / "c.jsonl.gz", *flown(0), violation, mobs(2, 1), health)
    _, faults = fleet.summary(harness, 2, True, 2, LIMITS, (0.0, 100.0), Until.DURATION, 0.9)
    assert judge(faults) is Status.INVALID
    assert len(faults[Status.INVALID]) == 3
    lagging = write_events(tmp_path / "d.jsonl.gz", *flown(0), *flown(1), mobs(4, 4), health | {"lag_p99_ms": 90.0})
    _, faults = fleet.summary(lagging, 2, True, 2, LIMITS, (15.0, 100.0), Until.DURATION, 0.4)
    assert judge(faults) is Status.PASSED


def test_fleet_judges_hovering_bots_by_their_views_alone(tmp_path: Path) -> None:
    ready = [{"event": "view", "bot": bot} for bot in range(2)]
    health = {"event": "health", "bots": 2, "since": 10.0, "t": 15.0, "lag_p99_ms": 5.0}
    hovering = write_events(tmp_path / "a.jsonl.gz", *ready, mobs(0, 0), health)
    _, faults = fleet.summary(hovering, 2, False, 0, LIMITS, (0.0, 100.0), Until.DURATION, 0.4)
    assert judge(faults) is Status.PASSED
    _, faults = fleet.summary(hovering, 2, False, 0, LIMITS, (0.0, 100.0), Until.VIEWS_READY, 0.9)
    assert judge(faults) is Status.PASSED
    _, faults = fleet.summary(hovering, 3, False, 0, LIMITS, (0.0, 100.0), Until.DURATION, 0.4)
    assert faults[Status.FAILED] == ["1 of 3 views never ready"]


def test_view_ready_times_each_bot_s_first_ready_view_from_the_window_s_begin(tmp_path: Path) -> None:
    views = [{"event": "view", "bot": bot, "t": t} for bot, t in ((0, 12.0), (1, 13.0), (0, 20.0), (2, 16.0))]
    assert fleet.view_ready(write_events(tmp_path / "a.jsonl.gz", *views), 10.0) == {"p50": 3.0, "max": 6.0}
