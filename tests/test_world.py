from pathlib import Path

from autobench.model import Experiment, Scenario
from autobench.resolve import Package
from autobench.world import World, plan

BUILD = Package("bds", "1.26.71.1")


def test_the_key_changes_with_the_build_the_seed_and_the_radius() -> None:
    world = World(BUILD, 19990528, 6)
    assert world.key == World(Package("endstone-bds", "1.26.71.1"), 19990528, 6).key
    others = [World(Package("bds", "1.26.72.1"), 19990528, 6), World(BUILD, 1, 6), World(BUILD, 19990528, 7)]
    assert world.key not in {other.key for other in others}


def test_the_plan_covers_the_widest_view_over_the_loop_with_a_margin_on_the_lock_s_vanilla_bds() -> None:
    root = Path(__file__).parent.parent
    experiment = Experiment.load(root / "experiments" / "endstone-vs-bds.toml")
    scenarios = [Scenario.load(root / "scenarios" / f"{name}.toml") for name in ("join-pregen", "movement")]
    world = plan(experiment, scenarios, [Package("endstone-bds", "1.26.71.1"), BUILD], {"seed": 19990528})
    assert world == World(BUILD, 19990528, 6 + 3 + 1)
