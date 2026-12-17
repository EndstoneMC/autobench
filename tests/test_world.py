from pathlib import Path

from autobench.model import Experiment, Scenario
from autobench.resolve import Package
from autobench.world import World, heights, pregen_world

BUILD = Package("bds", "1.26.71.1")


def test_the_key_changes_with_the_build_the_seed_and_the_radius() -> None:
    world = World(BUILD, 19990528, 6)
    assert world.key == World(Package("endstone-bds", "1.26.71.1"), 19990528, 6).key
    others = [World(Package("bds", "1.26.72.1"), 19990528, 6), World(BUILD, 1, 6), World(BUILD, 19990528, 7)]
    assert world.key not in {other.key for other in others}


def test_the_pregen_world_covers_the_widest_view_over_the_loop_with_a_margin_on_the_lock_s_vanilla_bds() -> None:
    root = Path(__file__).parent.parent
    experiment = Experiment.load(root / "experiments" / "endstone-vs-bds.toml")
    scenarios = [Scenario.load(root / "scenarios" / f"{name}.toml") for name in ("join-pregen", "movement")]
    world = pregen_world(experiment, scenarios, [Package("endstone-bds", "1.26.71.1"), BUILD], {"seed": 19990528})
    assert world == World(BUILD, 19990528, 6 + 3 + 1)


def test_heights_map_each_chunk_s_columns_to_block_positions_x_major() -> None:
    surface = heights("-1 2 " + " ".join(map(str, range(256))) + "\n")
    assert len(surface) == 256
    assert surface[-16, 32] == 0 and surface[-16, 33] == 1 and surface[-15, 32] == 16 and surface[-1, 47] == 255
