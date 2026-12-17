from autobench.resolve import Package
from autobench.world import DIGEST_SAMPLES, World

BUILD = Package("bds", "1.26.71.1")


def test_the_world_holds_the_disc_around_the_spawn_chunk_and_samples_it_by_the_seed() -> None:
    world = World(BUILD, 19990528, 6)
    assert (0, 0) in world.chunks and (6, 0) in world.chunks and (5, 5) not in world.chunks
    assert len(world.samples) == DIGEST_SAMPLES
    assert set(world.samples) <= set(world.chunks)
    assert world.samples == World(BUILD, 19990528, 6).samples


def test_the_key_changes_with_the_build_the_seed_and_the_chunk_set() -> None:
    world = World(BUILD, 19990528, 6)
    assert world.key == World(Package("endstone-bds", "1.26.71.1"), 19990528, 6).key
    others = [World(Package("bds", "1.26.72.1"), 19990528, 6), World(BUILD, 1, 6), World(BUILD, 19990528, 7)]
    assert world.key not in {other.key for other in others}
