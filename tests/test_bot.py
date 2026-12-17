import math
from pathlib import Path

import pytest

from autobench.bot.flight import Flight, yaw
from autobench.bot.framer import Framer
from autobench.bot.view import View, disc
from autobench.model import Experiment, FlightPath, PathKind

ROOT = Path(__file__).parent.parent
SEED = Experiment.load(ROOT / "experiments" / "endstone-vs-bds.toml").parameters.seed[0]

LOOP = FlightPath(PathKind.LOOP, y=160, speed=10.92, radius=24.0)


def test_loop_starts_at_the_start_keeps_its_radius_and_closes() -> None:
    flight = Flight.seeded(LOOP, SEED)
    period = math.tau * LOOP.radius / LOOP.speed
    assert flight.offset(0) == pytest.approx((0, 0))
    assert flight.offset(period) == pytest.approx((0, 0), abs=1e-9)
    assert math.dist(flight.offset(period / 2), (0, 0)) == pytest.approx(2 * LOOP.radius)


def test_seed_fixes_the_path() -> None:
    assert Flight.seeded(LOOP, SEED) == Flight.seeded(LOOP, SEED) != Flight.seeded(LOOP, SEED ^ 1)


def test_line_moves_at_speed_and_hover_stays() -> None:
    line = Flight.seeded(FlightPath(PathKind.LINE, y=160, speed=10.0), SEED)
    assert math.dist(line.offset(2), (0, 0)) == pytest.approx(20)
    assert Flight.seeded(FlightPath(PathKind.HOVER, y=160), SEED).offset(5) == (0, 0)


def test_yaw_faces_the_step() -> None:
    assert yaw(0, 1) == 0
    assert yaw(-1, 0) == 90


def test_framer_round_trips_compressed_and_plain_batches() -> None:
    framer = Framer()
    packets = [(1, b"a"), (0x200, b"b" * 300)]
    assert framer.decode(framer.encode(packets)) == packets
    framer.compress(0, 256)
    assert framer.decode(framer.encode(packets)) == packets
    assert framer.decode(framer.encode(packets[:1])) == packets[:1]


def test_disc_is_the_circle_of_whole_chunks() -> None:
    assert len(disc((0, 0), 1)) == 5
    assert (2, 2) not in disc((0, 0), 2)


def test_view_counts_fill_latency_and_expiry() -> None:
    view = View(csg=False, since=0.0)
    view.update(0.0, (0, 0), 16, set())
    assert view.area == disc((0, 0), 1)
    for pos in [(0, 0), (1, 0), (-1, 0), (0, 1)]:
        view.chunk(pos)
        view.deliver(2.0, pos)
    assert not view.ready
    view.deliver(3.0, (2, 0))
    view.update(4.0, (16, 0), 16, set())
    interval = view.take(4.0)
    assert interval["fill_s"] == pytest.approx(2 * 0.8)
    assert interval["latencies"] == [2.0] * 4 + [0.0]
    assert interval["expired"] == 1
    assert interval["unique"] == interval["chunks"] == 4


def test_csg_view_waits_only_for_chunks_any_update_listed() -> None:
    view = View(csg=True, since=0.0)
    view.update(0.0, (0, 0), 16, {(0, 0)})
    view.update(0.0, (0, 0), 16, {(1, 0)})
    assert view.fill == pytest.approx(0.6)
    for pos in [(0, 0), (1, 0), (5, 5)]:
        view.chunk(pos)
        view.deliver(1.0, pos)
    assert view.ready
    assert view.take(1.0)["unlisted"] == 1
