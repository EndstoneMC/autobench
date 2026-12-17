import math

import pytest
from bedrock_protocol import PacketCompressionAlgorithm

from autobench.bot.flight import Flight, look, yaw
from autobench.bot.framer import Framer
from autobench.bot.view import View, disc
from autobench.model import FlightPath

SEED = 1

LOOP = FlightPath(speed=8.0, radius=24.0)


def test_loop_starts_at_the_start_keeps_its_radius_and_closes() -> None:
    flight = Flight.seeded(LOOP, SEED)
    period = math.tau * LOOP.radius / LOOP.speed
    assert flight.offset(0) == pytest.approx((0, 0))
    assert flight.offset(period) == pytest.approx((0, 0), abs=1e-9)
    assert math.dist(flight.offset(period / 2), (0, 0)) == pytest.approx(2 * LOOP.radius)


def test_mobs_go_around_the_loop_s_centre_within_its_radius_the_same_for_the_same_seed() -> None:
    flight = Flight.seeded(LOOP, SEED)
    offsets = flight.around(50)
    centre = (-LOOP.radius * math.cos(flight.heading), -LOOP.radius * math.sin(flight.heading))
    assert len(offsets) == 50
    assert all(math.dist(offset, centre) <= LOOP.radius + 1 for offset in offsets)
    assert offsets == Flight.seeded(LOOP, SEED).around(50)
    assert offsets != Flight.seeded(LOOP, SEED + 1).around(50)


def test_yaw_faces_the_step_and_look_points_along_it() -> None:
    assert yaw(0, 1) == 0
    assert yaw(-1, 0) == 90
    assert look(0, 90) == pytest.approx((-1, 0, 0))
    assert look(-90, 0) == pytest.approx((0, 1, 0))


def test_framer_round_trips_compressed_and_plain_batches() -> None:
    framer = Framer()
    packets = [(1, b"a"), (0x200, b"b" * 300)]
    assert framer.decode(framer.encode(packets)) == packets
    framer.compress(PacketCompressionAlgorithm.ZLIB, 256)
    assert framer.decode(framer.encode(packets)) == packets
    assert framer.decode(framer.encode(packets[:1])) == packets[:1]
    framer.compress(PacketCompressionAlgorithm.NONE, 0)
    assert framer.encode(packets)[0] == 0xFF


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
    assert interval["latencies"] == [2.0] * 4
    assert interval["expired"] == 1
    assert interval["unique"] == interval["chunks"] == 4


def test_csg_view_waits_only_for_chunks_any_update_listed() -> None:
    view = View(csg=True, since=0.0)
    view.update(0.0, (0, 0), 16, {(0, 0)})
    view.update(0.0, (0, 0), 16, {(1, 0)})
    assert view.fill == pytest.approx(0.6)
    for pos in [(0, 0), (1, 0), (0, 1)]:
        view.chunk(pos)
        view.deliver(1.0, pos)
    assert view.ready
    view.update(2.0, (160, 0), 16, set())
    assert view.take(2.0)["unlisted"] == 1


def test_csg_latency_runs_from_view_entry_and_held_chunks_leave_with_the_view() -> None:
    view = View(csg=True, since=0.0)
    view.update(0.0, (0, 0), 16, set())
    view.update(1.0, (0, 0), 16, {(0, 0)})
    view.chunk((0, 0))
    view.deliver(3.0, (0, 0))
    assert view.take(3.0)["latencies"] == [3.0]
    view.update(4.0, (64, 0), 16, set())
    view.update(5.0, (0, 0), 16, set())
    assert view.waiting == {(0, 0)}
