import pytest

from autobench.metrics import Position, Tick, cost, periods, position, ticks, tps, within

LINES = [
    "[2026-12-17 00:58:25:966 INFO] [Scripting] autobench ticks 1 1000 50 49 51",
    "",
    "[2026-12-17 00:58:27:016 INFO] [Scripting] autobench player 4 1.00 2.00 3.00 bot 1",
    "[2026-12-17 00:58:27:016 INFO] [Scripting] autobench ticks 5 1200 50\n",
]
TICKS = [Tick(1, 1000), Tick(2, 1050), Tick(3, 1099), Tick(4, 1150), Tick(5, 1200), Tick(6, 1250)]


def test_ticks_join_lines_into_one_tick_stream() -> None:
    assert ticks(LINES) == TICKS


def test_ticks_reject_a_tick_the_probe_skipped() -> None:
    with pytest.raises(ValueError, match="tick 6 follows probed tick 4"):
        ticks([LINES[0], "autobench ticks 6 1200"])


def test_periods_are_intervals_between_tick_starts() -> None:
    assert periods(TICKS) == [50, 49, 51, 50, 50]


def test_tps_is_the_mean_period_of_each_second_and_zero_where_none_ends() -> None:
    stream = [Tick(n, 1000 + 50 * n) for n in range(21)] + [Tick(21, 4500), Tick(22, 5000)]
    assert tps(stream) == pytest.approx([20, 20, 0, 0.4])


def test_within_takes_ticks_started_in_a_half_open_window() -> None:
    assert within(TICKS, 1050, 1200) == TICKS[1:4]


def test_cost_divides_cpu_by_ticks() -> None:
    assert cost(1.0, 7.0, TICKS) == 1.0


def test_position_reads_a_probe_position_line() -> None:
    assert [position(line) for line in LINES] == [None, None, Position(4, 1.0, 2.0, 3.0, "bot 1"), None]
