import re
import sys
from pathlib import Path

import pytest

from autobench import cli
from autobench.resolve import Package, write_lock

ROOT = Path(__file__).parent.parent
BDS = "https://www.minecraft.net/bedrockdedicatedserver/bin-linux/bedrock-server-1.26.71.1.zip"


def autobench(monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "argv", ["autobench", *argv])
    cli.command()


def test_world_prints_the_key_of_the_experiment_s_pregenerated_world(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lock = tmp_path / "autobench.lock"
    write_lock([Package(name, "1.26.71.1", BDS) for name in ("bds-a", "bds-b", "bds")], lock)
    monkeypatch.setattr(cli, "LOCK_FILE", lock)
    autobench(monkeypatch, "world", "bds-vs-bds")
    assert re.fullmatch(r"[0-9a-f]{64}\n", capsys.readouterr().out)


def test_plan_of_a_scenario_bounds_that_scenario_alone(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    autobench(monkeypatch, "plan", "bds-vs-bds", "--machine", "github-linux", "--scenario", "movement")
    out = capsys.readouterr().out
    assert "movement: at most" in out
    assert "join-pregen: at most" not in out


def test_cpu_fails_on_another_model(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(cli, "cpu", lambda: "Another CPU")
    with pytest.raises(SystemExit, match="not AMD EPYC 9V74"):
        autobench(monkeypatch, "cpu", "--machine", "github-linux")
    assert capsys.readouterr().out == "Another CPU\n"
