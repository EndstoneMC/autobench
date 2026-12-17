from pathlib import Path

import pytest

from autobench.model import Arm, Experiment, FlightPath, Layout, Machine, Scenario, Server, Until, load_all

ROOT = Path(__file__).parent.parent


@pytest.mark.parametrize(
    ("load", "directory"),
    [
        (Scenario.load, "scenarios"),
        (Experiment.load, "experiments"),
        (Machine.load, "machines"),
        (Server.load, "servers"),
    ],
)
def test_repo_configs_load(load, directory: str) -> None:
    assert load_all(load, ROOT / directory)


def test_experiment_reads_kebab_keys_arms_and_typed_parameters() -> None:
    experiment = Experiment.load(ROOT / "experiments" / "endstone-vs-bds.toml")
    assert experiment.arms[0] == Arm("bds", "bds", pinned_by="endstone")
    assert experiment.parameters.layout == (Layout.CLUSTER,)
    join = Scenario.load(ROOT / "scenarios" / "join-pregen.toml")
    assert join.phases[0].until is Until.VIEWS_READY
    assert isinstance(Scenario.load(ROOT / "scenarios" / "movement.toml").path, FlightPath)


def test_unknown_parameter_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "typo.toml"
    path.write_text((ROOT / "experiments" / "endstone-vs-bds.toml").read_text().replace("players =", "player ="))
    with pytest.raises(TypeError, match="player"):
        Experiment.load(path)


def test_server_inherits_its_base_file_by_file() -> None:
    endstone = Server.load(ROOT / "servers" / "endstone.toml")
    assert endstone.base == "bds"
    assert endstone.config["server.properties"]["gamemode"] == "creative"
    assert endstone.config["endstone.toml"]["settings"]["connection-throttle"] == 0
    assert endstone.settings["server.properties"]["view_distance"] == "view-distance"
    assert endstone.tick_thread == "MC_SERVER"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('baseline = "bds-a"', 'baseline = "bds"'),
        ('scenario = "movement"', 'scenario = "idle"'),
        ('metric = "hold.cost.process"', 'metric = "hold.costs"'),
        ('arm = "bds-b"', 'arm = "bds-a"'),
        ("repeats = 6", "repeats = 1"),
    ],
)
def test_an_experiment_must_gate_its_own_arms_scenarios_and_metrics(tmp_path: Path, old: str, new: str) -> None:
    (tmp_path / "experiments").mkdir()
    (tmp_path / "scenarios").symlink_to(ROOT / "scenarios")
    path = tmp_path / "experiments" / "aa.toml"
    path.write_text((ROOT / "experiments" / "bds-vs-bds.toml").read_text().replace(old, new, 1))
    with pytest.raises(ValueError, match=r"aa\.toml"):
        Experiment.load(path)
