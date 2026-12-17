from pathlib import Path

import pytest

from autobench.model import Arm, Experiment, Machine, Phase, Scenario, ServerKind, load_all

ROOT = Path(__file__).parent.parent


@pytest.mark.parametrize(
    ("cls", "directory"),
    [(Scenario, "scenarios"), (Experiment, "experiments"), (Machine, "machines"), (ServerKind, "servers")],
)
def test_repo_configs_load(cls: type, directory: str) -> None:
    assert load_all(cls, ROOT / directory)


def test_scenario_reads_kebab_keys_and_nested_tables() -> None:
    scenario = Scenario.load(ROOT / "scenarios" / "warm-join.toml")
    assert scenario.name == "warm-join"
    assert scenario.server["view-distance"] == 6
    assert scenario.layout is not None and scenario.layout.spacing == 640
    prime = scenario.phases[0]
    assert (prime.players, prime.until) == (1, "views-ready")
    assert prime.path is not None and prime.path.kind == "tour"


def test_experiment_names_its_arms_by_table_key() -> None:
    experiment = Experiment.load(ROOT / "experiments" / "endstone-vs-bds.toml")
    assert experiment.arms == (Arm("bds", "bds", pinned_by="endstone"), Arm("endstone", "endstone"))
    assert experiment.factors == {"players": (20, 40)}
    assert experiment.order_seed == 7


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "typo.toml"
    path.write_text('source = "mojang"\nsorce = "pypi:endstone"\n')
    with pytest.raises(TypeError, match="sorce"):
        ServerKind.load(path)


@pytest.mark.parametrize("table", [{"name": "hold"}, {"name": "hold", "seconds": 60, "until": "joined"}])
def test_phase_needs_exactly_one_end(table: dict) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        Phase.parse(table)
