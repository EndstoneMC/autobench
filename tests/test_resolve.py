import dataclasses
import tomllib
from pathlib import Path

import pytest

from autobench import resolve
from autobench.model import Experiment, Server, load_all
from autobench.resolve import LOCK_HEADER, Package, build_of, read_lock, sha256, write_lock

LINUX = "https://www.minecraft.net/bedrockdedicatedserver/bin-linux/bedrock-server-1.26.71.1.zip"


def test_bds_build_comes_from_the_download_url() -> None:
    assert build_of(LINUX) == "1.26.71.1"


def test_lock_holds_one_entry_per_package_without_empty_keys(tmp_path: Path) -> None:
    path = tmp_path / "autobench.lock"
    write_lock([Package("bds", "1.26.71.1", LINUX, hashes={"sha256": "ab"}), Package("x")], path)
    assert path.read_text().startswith(LOCK_HEADER)
    lock = tomllib.loads(path.read_text())
    assert lock["packages"] == [
        {"name": "bds", "version": "1.26.71.1", "url": LINUX, "hashes": {"sha256": "ab"}},
        {"name": "x"},
    ]


def test_lock_reads_back_what_it_wrote(tmp_path: Path) -> None:
    path = tmp_path / "autobench.lock"
    packages = [Package("bds", "1.26.71.1", LINUX, hashes={"sha256": "ab"}), Package("x")]
    write_lock(packages, path)
    assert read_lock(path) == packages


def test_lock_adds_the_latest_vanilla_bds_when_no_arm_locks_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(resolve, "resolve", lambda name, spec: [Package(name, "1", "u")])
    monkeypatch.setitem(resolve.HOSTED_BDS, "endstone", lambda name, version: Package(name, "2"))
    root = Path(__file__).parent.parent
    experiment = Experiment.load(root / "experiments" / "endstone-vs-bds.toml")
    servers = load_all(Server.load, root / "servers")
    alone = dataclasses.replace(experiment, arms=tuple(arm for arm in experiment.arms if arm.name == "endstone"))
    assert [p.name for p in resolve.lock(alone, servers)] == ["endstone", "endstone-bds", "bds"]
    assert [p.name for p in resolve.lock(experiment, servers)].count("bds") == 1


def test_lock_adds_endstone_s_symbols_when_an_arm_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(resolve, "resolve", lambda name, spec: [Package(name, "1", "u")])
    monkeypatch.setattr(resolve, "endstone_symbols", lambda name: Package(name, "0.11.18"))
    root = Path(__file__).parent.parent
    experiment = Experiment.load(root / "experiments" / "profiled-vs-bds.toml")
    servers = load_all(Server.load, root / "servers")
    assert [p.name for p in resolve.lock(experiment, servers)] == ["bds", "profiled", "symbols"]


def test_a_wheel_source_locks_its_wheel(tmp_path: Path) -> None:
    installs = tmp_path / "endstone-0.12.0.dev3-cp313-cp313-manylinux_2_31_x86_64.whl"
    installs.write_bytes(b"wheel")
    [package] = resolve.resolve("head", f"wheel:{tmp_path}")
    assert package == Package("head", "0.12.0.dev3", installs.as_posix(), hashes={"sha256": sha256(installs)})
    assert resolve.requirement(package) == installs.as_posix()
