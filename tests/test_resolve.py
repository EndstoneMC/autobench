import dataclasses
import io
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


def test_a_profiled_arm_takes_the_table_of_the_endstone_release_that_targets_its_bds_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(resolve, "mojang", lambda name: Package(name, "1.26.71.1", "bds-1.26.71.1"))
    monkeypatch.setattr(resolve, "pypi", lambda name, project: Package(name, "0.11.18", "pypi"))
    monkeypatch.setattr(resolve, "endstone_bds", lambda name, endstone: Package(name, "1.26.71.1", "bds-1.26.71.1"))
    monkeypatch.setattr(resolve.urllib.request, "urlopen", lambda url: io.BytesIO(url.encode()))
    root = Path(__file__).parent.parent
    experiment = Experiment.load(root / "experiments" / "profiled-vs-bds.toml")
    servers = load_all(Server.load, root / "servers")
    [table] = [p for p in resolve.lock(experiment, servers) if p.name.endswith("-symbols")]
    assert (table.name, table.version) == ("profiled-symbols", "0.11.18")
    assert table.url == resolve.ENDSTONE_SYMBOLS.format(version="0.11.18")
    monkeypatch.setattr(resolve, "endstone_bds", lambda name, endstone: Package(name, "1.26.70.3", "bds-1.26.70.3"))
    assert not [p for p in resolve.lock(experiment, servers) if p.name.endswith("-symbols")]


def test_a_wheel_source_locks_its_wheel(tmp_path: Path) -> None:
    installs = tmp_path / "endstone-0.12.0.dev3-cp313-cp313-manylinux_2_31_x86_64.whl"
    installs.write_bytes(b"wheel")
    [package] = resolve.resolve("head", f"wheel:{tmp_path}")
    assert package == Package("head", "0.12.0.dev3", installs.as_posix(), hashes={"sha256": sha256(installs)})
    assert resolve.requirement(package) == installs.as_posix()
