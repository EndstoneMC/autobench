import tomllib
from pathlib import Path

from autobench.model import Platform
from autobench.resolve import LOCK_HEADER, Package, build_of, read_lock, write_lock

LINUX = "https://www.minecraft.net/bedrockdedicatedserver/bin-linux/bedrock-server-1.26.71.1.zip"


def test_bds_build_comes_from_the_download_url() -> None:
    assert build_of(LINUX) == "1.26.71.1"


def test_lock_holds_one_entry_per_package_without_empty_keys(tmp_path: Path) -> None:
    path = tmp_path / "autobench.lock"
    write_lock([Package("bds", "1.26.71.1", Platform.LINUX, LINUX, hashes={"sha256": "ab"}), Package("x")], path)
    assert path.read_text().startswith(LOCK_HEADER)
    lock = tomllib.loads(path.read_text())
    assert lock["packages"] == [
        {"name": "bds", "version": "1.26.71.1", "platform": "linux", "url": LINUX, "hashes": {"sha256": "ab"}},
        {"name": "x"},
    ]


def test_lock_reads_back_what_it_wrote(tmp_path: Path) -> None:
    path = tmp_path / "autobench.lock"
    packages = [Package("bds", "1.26.71.1", Platform.LINUX, LINUX, hashes={"sha256": "ab"}), Package("x")]
    write_lock(packages, path)
    assert read_lock(path) == packages
