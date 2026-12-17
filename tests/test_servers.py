import tomllib
from pathlib import Path

from autobench.model import Server
from autobench.servers import configure

ROOT = Path(__file__).parent.parent


def test_configure_sets_properties_in_place_and_writes_toml_files(tmp_path: Path) -> None:
    (tmp_path / "server.properties").write_text("# comment=x\ngamemode=survival\nview-distance=32\n")
    configure(Server.load(ROOT / "servers" / "endstone.toml"), {"players": 20, "view_distance": 6, "seed": 1}, tmp_path)
    properties = (tmp_path / "server.properties").read_text().splitlines()
    assert properties[:3] == ["# comment=x", "gamemode=creative", "view-distance=6"]
    assert {"online-mode=false", "enable-lan-visibility=true", "max-players=20", "level-seed=1"} <= set(properties)
    endstone = tomllib.loads((tmp_path / "endstone.toml").read_text())
    assert endstone == {"settings": {"connection-throttle": 0}}
    assert not tomllib.loads((tmp_path / "plugins" / "bstats" / "config.toml").read_text())["enabled"]
