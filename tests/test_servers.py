import tomllib
from pathlib import Path

from autobench.model import Server
from autobench.servers import configure

SERVER = Server(
    "test",
    "mojang",
    settings={"server.properties": {"view_distance": "view-distance", "players": "max-players"}},
    config={"server.properties": {"gamemode": "creative"}, "plugins/x.toml": {"settings": {"throttle": 0}}},
)


def test_configure_sets_properties_in_place_and_writes_toml_files(tmp_path: Path) -> None:
    (tmp_path / "server.properties").write_text("# comment=x\ngamemode=survival\nview-distance=32\n")
    configure(SERVER, {"view_distance": 6, "players": 20}, tmp_path)
    properties = (tmp_path / "server.properties").read_text().splitlines()
    assert properties == ["# comment=x", "gamemode=creative", "view-distance=6", "max-players=20"]
    assert tomllib.loads((tmp_path / "plugins" / "x.toml").read_text()) == {"settings": {"throttle": 0}}
