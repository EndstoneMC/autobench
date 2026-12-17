import pytest

from autobench.resolve import Download, bds

LINUX = "https://www.minecraft.net/bedrockdedicatedserver/bin-linux/bedrock-server-1.26.71.1.zip"
WINDOWS = "https://www.minecraft.net/bedrockdedicatedserver/bin-win/bedrock-server-1.26.71.1.zip"


def test_bds_build_comes_from_the_download_urls() -> None:
    assert bds({"linux": Download(LINUX), "windows": Download(WINDOWS)}).version == "1.26.71.1"


def test_bds_builds_must_agree_across_platforms() -> None:
    with pytest.raises(ValueError, match="differ"):
        bds({"linux": Download(LINUX), "windows": Download(WINDOWS.replace("71.1", "70.1"))})
