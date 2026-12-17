"""Latest versions of the servers and libraries a benchmark runs."""

import json
import re
import subprocess
import tomllib
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

# Mojang's links API refuses clients that do not present a browser User-Agent.
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
MOJANG_LINKS = "https://net-secondary.web.minecraft-services.net/api/v1.0/download/links"
MOJANG_DOWNLOAD_TYPES = {"linux": "serverBedrockLinux", "windows": "serverBedrockWindows"}
BEDROCK_SERVER_DATA = "https://raw.githubusercontent.com/EndstoneMC/bedrock-server-data/v2/release"
ENDSTONE_SYMBOL_CONFIG = "https://raw.githubusercontent.com/EndstoneMC/endstone/v{version}/scripts/configs/linux.toml"
LIBRARIES = {
    "bedrock-protocol": "pypi:bedrock-protocol",
    "nethernet": "git:https://github.com/EndstoneMC/nethernet-python#main",
}


@dataclass(frozen=True)
class Download:
    url: str
    sha256: str | None = None


@dataclass(frozen=True)
class Release:
    version: str
    downloads: Mapping[str, Download] = field(default_factory=dict)
    pins: Mapping[str, "Release"] = field(default_factory=dict)


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT})) as response:
        return response.read()


def fetch_json(url: str) -> Any:
    return json.loads(fetch(url))


def build_of(url: str) -> str:
    """The four-part BDS build named in a download URL."""
    if match := re.fullmatch(r".*/bedrock-server-(\d+\.\d+\.\d+\.\d+)\.zip", url):
        return match[1]
    raise ValueError(f"no BDS build in {url}")


def bds(downloads: Mapping[str, Download]) -> Release:
    builds = {build_of(download.url) for download in downloads.values()}
    if len(builds) != 1:
        raise ValueError(f"BDS builds differ by platform: {sorted(builds)}")
    return Release(builds.pop(), downloads)


def mojang() -> Release:
    """The latest stable BDS."""
    links = {link["downloadType"]: link["downloadUrl"] for link in fetch_json(MOJANG_LINKS)["result"]["links"]}
    return bds({platform: Download(links[kind]) for platform, kind in MOJANG_DOWNLOAD_TYPES.items()})


def pypi(package: str) -> Release:
    return Release(fetch_json(f"https://pypi.org/pypi/{package}/json")["info"]["version"])


def git(remote: str) -> Release:
    """The head commit of `<url>#<branch>`."""
    url, _, branch = remote.rpartition("#")
    output = subprocess.run(
        ["git", "ls-remote", url, f"refs/heads/{branch}"], capture_output=True, text=True, check=True
    ).stdout
    return Release(output.split()[0])


def endstone() -> Release:
    """The latest Endstone and the BDS build it targets."""
    version = pypi("endstone").version
    target = tomllib.loads(fetch(ENDSTONE_SYMBOL_CONFIG.format(version=version)).decode())["version"]
    binaries = fetch_json(f"{BEDROCK_SERVER_DATA}/{target}/metadata.json")["binary"]
    downloads = {platform: Download(binary["url"], binary["sha256"]) for platform, binary in binaries.items()}
    return Release(version, pins={"bds": bds(downloads)})


SOURCES: dict[str, Callable[..., Release]] = {"mojang": mojang, "endstone": endstone, "pypi": pypi, "git": git}


def resolve(spec: str) -> Release:
    """The latest release of a source spec, `<source>` or `<source>:<argument>`."""
    source, _, argument = spec.partition(":")
    return SOURCES[source](argument) if argument else SOURCES[source]()
