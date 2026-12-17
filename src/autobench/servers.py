"""Server kinds: install, configure, launch, console and stop."""

import hashlib
import json
import os
import queue
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Self

import tomli_w

from autobench.model import Arm, Files, Server, merge
from autobench.resolve import ENDSTONE_MINECRAFT_VERSION, Package, hosted_bds, requirement, run, sha256

BDS_EXECUTABLE = "bedrock_server"
# The BDS download host refuses urllib's own User-Agent.
USER_AGENT = "autobench"
PACK = Path("pack/autobench")
CACHE = Path("cache")
READY_LINE = "Server started."
READY_TIMEOUT = 300
STOP_TIMEOUT = 60
POLL_SECONDS = 1


def poll[T](what: str, check: Callable[[], T], timeout: float) -> T:
    """`check`'s first true result, polled until `timeout` seconds pass; `what` names the wait."""
    deadline = time.monotonic() + timeout
    while not (result := check()):
        if time.monotonic() > deadline:
            raise TimeoutError(f"no {what} in {timeout} s")
        time.sleep(POLL_SECONDS)
    return result


def locked(lock: Sequence[Package], name: str) -> Package:
    [package] = [p for p in lock if p.name == name]
    return package


def download_name(package: Package) -> str:
    """The file name of a package's download URL, immutable per build, under which it is cached."""
    return package.url.rpartition("/")[2]


def fetch(package: Package, cache: Path) -> str:
    """Download a package into `cache` unless it is there; returns its sha256, checked against the lock's."""
    path = cache / download_name(package)
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        request = urllib.request.Request(package.url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request) as response, partial.open("wb") as f:
            shutil.copyfileobj(response, f)
        partial.replace(path)
    with path.open("rb") as f:
        sha256 = hashlib.file_digest(f, "sha256").hexdigest()
    if sha256 != package.hashes.get("sha256", sha256):
        raise ValueError(f"{package.url}: sha256 {sha256}, locked {package.hashes['sha256']}")
    return sha256


def install_bds(package: Package, cache: Path, directory: Path) -> Path:
    """`directory` holding a fresh copy of a locked BDS build; returns its executable."""
    sha256 = fetch(package, cache)
    print(f"{package.name}: {package.url} sha256 {sha256}")
    with zipfile.ZipFile(cache / download_name(package)) as archive:
        archive.extractall(directory)
    executable = directory / BDS_EXECUTABLE
    executable.chmod(0o755)
    return executable


def write_properties(path: Path, values: Mapping[str, Any]) -> None:
    """Set `values` in a `.properties` file, in place where the key exists, appended where not."""
    pending = {key: str(value).lower() if isinstance(value, bool) else str(value) for key, value in values.items()}
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        key = line.partition("=")[0]
        lines.append(f"{key}={pending.pop(key)}" if key in pending else line)
    lines += [f"{key}={value}" for key, value in pending.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_properties(path: Path) -> dict[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))


def write_toml(path: Path, values: Mapping[str, Any]) -> None:
    path.write_text(tomli_w.dumps(values), encoding="utf-8")


WRITERS: dict[str, Callable[[Path, Mapping[str, Any]], None]] = {".properties": write_properties, ".toml": write_toml}


def configure(server: Server, parameters: Mapping[str, Any], directory: Path) -> None:
    """Write the server's fixed keys and the keys its parameters map to into its config files."""
    settings: Files = {
        name: {key: parameters[parameter] for parameter, key in keys.items()} for name, keys in server.settings.items()
    }
    for name, values in merge(server.config, settings).items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        WRITERS[path.suffix](path, values)


def level(directory: Path) -> Path:
    """The world directory of the server in `directory`."""
    return directory / "worlds" / read_properties(directory / "server.properties")["level-name"]


def install_pack(pack: Path, directory: Path) -> None:
    """Load the behaviour pack into the world the server in `directory` opens."""
    header = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))["header"]
    shutil.copytree(pack, directory / "behavior_packs" / pack.name)
    world = level(directory)
    world.mkdir(parents=True, exist_ok=True)
    packs = [{"pack_id": header["uuid"], "version": header["version"]}]
    (world / "world_behavior_packs.json").write_text(json.dumps(packs), encoding="utf-8")


def install_endstone(arm: Arm, lock: Sequence[Package], cache: Path, directory: Path) -> list[str]:
    """Endstone in its own venv over the BDS build it hosts, launched by its CLI as users do."""
    server = directory / "server"
    install_bds(locked(lock, hosted_bds(arm.name)), cache, server)
    venv = directory / "venv"
    scripts = venv / "bin"
    subprocess.run(["uv", "venv", "--python", sys.executable, venv], check=True)
    endstone = locked(lock, arm.name)
    if endstone.hashes and (found := sha256(Path(endstone.url))) != endstone.hashes["sha256"]:
        raise ValueError(f"{endstone.url}: sha256 {found}, locked {endstone.hashes['sha256']}")
    subprocess.run(["uv", "pip", "install", "--python", venv, requirement(endstone)], check=True)
    # The CLI installs BDS itself unless version.txt names the build this Endstone hosts.
    hosted = run(str(scripts / "python"), "-I", "-c", ENDSTONE_MINECRAFT_VERSION)
    (server / "version.txt").write_text(hosted, encoding="utf-8")
    return [str(scripts / "endstone"), "-y", "--server-folder", str(server), "--no-interactive"]


def install_vanilla(arm: Arm, lock: Sequence[Package], cache: Path, directory: Path) -> list[str]:
    return [str(install_bds(locked(lock, arm.name), cache, directory / "server"))]


KINDS: dict[str, Callable[[Arm, Sequence[Package], Path, Path], list[str]]] = {
    "bds": install_vanilla,
    "endstone": install_endstone,
}


def free_port() -> int:
    """A port the OS hands out, held by no socket, TIME_WAIT ones included."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def install(
    arm: Arm,
    server: Server,
    parameters: Mapping[str, Any],
    lock: Sequence[Package],
    cache: Path,
    directory: Path,
    port: int,
    world: Path | None = None,
) -> list[str]:
    """Install and configure an arm's server in a fresh `directory` on `port` and a copy of `world`; returns its
    command."""
    directory.mkdir(parents=True)
    command = KINDS[server.name](arm, lock, cache, directory)
    configure(server, {**parameters, "port": port, "port_v6": port}, directory / "server")
    if world:
        shutil.copytree(world, level(directory / "server"))
    install_pack(PACK, directory / "server")
    return command


class Exited(Exception):
    """The server exited before the console showed what was awaited."""


class Hung(Exception):
    """The server neither showed what was awaited nor exited in time."""


class Console:
    """A running server: its console lines, copied to `log`, and its input; killed on exit if running."""

    def __init__(self, command: Sequence[str], directory: Path, log: Path) -> None:
        self.process = subprocess.Popen(
            command,
            cwd=directory,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.reader = threading.Thread(target=self.read, args=(log,))
        self.reader.start()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()
        self.reader.join()

    def read(self, log: Path) -> None:
        with log.open("w", encoding="utf-8") as f:
            for line in self.process.stdout:
                f.write(line)
                self.lines.put(line)
        self.lines.put(None)

    def wait(self, what: str, match: Callable[[str], bool], timeout: float) -> str:
        """The first unread console line that `match`es, which shows `what`."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(deadline - time.monotonic(), 0))
            except queue.Empty:
                raise Hung(f"hung: no {what} in {timeout} s") from None
            if line is None:
                raise Exited(f"server exited with {self.process.wait()} before {what}")
            if match(line):
                return line

    def wait_for(self, text: str, timeout: float) -> None:
        self.wait(repr(text), lambda line: line.rstrip().endswith(text), timeout)

    def send(self, command: str) -> None:
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def stop(self) -> int:
        """Stop the server by its `stop` command; returns its exit code."""
        try:
            self.send("stop")
        except BrokenPipeError:
            raise Exited(f"server exited with {self.process.wait()} before stop") from None
        try:
            return self.process.wait(STOP_TIMEOUT)
        except subprocess.TimeoutExpired:
            raise Hung(f"hung: no exit in {STOP_TIMEOUT} s after stop") from None
