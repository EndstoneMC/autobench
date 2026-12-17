"""Server kinds: install, configure, launch, console and stop."""

import hashlib
import os
import platform
import queue
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Self

import tomli_w

from autobench.model import Arm, Files, Platform, Server, merge
from autobench.resolve import ENDSTONE_MINECRAFT_VERSION, Package, hosted_bds, run

PLATFORM = Platform(platform.system().lower())
BDS_EXECUTABLE = {Platform.LINUX: "bedrock_server", Platform.WINDOWS: "bedrock_server.exe"}[PLATFORM]
VENV_SCRIPTS = {Platform.LINUX: "bin", Platform.WINDOWS: "Scripts"}[PLATFORM]
# The BDS download host refuses urllib's own User-Agent.
BROWSER_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0"
READY_LINE = "Server started."
READY_TIMEOUT = 300
STOP_TIMEOUT = 60


def locked(lock: Sequence[Package], name: str) -> int:
    """The index of `name`'s entry for this platform in `lock`."""
    [index] = [i for i, p in enumerate(lock) if p.name == name and p.platform in (None, PLATFORM)]
    return index


def fetch(lock: list[Package], name: str, cache: Path) -> Path:
    """The cached download of a locked package, by sha256; a hash the lock lacks is recorded into it."""
    index = locked(lock, name)
    package = lock[index]
    sha256 = package.hashes.get("sha256")
    if sha256 and (cache / f"{sha256}.zip").exists():
        return cache / f"{sha256}.zip"
    cache.mkdir(parents=True, exist_ok=True)
    partial = cache / f"{name}.partial"
    digest = hashlib.sha256()
    request = urllib.request.Request(package.url, headers={"User-Agent": BROWSER_USER_AGENT})
    with urllib.request.urlopen(request) as response, partial.open("wb") as f:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            f.write(chunk)
    if sha256 and digest.hexdigest() != sha256:
        raise ValueError(f"{package.url}: sha256 {digest.hexdigest()}, locked {sha256}")
    lock[index] = replace(package, hashes={**package.hashes, "sha256": digest.hexdigest()})
    return partial.replace(cache / f"{digest.hexdigest()}.zip")


def install_bds(lock: list[Package], name: str, cache: Path, directory: Path) -> Path:
    """`directory` holding a fresh copy of a locked BDS build; returns its executable."""
    with zipfile.ZipFile(fetch(lock, name, cache)) as archive:
        archive.extractall(directory)
    executable = directory / BDS_EXECUTABLE
    executable.chmod(0o755)
    return executable


def write_properties(path: Path, values: Mapping[str, Any]) -> None:
    """Set `values` in a `.properties` file, in place where the key exists, appended where not."""
    pending = {key: str(value).lower() if isinstance(value, bool) else str(value) for key, value in values.items()}
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        key = line.partition("=")[0]
        lines.append(f"{key}={pending.pop(key)}" if key in pending else line)
    lines += [f"{key}={value}" for key, value in pending.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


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


def install_endstone(arm: Arm, lock: list[Package], cache: Path, directory: Path) -> list[str]:
    """Endstone in its own venv over the BDS build it hosts, launched by its CLI as users do."""
    server = directory / "server"
    install_bds(lock, hosted_bds(arm.name), cache, server)
    venv = directory / "venv"
    scripts = venv / VENV_SCRIPTS
    subprocess.run(["uv", "venv", "--python", sys.executable, venv], check=True)
    version = lock[locked(lock, arm.name)].version
    subprocess.run(["uv", "pip", "install", "--python", venv, f"endstone=={version}"], check=True)
    # The CLI installs BDS itself unless version.txt names the build this Endstone hosts.
    hosted = run(str(scripts / "python"), "-I", "-c", ENDSTONE_MINECRAFT_VERSION)
    (server / "version.txt").write_text(hosted, encoding="utf-8")
    return [str(scripts / "endstone"), "--server-folder", str(server), "--no-interactive"]


def install_vanilla(arm: Arm, lock: list[Package], cache: Path, directory: Path) -> list[str]:
    return [str(install_bds(lock, arm.name, cache, directory / "server"))]


KINDS: dict[str, Callable[[Arm, list[Package], Path, Path], list[str]]] = {
    "bds": install_vanilla,
    "endstone": install_endstone,
}


def install(
    arm: Arm, server: Server, parameters: Mapping[str, Any], lock: list[Package], cache: Path, directory: Path
) -> list[str]:
    """Install and configure an arm's server in a fresh `directory`; returns its launch command."""
    directory.mkdir(parents=True)
    command = KINDS[server.name](arm, lock, cache, directory)
    configure(server, parameters, directory / "server")
    return command


def kill_tree(pid: int) -> None:
    if PLATFORM is Platform.WINDOWS:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)])
    else:
        os.killpg(pid, signal.SIGKILL)


class Console:
    """A running server: its console lines, copied to `log`, and its command input; killed on exit if still running."""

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
            kill_tree(self.process.pid)
            self.process.wait()
        self.reader.join()

    def read(self, log: Path) -> None:
        with log.open("w", encoding="utf-8") as f:
            for line in self.process.stdout:
                f.write(line)
                self.lines.put(line)
        self.lines.put(None)

    def wait_for(self, text: str, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(deadline - time.monotonic(), 0))
            except queue.Empty:
                raise TimeoutError(text) from None
            if line is None:
                raise RuntimeError(f"server exited with {self.process.wait()} before {text!r}")
            if line.rstrip().endswith(text):
                return

    def send(self, command: str) -> None:
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def stop(self) -> int:
        """Stop the server by its `stop` command; returns its exit code."""
        self.send("stop")
        return self.process.wait(STOP_TIMEOUT)


def boot(command: Sequence[str], directory: Path) -> int:
    """Launch a server, wait until it accepts players and stop it; returns its exit code."""
    with Console(command, directory / "server", directory / "server.log") as console:
        console.wait_for(READY_LINE, READY_TIMEOUT)
        return console.stop()
