"""The bot fleet: reads the server's ping, splits the bots over worker processes and sums their events."""

import json
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import bedrock_protocol as bp

from autobench.bot.worker import Share
from autobench.model import FlightPath, Machine, Server

# Any routable address: connecting a UDP socket sends nothing and picks the outbound interface.
ROUTE_PROBE = ("192.0.2.1", 9)
PING_TIMEOUT = 30
PING_POLL_SECONDS = 1


def outbound_address() -> str:
    """This machine's address on its default route, so bots reach the server off loopback."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(ROUTE_PROBE)
        return s.getsockname()[0]


def ping(target: str) -> dict[str, Any]:
    """The server's `GET /v1/join` answer, empty until it publishes its status; refuses a protocol without a codec."""
    deadline = time.monotonic() + PING_TIMEOUT
    while not (body := urllib.request.urlopen(f"http://{target}/v1/join").read()):
        if time.monotonic() > deadline:
            raise TimeoutError(f"{target} published no status in {PING_TIMEOUT} s")
        time.sleep(PING_POLL_SECONDS)
    answer = json.loads(body)
    if bp.ProtocolVersion.get(answer["protocol"]) is None:
        raise ValueError(f"no bedrock-protocol codec for protocol {answer['protocol']} ({answer['version']})")
    return answer


def record(process: subprocess.Popen[str], path: Path, joined: Callable[[int], None]) -> None:
    """Copy a worker's events to `path`, calling `joined` with each bot that joins."""
    with path.open("w", encoding="utf-8") as out:
        for line in process.stdout:
            out.write(line)
            if (event := json.loads(line))["event"] == "joined":
                joined(event["bot"])


def fly(
    target: str,
    players: int,
    machine: Machine,
    server: Server,
    seed: int,
    view_distance: int,
    path: FlightPath,
    seconds: float,
    directory: Path,
    joined: Callable[[int], None],
) -> list[Path]:
    """Fly `players` bots against `target` for `seconds`, calling `joined` per bot; returns the event files."""
    workers = machine.bot_cpus
    if players > workers * machine.bots_per_worker:
        raise ValueError(f"{players} bots exceed {workers} workers of {machine.bots_per_worker}")
    answer = ping(target)
    concurrency = server.join_concurrency and max(server.join_concurrency // workers, 1)
    events = [directory / f"bots-{w}.jsonl" for w in range(workers)]
    lock = threading.Lock()

    def placed(bot: int) -> None:
        with lock:
            joined(bot)

    processes = []
    readers = []
    for w, events_path in enumerate(events):
        first, last = w * players // workers, (w + 1) * players // workers
        share = Share(
            w,
            target,
            answer["protocol"],
            answer["version"],
            seed,
            first,
            last - first,
            view_distance,
            path,
            seconds,
            concurrency,
        )
        command = [sys.executable, "-m", "autobench.bot.worker", json.dumps(asdict(share))]
        process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        readers.append(threading.Thread(target=record, args=(process, events_path, placed)))
        readers[-1].start()
        processes.append(process)
    for process, reader in zip(processes, readers, strict=True):
        reader.join()
        if code := process.wait():
            raise RuntimeError(f"bot worker exited with {code}")
    return events


def summary(events: list[Path]) -> dict[str, Any]:
    """Joins, losses, ready views and bot CPU per bot-second over the fleet's events."""
    lines = [json.loads(line) for path in events for line in path.read_text(encoding="utf-8").splitlines()]
    workers = [line for line in lines if line["event"] == "worker"]
    bot_seconds = sum(line["bots"] * line["seconds"] for line in workers)
    return {
        "joined": sum(line["event"] == "joined" for line in lines),
        "lost": Counter(f"{line['cause']}@{line['stage']}" for line in lines if line["event"] == "lost"),
        "ready": len({line["bot"] for line in lines if line["event"] == "view"}),
        "cpu_ms_per_bot_s": 1000 * sum(line["cpu_s"] for line in workers) / bot_seconds if bot_seconds else None,
        "lag_max_ms": max((line["lag_max_ms"] for line in workers), default=None),
    }
