"""How a run ended, attributed to the server, the harness or the runner."""

from enum import StrEnum


class Status(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    INVALID = "invalid"
    CRASHED = "crashed"


type Faults = dict[Status, list[str]]

# Every fault of the server outranks an unhealthy harness, so a server fault never turns into a void block.
PRECEDENCE = (Status.CRASHED, Status.FAILED, Status.INVALID)


def judge(faults: Faults) -> Status:
    return next((status for status in PRECEDENCE if faults.get(status)), Status.PASSED)


# Faults of the code under test; an invalid run is reported but says nothing about the code.
SERVER_FAULTS = frozenset({Status.FAILED, Status.CRASHED})
