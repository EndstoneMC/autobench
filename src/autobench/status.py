"""How a run ended, attributed to the server, the harness or the runner."""

from enum import StrEnum


class Status(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    INVALID = "invalid"
    CRASHED = "crashed"


type Faults = dict[Status, list[str]]

# A crash is the server's whatever the harness did; an unhealthy harness voids every other fault it saw.
PRECEDENCE = (Status.CRASHED, Status.INVALID, Status.FAILED)


def judge(faults: Faults) -> Status:
    return next((status for status in PRECEDENCE if faults.get(status)), Status.PASSED)
