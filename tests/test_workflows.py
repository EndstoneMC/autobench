import re
from pathlib import Path

CELL = Path(__file__).parent.parent / ".github" / "workflows" / "cell.yml"


def test_only_the_last_attempt_fails_a_cell_on_another_cpu() -> None:
    text = CELL.read_text(encoding="utf-8")
    last = max(int(n) for n in re.findall(r"^  attempt-(\d+):", text, re.MULTILINE))
    assert re.findall(r"github\.job != 'attempt-(\d+)'", text) == [str(last)]
