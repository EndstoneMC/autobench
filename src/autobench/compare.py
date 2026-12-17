"""Each arm over the baseline per block, t intervals on the log ratios, the experiment's gates and their report."""

import json
import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from scipy import stats

from autobench.model import EXPERIMENTS, MACHINES, SCENARIOS, Experiment, Gate, Machine, Scenario
from autobench.plan import LEVEL, repeats
from autobench.profiler import TRUSTED_UNWOUND
from autobench.resolve import sha256
from autobench.status import SERVER_FAULTS, Status

type Record = Mapping[str, Any]


@dataclass(frozen=True)
class Interval:
    """The geometric mean of per-block ratios and its t interval."""

    ratio: float
    low: float
    high: float


def interval(logs: Sequence[float]) -> Interval:
    """The t interval at LEVEL on the mean of `logs`, back-transformed to ratios."""
    bounds = stats.ttest_1samp(logs, 0).confidence_interval(LEVEL)
    return Interval(math.exp(statistics.fmean(logs)), math.exp(bounds.low), math.exp(bounds.high))


@dataclass(frozen=True)
class Comparison:
    """`arm` over the baseline in one metric of a scenario."""

    scenario: str
    metric: str
    arm: str
    logs: tuple[float, ...]

    @property
    def interval(self) -> Interval | None:
        return interval(self.logs) if len(self.logs) > 1 else None


def flatten(table: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, float]]:
    """Every number in nested `table`, by dotted path."""
    for key, value in table.items():
        if isinstance(value, Mapping):
            yield from flatten(value, f"{prefix}{key}.")
        elif value is not None:
            yield f"{prefix}{key}", value


def measures(run: Record, scenario: Scenario) -> dict[str, float]:
    """A run's numbers under the scenario's metrics, by dotted path from the phase."""
    return {path: value for path, value in flatten(run["phases"]) if scenario.lists(path)}


def blocks(runs: Sequence[Record]) -> list[dict[str, Record]]:
    """Each block's runs by arm, the warm-up run left out."""
    by_block: defaultdict[int, dict[str, Record]] = defaultdict(dict)
    for run in runs:
        if run["run"]["block"] is not None:
            by_block[run["run"]["block"]][run["arm"]["name"]] = run
    return [by_block[block] for block in sorted(by_block)]


def compare(scenario: Scenario, runs: Sequence[Record], arms: Sequence[str], baseline: str) -> Iterator[Comparison]:
    """Every arm over `baseline` in every metric the scenario lists, from the blocks without an invalid run."""
    kept = [block for block in blocks(runs) if all(run["status"] != Status.INVALID for run in block.values())]
    for arm in arms:
        pairs = [
            (measures(block[arm], scenario), measures(block[baseline], scenario))
            for block in kept
            if all(block.get(name, {}).get("status") == Status.PASSED for name in (arm, baseline))
        ]
        for path in dict.fromkeys(path for _, b in pairs for path in b):
            logs = tuple(math.log(a[path] / b[path]) for a, b in pairs if path in a and path in b)
            yield Comparison(scenario.name, path, arm, logs)


def check(gate: Gate, logs: Sequence[float], faults: Mapping[str, int], planned: int) -> list[str]:
    """Why a gate fails, if it does: a fault of either arm, fewer blocks with a ratio than its plan needs, or its
    interval outside its bounds."""
    reasons = [f"{arm} failed or crashed in {count} runs" for arm, count in faults.items() if count]
    if len(logs) < planned:
        return [*reasons, f"too few blocks: {len(logs)} with a ratio, {planned} planned"]
    bounds = interval(logs)
    if gate.at_least is not None and bounds.low < gate.at_least:
        reasons.append(f"lower bound {bounds.low:.3f} under {gate.at_least}")
    if gate.at_most is not None and bounds.high > gate.at_most:
        reasons.append(f"upper bound {bounds.high:.3f} over {gate.at_most}")
    return reasons


def profiles(scenario: str, session: Sequence[Record], arms: Sequence[str]) -> Iterator[dict[str, Any]]:
    """Per profiled arm, each function's ms per tick as the mean over its passed blocks' trusted profiles, with its
    standard error, and the range of every profile's unwound and named shares."""
    for arm in arms:
        runs = [run for run in session if run["arm"]["name"] == arm and run["run"]["block"] is not None]
        found = [run["profile"] for run in runs if run["status"] == Status.PASSED and "profile" in run]
        if not found:
            continue
        trusted = [profile for profile in found if profile["unwound"] >= TRUSTED_UNWOUND]
        rows = {}
        for name in dict.fromkeys(name for profile in trusted for name in profile["functions"]):
            cells = [profile["functions"].get(name, {"ms": 0.0, "se": 0.0}) for profile in trusted]
            se = math.sqrt(sum(cell["se"] ** 2 for cell in cells)) / len(cells)
            rows[name] = {"ms": statistics.fmean(cell["ms"] for cell in cells), "se": se}
        yield {
            "scenario": scenario,
            "arm": arm,
            "runs": len(found),
            "trusted": len(trusted),
            "ms": statistics.fmean(profile["ms"] for profile in trusted) if trusted else None,
            "unwound": shares(found, "unwound"),
            "named": shares(found, "named"),
            "functions": dict(sorted(rows.items(), key=lambda item: -item[1]["ms"])),
        }


def shares(profiles: Sequence[Record], share: str) -> tuple[float, float]:
    """The lowest and highest of a share over the profiles."""
    return min(profile[share] for profile in profiles), max(profile[share] for profile in profiles)


def registered(directory: Path, entry: Record) -> None:
    """Raise unless the file the runs record still has the hash they record."""
    if (now := sha256(directory / f"{entry['name']}.toml")) != entry["sha256"]:
        raise ValueError(f"{directory / entry['name']}.toml is {now}, the runs record {entry['sha256']}")


def read_session(directory: Path) -> list[Record]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("*/run.json"))]


def report(sessions: Sequence[Path]) -> dict[str, Any]:
    """The comparisons and gate verdicts of an experiment's sessions, one per scenario, as their files hold them."""
    runs = [read_session(directory) for directory in sessions]
    entries = {run["experiment"]["sha256"]: run["experiment"] for session in runs for run in session}
    if len(entries) > 1:
        raise ValueError(f"sessions of {len(entries)} experiment files")
    [entry] = entries.values()
    cpus = {run["machine"]["cpu"] for session in runs for run in session}
    if len(cpus) > 1:
        raise ValueError(f"sessions on {len(cpus)} CPU models: {sorted(cpus)}")
    [cpu] = cpus
    [machine_entry] = {run["machine"]["sha256"]: run["machine"] for session in runs for run in session}.values()
    registered(MACHINES, machine_entry)
    machine = Machine.load(MACHINES / f"{machine_entry['name']}.toml")
    registered(EXPERIMENTS, entry)
    experiment = Experiment.load(EXPERIMENTS / f"{entry['name']}.toml")
    names = [arm.name for arm in experiment.arms]
    arms = [name for name in names if name != experiment.baseline]
    summaries, comparisons, faults, profiled = [], [], {}, []
    for session in runs:
        registered(SCENARIOS, session[0]["scenario"])
        scenario = Scenario.load(SCENARIOS / f"{session[0]['scenario']['name']}.toml")
        statuses = {name: Counter(run["status"] for run in session if run["arm"]["name"] == name) for name in names}
        faults[scenario.name] = {name: sum(statuses[name][s] for s in SERVER_FAULTS) for name in names}
        summaries.append(
            {
                "scenario": scenario.name,
                "blocks": len(blocks(session)),
                "statuses": {name: dict(counts) for name, counts in statuses.items()},
            }
        )
        comparisons += compare(scenario, session, arms, experiment.baseline)
        profiled += profiles(scenario.name, session, names)
    if len(faults) < len(summaries):
        raise ValueError("one session per scenario")
    found = {(c.scenario, c.metric, c.arm): c.logs for c in comparisons}
    gates = []
    for gate in experiment.gates:
        sides = {name: faults.get(gate.scenario, {}).get(name, 0) for name in (gate.arm, experiment.baseline)}
        logs = found.get((gate.scenario, gate.metric, gate.arm), ())
        sd = statistics.stdev(logs) if len(logs) > 1 else None
        planned = repeats(gate, machine.pilot[gate.scenario][gate.metric], len(experiment.gates))
        reasons = check(gate, logs, sides, planned)
        gates.append(asdict(gate) | {"cpu": cpu, "sd": sd, "planned": planned, "reasons": reasons})
    return {
        "experiment": entry | {"question": experiment.question},
        "baseline": experiment.baseline,
        "cpu": cpu,
        "sessions": summaries,
        "comparisons": [
            {
                "scenario": c.scenario,
                "metric": c.metric,
                "arm": c.arm,
                "ratios": [math.exp(log) for log in c.logs],
                "interval": c.interval and asdict(c.interval),
            }
            for c in comparisons
        ],
        "gates": gates,
        "profiles": profiled,
        "passed": not any(gate["reasons"] for gate in gates),
    }


METHOD = """\
- Unit: a block, which runs every arm once, in a random order, on one runner VM. Each arm's ratio to the baseline
  is taken within a block, so the pairing controls for the VM. The ratio differs between CPU models, so one report
  holds one CPU model and its verdicts hold for that model.
- Estimate: the geometric mean of the per-block ratios. Interval: {level:.0%} t interval on the mean log ratio,
  df = blocks - 1, back-transformed.
- Assumptions: the per-block log ratios are independent and normal with one variance; every run is a fresh server
  process and world; the warm-up run of each session is left out; no run is dropped as an outlier.
- A run is `failed` or `crashed` whenever the server is at fault, even with the harness unhealthy too. Such a run
  of the arm or the baseline, the warm-up included, fails every gate on that arm. A block with an `invalid` run
  (the harness or the runner unhealthy, the server not at fault) is void and left out, which assumes the harness's
  health is unrelated to the ratio. A gate needs ratios from as many blocks as its plan needs at the machine file's
  pilot sd; the experiment runs more blocks to spare void ones.
- Gates come only from the experiment file whose sha256 every run records, fixed before the runs. A gate passes
  when its interval lies within its bounds, each bound a one-sided test at {tail:.1%}. The experiment passes when
  every gate passes, an intersection-union test that needs no multiplicity correction.
"""


def row(*cells: object) -> str:
    return "| " + " | ".join(map(str, cells)) + " |"


def table(*header: str) -> list[str]:
    return [row(*header), row(*["---"] * len(header))]


def markdown(result: Mapping[str, Any]) -> str:
    """The report as Markdown."""
    experiment, gates = result["experiment"], result["gates"]
    passed = sum(not gate["reasons"] for gate in gates)
    lines = [
        f"# {experiment['name']}: {passed} of {len(gates)} gates passed",
        "",
        f"{experiment['question']} Experiment file sha256 `{experiment['sha256']}`; baseline `{result['baseline']}`; "
        f"CPU {result['cpu']}.",
        "",
        "## Method",
        "",
        METHOD.format(level=LEVEL, tail=(1 - LEVEL) / 2),
        "## Sessions",
        "",
        *table("scenario", "blocks", "runs by status"),
    ]
    for session in result["sessions"]:
        statuses = "; ".join(
            f"{arm}: " + ", ".join(f"{count} {status}" for status, count in counts.items())
            for arm, counts in session["statuses"].items()
        )
        lines.append(row(session["scenario"], session["blocks"], statuses))
    lines += ["", f"## Ratios to {result['baseline']}", ""]
    lines += table("scenario", "metric", "arm", "ratio", f"{LEVEL:.0%} interval", "blocks")
    for c in result["comparisons"]:
        bounds = c["interval"]
        estimate = [f"{bounds['ratio']:.3f}", f"{bounds['low']:.3f} to {bounds['high']:.3f}"] if bounds else ["", ""]
        lines.append(row(c["scenario"], c["metric"], c["arm"], *estimate, len(c["ratios"])))
    lines += [
        "",
        "## Gates",
        "",
        *table("scenario", "metric", "arm", "CPU", "at least", "at most", "sd of log ratios", "verdict"),
    ]
    for gate in gates:
        verdict = "; ".join(gate["reasons"]) or "passed"
        bounds = (gate[bound] or "" for bound in ("at_least", "at_most"))
        sd = "" if gate["sd"] is None else f"{gate['sd']:.4f}"
        lines.append(row(gate["scenario"], gate["metric"], gate["arm"], gate["cpu"], *bounds, sd, verdict))
    for profile in result["profiles"]:
        thread = "" if profile["ms"] is None else f" The tick thread took {profile['ms']:.3f} ms per tick under perf."
        lines += [
            "",
            f"## Profile of {profile['arm']} in {profile['scenario']}",
            "",
            f"Inclusive CPU ms per tick of the tick thread's named functions under perf, in a window after the "
            f"measured one. {profile['trusted']} of {profile['runs']} runs have at least {TRUSTED_UNWOUND:.0%} of "
            f"their samples unwound to the thread's entry, and only those count; unwound {span(profile['unwound'])}, "
            f"named {span(profile['named'])} of the unwound.{thread}",
            "",
            *table("function", "ms per tick", "se"),
        ]
        lines += [
            row(f"`{name}`", f"{cell['ms']:.3f}", f"{cell['se']:.3f}") for name, cell in profile["functions"].items()
        ]
    return "\n".join(lines) + "\n"


def span(shares: Sequence[float]) -> str:
    low, high = shares
    return f"{low:.1%}" if low == high else f"{low:.1%} to {high:.1%}"
