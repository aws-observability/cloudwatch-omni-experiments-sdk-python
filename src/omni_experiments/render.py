# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plain-text output for ``experiments get / list / start / wait`` (JSON output needs no help).

Verdict first, as for ``run``: the line a person or a log scraper reads
first says how the run ended.

Every value comes from the service, and some are other people's text (an experiment's name, a
run's id), so each function makes its input safe to show first (see ``_terminal.py``).
"""

from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal
from typing import TYPE_CHECKING, Any, TypeGuard

from omni_experiments._terminal import escape, safe
from omni_experiments.targets import describe_config, describe_definition
from omni_experiments.wire import dataset_config

if TYPE_CHECKING:
    from collections.abc import Sequence

    from omni_experiments.types import JsonDict


def _when(value: Any) -> str:
    if value is None:
        return "-"
    iso = getattr(value, "isoformat", None)
    return str(iso(timespec="seconds")) if callable(iso) else str(value)


def _half_up(value: float, places: int) -> str:
    """``value`` to ``places`` decimals, rounded half up, as the service writes verdict reasons."""
    return f"{Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP):f}"


def _percent(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "-"
    return _half_up(float(value) * 100, 0) + "%"


def progress_line(run: JsonDict) -> str | None:
    """A hosted run's AgentCore batch-evaluation progress, or None when it has none."""
    run = safe(run)
    batch = run.get("batchEvaluation")
    if not isinstance(batch, dict) or batch.get("totalSessions") is None:
        return None
    parts = [
        f"{batch.get('sessionsCompleted', 0)}/{batch['totalSessions']} sessions done",
        f"{batch.get('sessionsInProgress', 0)} in progress",
    ]
    for key, label in (("sessionsFailed", "failed"), ("sessionsIgnored", "ignored")):
        if batch.get(key):
            parts.append(f"{batch[key]} {label}")
    return ", ".join(parts)


def run_lines(run: JsonDict) -> list[str]:
    """The details of a run that the verdict line leaves out."""
    run = safe(run)
    lines = [f"status {run['status']}  source {run.get('source', '-')}"]
    if run.get("role") == "CONTROL":
        # A live control's run: compared with, never judged.
        lines.append(f"live control of run {run.get('targetRunId') or '-'} (no verdict)")
    elif run.get("controlRunId"):
        live = "target" in (run.get("control") or {})
        lines.append(f"control run {run['controlRunId']}" + (" (live control)" if live else ""))
    if run.get("description"):
        lines.append(f"description {run['description']}")
    target = describe_config(run.get("target"))
    if target:
        lines.append(f"target {target}")
    dataset = run.get("dataset") or {}
    if dataset:
        parts: list[str] = []
        named = dataset_name(dataset.get("source"), dataset.get("id"), dataset.get("name"))
        if named != "-":
            parts.append(named)
        if dataset.get("caseCount") is not None:
            parts.append(f"{dataset['caseCount']} cases")
        if dataset.get("version"):
            parts.append(f"version {dataset['version']}")
        if parts:
            lines.append("dataset " + ", ".join(parts))
    evaluators = evaluators_text(run.get("evaluators"))
    if evaluators:
        lines.append(f"evaluators {evaluators}")
    lines.append(
        f"started {_when(run.get('startedAt'))}  completed {_when(run.get('completedAt'))}"
    )
    progress = progress_line(run)
    if progress and run["status"] not in ("COMPLETED", "DID_NOT_FINISH"):
        lines.append(f"progress: {progress}")
    summary = run.get("summary") or {}
    if summary:
        counts = [
            f"{summary[k]} {label}"
            for k, label in (
                ("passed", "passed"),
                ("failed", "failed"),
                ("completed", "completed (no rule)"),
                ("targetError", "agent errors"),
                ("timedOut", "timed out"),
                ("notScored", "not scored"),
                ("notRun", "not run"),
            )
            if summary.get(k)
        ]
        total = summary.get("casesTotal", "?")
        lines.append(f"cases: {total} total" + (", " + ", ".join(counts) if counts else ""))
        if summary.get("passRate") is not None:
            lines.append(f"pass rate {_percent(summary['passRate'])}")
    for metric in run.get("metrics") or []:
        stats = [
            f"{label} {metric[key]:.2f}"
            for key, label in (("average", "avg"), ("min", "min"), ("max", "max"))
            if isinstance(metric.get(key), (int, float))
        ]
        lines.append(
            f"  {metric['evaluatorId']}: "
            + (", ".join(stats) if stats else "no numeric scores")
            + f", {metric.get('scoredCount', 0)} scored"
        )
    checks = run.get("checks") or []
    if checks:
        lines.append("checks:")
        lines += [f"  {check_line(c)}" for c in checks]
    stats = run.get("traceStats")
    if isinstance(stats, dict) and stats:
        lines += trace_stats_lines(stats)
    return lines


# The trace stats' metrics, as `get` names them, in the service's order.
_TRACE_METRICS = (
    ("MODEL_CALLS", "model calls"),
    ("TOOL_CALLS", "tool calls"),
    ("INPUT_TOKENS", "input tokens"),
    ("OUTPUT_TOKENS", "output tokens"),
    ("TURN_LATENCY_MS", "turn latency"),
    ("FAILED", "cases with a failure"),
)


SPANS_NOT_FOUND_HINT = (
    "no agent spans were found for the cases read. The spans must be in CloudWatch, carry the "
    "experiment's service name and, for a run reported with `experiments run`, its environment "
    "exactly as the spans have it (deployment.environment.name; for example "
    "bedrock-agentcore:default), and be from no more than 7 days before the run"
)


def trace_stats_pending_hint(experiment_id: str, run_id: str) -> str:
    """The line after a run that just ended: its trace stats come after it ends.

    Not "PENDING": a run stopped from elsewhere may already have them.
    """
    return (
        "trace stats: collected after the run ends, usually within a few minutes; "
        f"see them with: experiments get {escape(experiment_id)} {escape(run_id)}"
    )


def trace_stats_lines(stats: JsonDict) -> list[str]:
    """What the service read from the run's spans (``traceStats``): its state, then for AVAILABLE
    the coverage, models, tools and prompts, and each metric's mean, p50 and p90 per case (for
    FAILED, the share of cases).

    PENDING has no numbers yet (usually a few minutes after the run ends); UNAVAILABLE says why.
    """
    status = stats.get("status") or "-"
    if status == "PENDING":
        # Collected after the run ends: say when, so a PENDING right after a run isn't read as stuck.
        return ["trace stats PENDING: collected after the run ends, usually within a few minutes"]
    if status != "AVAILABLE":
        reason = stats.get("statusReason")
        lines = [f"trace stats {status}" + (f" ({reason})" if reason else "")]
        if reason == "SPANS_NOT_FOUND":
            # The service's one reason for several causes (SS-B01, SS-B11, SS-B18): name them here.
            lines.append(f"  {SPANS_NOT_FOUND_HINT}")
        return lines
    read, with_spans = stats.get("casesRead"), stats.get("casesWithSpans")
    head = "trace stats AVAILABLE"
    if _is_count(read) and _is_count(with_spans):
        head += f": {with_spans} of {read} cases had spans"
        if with_spans < read:
            head += " (partial: the rest had none)"
    if stats.get("sampled"):
        head += ", a sample of the run's cases"
    lines = [head]
    for attribute in _entries(stats.get("attributes")):
        name = attribute.get("name")
        values = [v for v in _entries(attribute.get("values")) if v.get("value") not in (None, "")]
        distinct = attribute.get("distinct")
        if not _is_count(distinct):
            distinct = len(values)
        if not isinstance(name, str) or not distinct:
            continue  # nothing to show: an agent that called no tools has no tools
        if name == "SYSTEM_INSTRUCTIONS":
            # Hashes, not text: say how many distinct prompts, never the hash as if it were content.
            lines.append(f"  prompts: {distinct} distinct")
            continue
        label = {"MODEL": "models", "TOOL_NAME": "tools"}.get(name, name.lower())
        if not values:
            lines.append(f"  {label}: {distinct} distinct")
            continue
        shown = ", ".join(
            f"{v['value']}" + (f" ({v['cases']})" if _is_count(v.get("cases")) else "")
            for v in values
        )
        more = distinct - len(values)
        lines.append(f"  {label}: {shown}" + (f", and {more} more" if more > 0 else ""))
    by_name = {
        m["name"]: m for m in _entries(stats.get("metrics")) if isinstance(m.get("name"), str)
    }
    for key, label in _TRACE_METRICS:
        metric = by_name.get(key)
        if not metric or _trace_number(key, metric.get("mean")) == "-":
            continue
        if key == "FAILED":
            # 1 or 0 per case, so its mean is the share of cases: p50 and p90 would only say 0% or 100%.
            lines.append(f"  {label}: {_trace_number(key, metric.get('mean'))}")
            continue
        numbers = [_trace_number(key, metric.get(k)) for k in ("mean", "p50", "p90")]
        lines.append(f"  {label}: mean {numbers[0]}, p50 {numbers[1]}, p90 {numbers[2]} (per case)")
    return lines


def _entries(value: Any) -> list[JsonDict]:
    """The dicts in a list from the service; anything else (a malformed member) is left out."""
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _is_count(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _trace_number(metric: str, value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "-"
    try:
        value = float(value)
    except OverflowError:
        return "-"
    if not math.isfinite(value):
        return "-"
    if metric == "FAILED":
        return _percent(value)
    if metric == "TURN_LATENCY_MS":
        return f"{value / 1000:.2f} s"
    return f"{value:,.1f}" if value % 1 else f"{value:,.0f}"


def dataset_name(source: Any, dataset_id: Any, name: Any) -> str:
    """A run's dataset: ``AGENTCORE ds-1``, or ``FILE smoke.jsonl``, or ``-`` when it has none."""
    label = dataset_id or name
    if not label:
        return str(source) if source else "-"
    return f"{source} {label}" if source else str(label)


def evaluators_text(evaluators: Any) -> str | None:
    """A run's evaluators: ``Builtin.Correctness (NUMERIC), Latency (NUMERIC, lower is better),
    Builtin.GoalSuccessRate``."""
    if not isinstance(evaluators, list) or not evaluators:
        return None
    named: list[str] = []
    for e in evaluators:
        if not isinstance(e, dict):
            continue
        notes: list[str] = [str(e["ratingScale"])] if e.get("ratingScale") else []
        if e.get("scoreDirection") == "LOWER_IS_BETTER":
            notes.append("lower is better")
        named.append(str(e.get("evaluatorId")) + (f" ({', '.join(notes)})" if notes else ""))
    return ", ".join(named) or None


def metric_name(metric: Any) -> str:
    """A gate's metric (RunMetric): ``passRate``, ``notScoredRate``, ``evaluatorAverage(<id>)``."""
    if not isinstance(metric, dict) or not metric:
        return "-"
    name, body = next(iter(metric.items()))
    if isinstance(body, dict) and body.get("evaluatorId"):
        return f"{name}({body['evaluatorId']})"
    return str(name)


# Metrics that count cases (or case and evaluator pairs), shown as whole numbers, not percentages.
_COUNT_METRICS = frozenset({"regressedCases", "fixedCases", "regressedScores"})


def bound_text(metric: Any, bound: Any) -> str:
    """A gate's bound (GateBound): ``min 90%`` for a rate, ``min 0.800`` for an average,
    ``max 3`` for a count, ``vsControl -2.0 pp`` (or ``-2.0%`` in RATIO mode) against a control,
    and for regressedScores, which takes none, ``must be 0``."""
    if isinstance(metric, dict) and "regressedScores" in metric and not bound:
        return "must be 0"
    if not isinstance(bound, dict) or not bound:
        return "-"
    side, value = next(iter(bound.items()))
    if side == "vsControl":
        if not isinstance(value, dict):
            return "vsControl"
        return f"vsControl {_delta_text(metric, value.get('minDelta'), value.get('mode'))}"
    return f"{side} {_metric_value(metric, value)}"


def _delta_text(metric: Any, value: Any, mode: Any) -> str:
    """A vsControl delta: percentage points for a rate, a percentage in RATIO mode. Rounded half
    up, as the verdict's reason is (see omni_experiments.verdict)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "none"
    number = float(value)
    if mode == "RATIO":
        return _signed(number * 100, 1) + "%"
    if isinstance(metric, dict) and "evaluatorAverage" in metric:
        return _signed(number, 3)
    return _signed(number * 100, 1) + " pp"


def _signed(value: float, places: int) -> str:
    if math.isinf(value):
        return "+∞" if value > 0 else "-∞"
    quantum = Decimal(1).scaleb(-places)
    text = f"{Decimal(repr(abs(value))).quantize(quantum, rounding=ROUND_HALF_UP):f}"
    return ("-" if math.copysign(1.0, value) < 0 else "+") + text


def _metric_value(metric: Any, value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "none"
    if isinstance(metric, dict) and "evaluatorAverage" in metric:
        return _half_up(float(value), 3)
    if isinstance(metric, dict) and next(iter(metric), None) in _COUNT_METRICS:
        return f"{float(value):.0f}"
    return _percent(value)


def check_line(check: JsonDict) -> str:
    """One verdict check: ``FAIL passRate 67% (min 90%), decisive``. A vsControl check also shows
    the control's value and the change: ``pass passRate 81% (vsControl -2.0 pp; control 84%, change -3.0 pp)``."""
    metric = check.get("metric")
    bound = check.get("bound")
    detail = bound_text(metric, bound)
    vs = bound.get("vsControl") if isinstance(bound, dict) else None
    if isinstance(vs, dict) and "controlObserved" in check:
        detail += f"; control {_metric_value(metric, check.get('controlObserved'))}"
        if "delta" in check:
            detail += f", change {_delta_text(metric, check.get('delta'), vs.get('mode'))}"
    by_evaluator = check.get("observedByEvaluator")
    if isinstance(by_evaluator, list) and by_evaluator:
        # regressedScores: how many scores were worse, for each evaluator with any.
        detail += "; " + ", ".join(
            f"{e.get('evaluatorId')} {e.get('count')}" for e in by_evaluator if isinstance(e, dict)
        )
    line = (
        f"{'pass' if check.get('passed') else 'FAIL'} {metric_name(metric)} "
        f"{_metric_value(metric, check.get('observed'))} ({detail})"
    )
    return line + (", decisive" if check.get("decisive") else "")


def experiment_lines(experiment: JsonDict) -> list[str]:
    experiment = safe(experiment)
    target = experiment.get("target") or {}
    config = dataset_config(experiment)
    head = experiment.get("name") or experiment["experimentId"]
    lines = [
        f"{head}  ({experiment['experimentId']})",
        f"target {describe_definition(target.get('definition'))} "
        f"{target.get('serviceName', '-')}/{target.get('environment', '-')}",
    ]
    if config.get("resultsLogGroup"):
        lines.append(f"results log group {config['resultsLogGroup']}")
    if config.get("executionRoleArn"):
        lines.append(f"execution role {config['executionRoleArn']}")
    if config.get("collectTraceStats"):
        lines.append("trace stats on")
    lines.append(
        f"runs {experiment.get('runCount', 0)}  created {_when(experiment.get('createdAt'))}"
    )
    latest = experiment.get("latestRun")
    if latest:
        lines.append("latest run " + run_row(latest))
    return lines


def run_row(run: JsonDict) -> str:
    """One run on one line: id, status, verdict, pass rate, target version, dataset, when.

    Runs of one experiment may test different datasets, so each row names its own: the dataset's
    id or name, then ``@<version>`` when the run has one.
    """
    run = safe(run)
    outcome = run.get("verdict") or ("control" if run.get("role") == "CONTROL" else "-")
    if run.get("passRate") is not None:
        outcome += f" {_percent(run['passRate'])}"
    dataset = str(run.get("datasetId") or run.get("datasetName") or "-")
    if run.get("datasetVersion"):
        dataset += f"@{run['datasetVersion']}"
    return (
        f"{run['runId']}  {run['status']:<14} {outcome:<18} {run.get('source', '-'):<8} "
        f"{run.get('targetVersion') or '-'!s:<12} {dataset:<24} {_when(run.get('createdAt'))}"
    )


def experiment_row(experiment: JsonDict) -> str:
    experiment = safe(experiment)
    target = experiment.get("target") or {}
    latest = experiment.get("latestRun") or {}
    verdict = latest.get("verdict") or latest.get("status") or "-"
    # No dataset column: an experiment has none, each run names its own (see run_row).
    return (
        f"{experiment['experimentId']}  {experiment.get('name') or '-'!s:<28} "
        f"{target.get('serviceName', '-')}/{target.get('environment', '-'):<12} "
        f"runs {experiment.get('runCount', 0):<4} latest {verdict}"
    )


def table(rows: Sequence[str], empty: str) -> str:
    return "\n".join(rows) if rows else empty
