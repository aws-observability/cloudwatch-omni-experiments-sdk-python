# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``experiments run --local``: code evaluators, the checks before a run, progress, and JUnit.

A code evaluator is a class with ``score(case, outputs) -> list[EvaluatorResult]`` (the SDK's
:class:`~omni_experiments.providers.Evaluator`), named ``path/to/file.py:Class`` or
``module:Class``. It is created with no arguments. Its evaluator id is its ``evaluator_id``
attribute, else the class name; the results it returns for that id are the run's.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import socket
import sys
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from omni_experiments.errors import UsageError
from omni_experiments.local import inside_workspace
from omni_experiments.types import EvaluatorResult

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from omni_experiments.providers import AgentInvoker, CaseEngine, Evaluator
    from omni_experiments.types import AgentOutput, Case, CaseResult, JsonDict, RunResult


@dataclass(frozen=True)
class CodeEvaluator:
    """A code evaluator, loaded and checked."""

    ref: str
    evaluator_id: str
    instance: Evaluator
    path: Path | None
    content_hash: str | None

    def describe(self) -> JsonDict:
        """What ``run.json`` records about it, under ``local.evaluators``."""
        out: JsonDict = {"evaluatorId": self.evaluator_id, "kind": "code", "ref": self.ref}
        if self.path is not None:
            out["path"] = str(self.path)
        if self.content_hash is not None:
            out["contentHash"] = self.content_hash
        return out


def file_hash(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _import_file(path: Path) -> Any:
    name = "omni_local_evaluator_" + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise UsageError(f"can't load {path} as a Python module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    # A file's own imports of its neighbours work, as they do when it is run from its folder.
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return module


def load_code_evaluator(root: Path, ref: str) -> CodeEvaluator:
    """Load ``ref`` (``file.py:Class`` or ``module:Class``) from the workspace. Exit 3 on any problem."""
    target, sep, class_name = ref.rpartition(":")
    if not sep or not target or not class_name:
        raise UsageError(
            f"--evaluator {ref!r}: a code evaluator is path/to/file.py:Class or module:Class"
        )
    path: Path | None = None
    if target.endswith(".py") or "/" in target:
        path = inside_workspace(root, target)
        if not path.is_file():
            raise UsageError(f"--evaluator {ref!r}: {path} does not exist")
    try:
        if path is not None:
            module = _import_file(path)
        else:
            sys.path.insert(0, str(root))
            try:
                module = importlib.import_module(target)
            finally:
                sys.path.remove(str(root))
            found = getattr(module, "__file__", None)
            path = Path(found).resolve() if found else None
    except Exception as exc:  # any import failure is the user's to fix: exit 3
        raise UsageError(f"--evaluator {ref!r}: {type(exc).__name__}: {exc}") from exc
    cls = getattr(module, class_name, None)
    if cls is None:
        raise UsageError(f"--evaluator {ref!r}: no {class_name} in {path or target}")
    try:
        instance = cls()
    except Exception as exc:  # a failing constructor is the user's to fix: exit 3
        raise UsageError(
            f"--evaluator {ref!r}: {class_name}() failed: {type(exc).__name__}: {exc}"
        ) from exc
    if not callable(getattr(instance, "score", None)):
        raise UsageError(f"--evaluator {ref!r}: {class_name} has no score(case, outputs) method")
    evaluator_id = getattr(instance, "evaluator_id", None) or class_name
    if not isinstance(evaluator_id, str):
        raise UsageError(f"--evaluator {ref!r}: evaluator_id must be a string")
    content = file_hash(path) if path is not None and path.is_file() else None
    return CodeEvaluator(ref, evaluator_id, instance, path, content)


def agent_url(spec: str, flag: str = "--agent-endpoint") -> str:
    """The URL the agent is called at: ``spec`` itself, or the ``url`` of an HTTP-agent spec file.
    ``flag`` is the option that gave it, for the error."""
    if spec.startswith(("http://", "https://")):
        return spec
    try:
        url = json.loads(Path(spec).read_text("utf-8")).get("url")
    except (OSError, ValueError, AttributeError) as exc:
        raise UsageError(f"{flag} {spec}: not a URL or a readable HTTP-agent spec ({exc})") from exc
    if not isinstance(url, str):
        raise UsageError(f"{flag} {spec}: the spec has no url")
    return url


def check_agent_reachable(url: str, timeout: float = 3.0, *, what: str = "agent") -> None:
    """Connect once to the agent's host and port, so a stopped agent fails before the run (exit 3)
    rather than as a run of TARGET_ERROR cases. Nothing is sent. ``what`` names the agent in the
    error: ``agent``, or ``control agent``."""
    parts = urlsplit(url)
    host = parts.hostname
    if host is None:
        raise UsageError(f"the {what}'s URL {url} has no host")
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            pass
    except OSError as exc:
        raise UsageError(
            f"the {what} at {host}:{port} isn't reachable ({exc.strerror or exc}). Start it, then "
            "run again"
        ) from exc


def session_region(profile: str | None = None) -> str | None:
    """The region boto3 would use for this profile (AWS_DEFAULT_REGION, or the profile's config),
    or None when it has none or boto3 isn't installed."""
    try:
        boto3 = importlib.import_module("boto3")
        session = boto3.Session(profile_name=profile) if profile else boto3.Session()
    except Exception:  # noqa: BLE001 - no boto3 or no such profile: the caller falls back
        return None
    region = session.region_name
    return region if isinstance(region, str) and region else None


def check_aws_credentials(region: str | None, profile: str | None = None) -> str:
    """Ask STS who the caller is (read-only), so AgentCore evaluators with missing or expired
    credentials fail before the agent is called (exit 3). Returns the caller's ARN."""
    try:
        boto3 = importlib.import_module("boto3")
    except ImportError as exc:
        raise UsageError(
            "AgentCore evaluators need bedrock-agentcore: reinstall omni-experiments"
        ) from exc
    try:
        session = boto3.Session(profile_name=profile) if profile else boto3.Session()
        identity = session.client("sts", region_name=region).get_caller_identity()
    except Exception as exc:  # no credentials, expired ones, no network: exit 3
        raise UsageError(
            f"AgentCore evaluators score with AgentCore Evaluate, which needs AWS credentials, and "
            f"these don't work: {exc}. Refresh them (or pass --profile), or use only code evaluators"
        ) from exc
    return str(identity.get("Arn", ""))


class CombinedEvaluator:
    """Scores a case with each code evaluator; one that raises errors only its own id."""

    def __init__(self, evaluators: list[CodeEvaluator]) -> None:
        self._evaluators = evaluators

    def score(self, case: Case, outputs: list[AgentOutput]) -> list[EvaluatorResult]:
        results: list[EvaluatorResult] = []
        for evaluator in self._evaluators:
            try:
                scored = list(evaluator.instance.score(case, outputs))
            except Exception as exc:  # noqa: BLE001 - one evaluator's failure is its scoring error
                scored = [
                    EvaluatorResult(
                        evaluator.evaluator_id,
                        error_code="SCORING_ERROR",
                        error_message=f"{type(exc).__name__}: {exc}",
                    )
                ]
            results.extend(r for r in scored if r.evaluator_id == evaluator.evaluator_id)
        return results


def is_agentcore_evaluator(ref: str) -> bool:
    """An AgentCore evaluator id or ARN (``Builtin.Helpfulness``, ``arn:aws:bedrock-agentcore:...``),
    rather than a code evaluator (``file.py:Class`` or ``module:Class``)."""
    if ref.startswith("arn:"):
        return True  # an evaluator ARN (arn:aws:bedrock-agentcore:...:evaluator/<id>)
    if ref.endswith(".py") or "/" in ref:
        return False  # a file, so a code evaluator (missing its :Class, which loading reports)
    return ":" not in ref


def check_rule_evaluators(
    rule_ids: list[str], evaluators: list[CodeEvaluator], agentcore_ids: Sequence[str] = ()
) -> None:
    """Every evaluator the rule names must be one the run scores with, else every case would be
    NOT_SCORED."""
    have = {e.evaluator_id for e in evaluators} | set(agentcore_ids)
    missing = [i for i in rule_ids if i not in have]
    if missing:
        raise UsageError(
            f"the rule names {', '.join(missing)}, which no --evaluator provides (they provide "
            f"{', '.join(sorted(have)) or 'none'}). Pass it as --evaluator: an AgentCore evaluator "
            "id, or a code evaluator whose evaluator_id (or class name) is the id the rule uses"
        )
    ids = [e.evaluator_id for e in evaluators] + list(agentcore_ids)
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise UsageError(f"two --evaluator give the same evaluator id: {', '.join(duplicates)}")


class ProgressEngine:
    """Wraps an engine to print how many cases are done, and how they went, as each one ends.

    With a ``label`` (``control``, ``target``: a run with a live control runs two agents), each
    line names the agent, and a first line says it is starting."""

    def __init__(
        self,
        engine: CaseEngine,
        total: int,
        emit: Callable[[str], None],
        label: str | None = None,
        endpoint: str | None = None,
    ) -> None:
        self._engine = engine
        self._total = total
        self._emit = emit
        self._prefix = f"[local] {label}: " if label else "[local] "
        self._label = label
        self._endpoint = endpoint
        self._lock = threading.Lock()
        self._done = 0
        self._errors = 0

    def execute(
        self,
        cases: list[Case],
        *,
        run_id: str,
        invoker: AgentInvoker,
        evaluator_ids: list[str],
        report: Callable[[CaseResult], None],
        stop: threading.Event,
    ) -> list[Case]:
        def counted(result: CaseResult) -> None:
            report(result)
            with self._lock:
                self._done += 1
                if result.execution_status != "COMPLETED":
                    self._errors += 1
                line = f"{self._prefix}{self._done}/{self._total} cases done"
                if self._errors:
                    line += f", {self._errors} did not complete"
                self._emit(line)

        if self._label:
            agent = self._endpoint or "the agent"
            self._emit(f"{self._prefix}running {agent} as run {run_id}")
        return self._engine.execute(
            cases,
            run_id=run_id,
            invoker=invoker,
            evaluator_ids=evaluator_ids,
            report=counted,
            stop=stop,
        )


_PASSING = frozenset({"PASSED", "COMPLETED"})


def write_junit(path: Path, result: RunResult, cases: dict[str, JsonDict], name: str) -> None:
    """One testcase per case; a case that did not pass is a failure, with its status and reason."""
    failures = sum(1 for c in cases.values() if c["status"] not in _PASSING)
    suite = ET.Element(
        "testsuite",
        name=name,
        tests=str(len(cases)),
        failures=str(failures),
        errors="0",
    )
    props = ET.SubElement(suite, "properties")
    for key, value in (
        ("experimentId", result.experiment_id),
        ("runId", result.run_id),
        ("verdict", result.verdict or ""),
        ("verdictReason", result.verdict_reason or ""),
    ):
        ET.SubElement(props, "property", name=key, value=value)
    for case_id, case in cases.items():
        element = ET.SubElement(suite, "testcase", classname=name, name=case_id)
        if case["status"] not in _PASSING:
            failure = ET.SubElement(
                element,
                "failure",
                message=f"{case['status']} {case.get('statusReason') or ''}".strip(),
            )
            failure.text = "\n".join(
                f"{e['evaluatorId']}: "
                + (
                    f"error {e['error'].get('code')}"
                    if e.get("error")
                    else f"score={e.get('score')} label={e.get('label')} passed={e.get('passed')}"
                )
                for e in case.get("evaluators") or []
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(suite).write(path, encoding="utf-8", xml_declaration=True)
