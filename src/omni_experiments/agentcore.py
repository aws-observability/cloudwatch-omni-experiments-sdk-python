# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run and score cases through AgentCore Evaluations (``bedrock-agentcore``).

:class:`AgentCoreEngine` hands the cases to AgentCore's ``OnDemandEvaluationDatasetRunner``,
which invokes the agent turn by turn, waits for the session's spans to reach CloudWatch, and
scores them with ``Evaluate``. The runner returns only each scenario's status and the raw
``Evaluate`` results, so the engine wraps the SDK's :class:`~omni_experiments.providers.AgentInvoker`
in a recording invoker that keeps what the API needs per turn: the output, latency, status and
the trace id it minted and sent. The engine then assembles each case for
``PutExperimentRunResults``; the run loop in :mod:`omni_experiments.runner` reports and
completes it as for any other engine.

Everything here is pluggable:

- **Agent:** any ``AgentInvoker``: :class:`AgentCoreRuntimeInvoker` (built in), the HTTP
  invoker, or your own. ``Evaluate`` scores spans, so the agent must emit them, with
  ``session.id`` set to the session id it is given. AgentCore's span collector reads
  ``aws/spans`` and the agent's event log group (for a Runtime agent,
  ``/aws/bedrock-agentcore/runtimes/<runtimeId>-<qualifier>``). The agent code itself must be
  instrumented (ADOT/OpenTelemetry, for example Strands with observability on): the platform's
  own ``AgentCore.Runtime.Invoke`` span alone is not scoreable.
- **Dataset:** any ``DatasetSource``: local JSONL/CSV, :class:`AgentCoreDatasetSource`, or your
  own. Cases become the runner's ``PredefinedScenario``s.
- **Evaluators:** AgentCore built-in evaluator ids and custom evaluator ids or ARNs (code-based
  Lambda evaluators, LLM judges) go to ``Evaluate`` as declared on the experiment. Evaluators
  that are not in AgentCore can be scored in-process by a local
  :class:`~omni_experiments.providers.Evaluator` (``local_evaluator``, ``local_evaluator_ids``).

``bedrock-agentcore`` and ``boto3`` are imported lazily, only when a run uses AgentCore.
"""

from __future__ import annotations

import copy
import importlib
import json
import math
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from omni_experiments.datasets import DatasetInfo
from omni_experiments.errors import ExperimentsError, UsageError
from omni_experiments.http_invoker import _extract, _substitute
from omni_experiments.permissions import CLIENT_SIDE_PERMISSIONS_DOC
from omni_experiments.targets import split_runtime_arn
from omni_experiments.types import (
    COMPLETED,
    TARGET_ERROR,
    TIMED_OUT,
    AgentOutput,
    Case,
    CaseResult,
    EvaluatorResult,
    JsonDict,
    TurnInput,
    TurnRecord,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from omni_experiments.providers import AgentInvoker, Evaluator

SPANS_LOG_GROUP = "aws/spans"  # AgentCore's span collector always reads it


def runtime_event_log_group(agent_runtime_arn: str, qualifier: str | None = None) -> str:
    """The event log group an AgentCore Runtime agent writes to, for the span collector.

    ``agent_runtime_arn`` may be a runtime endpoint ARN, which names the endpoint itself.
    """
    runtime_arn, endpoint = _runtime_and_qualifier(agent_runtime_arn, qualifier)
    runtime_id = runtime_arn.rsplit("runtime/", 1)[-1].split("/", 1)[0]
    return f"/aws/bedrock-agentcore/runtimes/{runtime_id}-{endpoint or 'DEFAULT'}"


def _runtime_and_qualifier(arn: str, qualifier: str | None) -> tuple[str, str | None]:
    """``(runtime ARN, qualifier)`` for ``InvokeAgentRuntime`` from a runtime or endpoint ARN.

    ``InvokeAgentRuntime`` takes the runtime's ARN and names the endpoint as its qualifier; it
    refuses a runtime endpoint ARN as ``agentRuntimeArn``. An endpoint ARN with a different
    qualifier names two endpoints, so it is refused.
    """
    if _ENDPOINT_SEPARATOR not in arn:
        return arn, qualifier
    runtime_arn, name = split_runtime_arn(arn)
    if qualifier and name != qualifier:
        raise UsageError(
            f"{arn!r} names endpoint {name!r} but the qualifier is {qualifier!r}; give one of them"
        )
    return runtime_arn, name


_ENDPOINT_SEPARATOR = "/runtime-endpoint/"


DEFAULT_EVALUATION_DELAY_SECONDS = 180
DEFAULT_REQUEST_TEMPLATE: JsonDict = {"prompt": "{{input}}"}

# Retried by the invoker, then reported as TARGET_INVOKE_ERROR (the turn never reached the agent).
_RETRYABLE_CODES = frozenset(
    {
        "ThrottlingException",
        "ServiceQuotaExceededException",
        "ServiceUnavailableException",
        "InternalServerException",
    }
)
# Refused before the agent ran: not retried, and there is no trace to link to.
_NOT_REACHED_CODES = frozenset(
    {"ValidationException", "AccessDeniedException", "ResourceNotFoundException"}
)
# Connection failures carry no error response; botocore names them like this.
_CONNECTION_ERRORS = ("EndpointConnectionError", "ConnectionClosedError", "ConnectTimeoutError")
_OUTPUT_KEYS = ("result", "response", "output", "text", "content", "message")
_MAX_RESPONSE_BYTES = 4 * 1024 * 1024
_ERROR_DETAIL_MAX = 1024
# The query of a URL in a library's message. A presigned download URL carries its signature and
# session token there, and AgentCore's dataset loader quotes the whole URL when a download fails.
_URL_QUERY = re.compile(r"(https?://[^\s?#]*)\?\S*")
# What loading a dataset raises when its data is the problem, as opposed to the service, the
# network or the caller's setup: a record the loader cannot parse, or one that lacks a key.
_UNREADABLE_DATASET = (ValueError, KeyError, TypeError, AttributeError)


def _evaluation() -> Any:
    """``bedrock_agentcore.evaluation``, imported lazily, like botocore."""
    try:
        return importlib.import_module("bedrock_agentcore.evaluation")
    except ImportError as exc:
        raise UsageError(
            "AgentCore support needs bedrock-agentcore[datasets]>=1.25: reinstall omni-experiments"
        ) from exc


def _error_code(exc: Exception) -> str | None:
    response: Any = getattr(exc, "response", None)
    if isinstance(response, dict):
        error: Any = response.get("Error")
        if isinstance(error, dict):
            code: Any = error.get("Code")
            if isinstance(code, str):
                return code
    return None


# ----------------------------------------------------------------------------- invoker


class AgentCoreRuntimeInvoker:
    """Invokes an AgentCore Runtime agent with ``InvokeAgentRuntime``.

    The session id is the ``runtimeSessionId``, so the runtime's spans carry it as
    ``session.id`` and the span collector finds them. Each turn sends ``traceParent`` with the
    trace id the run loop minted, so the turn's trace can be linked from the case.

    ``request_template`` is the JSON payload, with ``{{input}}`` and ``{{sessionId}}``
    substituted into its string values (default ``{"prompt": "{{input}}"}``). The reply may be
    JSON, ``text/event-stream`` or plain text; ``output_path`` (dotted) picks the answer out of
    a JSON reply, otherwise the first of ``result``, ``response``, ``output``, ``text``,
    ``content`` or ``message`` that is a string is used.
    """

    def __init__(
        self,
        agent_runtime_arn: str,
        *,
        qualifier: str | None = None,
        region: str | None = None,
        request_template: JsonDict | None = None,
        output_path: str | None = None,
        client: Any = None,
        retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
        turn_timeout_seconds: float | None = None,
    ) -> None:
        if turn_timeout_seconds is not None:
            check_turn_timeout(turn_timeout_seconds)
            if client is not None:
                raise UsageError(
                    "turn_timeout_seconds sets the timeout of the client this builds; "
                    "pass it or a client, not both"
                )
        if (
            not agent_runtime_arn.startswith("arn:")
            or ":bedrock-agentcore:" not in agent_runtime_arn
        ):
            raise UsageError(f"{agent_runtime_arn!r} is not an AgentCore Runtime ARN")
        self._arn, self._qualifier = _runtime_and_qualifier(agent_runtime_arn, qualifier)
        self._template: JsonDict = (
            request_template if request_template is not None else DEFAULT_REQUEST_TEMPLATE
        )
        self._output_path = output_path
        self._retries = retries
        self._sleep = sleep
        self._client: Any = (
            client
            if client is not None
            else _runtime_client(region or arn_region(agent_runtime_arn), turn_timeout_seconds)
        )

    @property
    def qualifier(self) -> str | None:
        """The runtime endpoint this calls; None for the runtime's ``DEFAULT`` endpoint."""
        return self._qualifier

    def invoke(self, turn_input: str, session_id: str, trace_id: str) -> AgentOutput:
        payload = json.dumps(
            _substitute(self._template, {"input": turn_input, "sessionId": session_id})
        ).encode("utf-8")
        request: JsonDict = {
            "agentRuntimeArn": self._arn,
            "runtimeSessionId": session_id,
            "traceParent": f"00-{trace_id}-{secrets.token_hex(8)}-01",
            "contentType": "application/json",
            "accept": "application/json, text/event-stream, text/plain",
            "payload": payload,
        }
        if self._qualifier:
            request["qualifier"] = self._qualifier
        started = time.monotonic()
        last_error = "no attempt made"
        for attempt in range(self._retries + 1):
            try:
                response: Any = self._client.invoke_agent_runtime(**request)
            except Exception as exc:  # noqa: BLE001 - every client failure becomes a turn status
                name = type(exc).__name__
                code = _error_code(exc)
                if "ReadTimeout" in name:
                    return _failure(
                        TIMED_OUT, "TURN_TIME_LIMIT", "turn time limit exceeded", trace_id, started
                    )
                retryable = code in _RETRYABLE_CODES or (
                    code is None and name in _CONNECTION_ERRORS
                )
                last_error = f"{code or name}: {exc}"
                if retryable and attempt < self._retries:
                    self._sleep(0.5 * 2**attempt)
                    continue
                reached = not retryable and code not in _NOT_REACHED_CODES and code is not None
                # RuntimeClientError and the like: the agent ran and failed.
                reason = "TARGET_RESPONSE_INVALID" if reached else "TARGET_INVOKE_ERROR"
                return _failure(TARGET_ERROR, reason, last_error, trace_id, started)
            return self._read(response, trace_id, started)
        return _failure(
            TARGET_ERROR, "TARGET_INVOKE_ERROR", last_error, trace_id, started
        )  # pragma: no cover

    def _read(self, response: Any, trace_id: str, started: float) -> AgentOutput:
        """Read the reply. The agent has already run, so a failure here is never retried (a retry
        could repeat its side effects) and is not "never reached": the turn keeps its trace id."""
        try:
            body: Any = response["response"]
            raw = _read_capped(body, _MAX_RESPONSE_BYTES + 1)
            content_type = str(response.get("contentType") or "")
        except Exception as exc:  # noqa: BLE001 - a failed read becomes a turn status
            name = type(exc).__name__
            if "ReadTimeout" in name:
                return _failure(
                    TIMED_OUT, "TURN_TIME_LIMIT", "turn time limit exceeded", trace_id, started
                )
            return _failure(
                TARGET_ERROR,
                "TARGET_RESPONSE_INVALID",
                f"reading the response failed: {_error_code(exc) or name}: {exc}",
                trace_id,
                started,
            )
        return self._parse(raw, content_type, trace_id, started)

    def _parse(self, raw: bytes, content_type: str, trace_id: str, started: float) -> AgentOutput:
        if len(raw) > _MAX_RESPONSE_BYTES:
            return _failure(
                TARGET_ERROR, "TARGET_RESPONSE_INVALID", "response too large", trace_id, started
            )
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return _failure(
                TARGET_ERROR, "TARGET_RESPONSE_INVALID", "response is not UTF-8", trace_id, started
            )
        if "text/event-stream" in content_type:
            # No chunk with text is no answer, as for a JSON reply, not an empty successful turn.
            pieces = [
                a for a in (_answer(c, None) for c in _event_stream_chunks(text)) if a is not None
            ]
            output: str | None = "".join(pieces) if pieces else None
        else:
            try:
                decoded: Any = json.loads(text)
            except ValueError:
                decoded = text
            output = _answer(decoded, self._output_path)
        if output is None:
            return _failure(
                TARGET_ERROR,
                "TARGET_RESPONSE_INVALID",
                f"no answer found in the response (set output_path; got {text[:200]!r})",
                trace_id,
                started,
            )
        return AgentOutput(
            output_text=output,
            trace_id=trace_id,
            status=COMPLETED,
            latency_ms=int((time.monotonic() - started) * 1000),
        )


_ARN_REGION = 3  # arn:partition:service:region:account:resource


def arn_region(arn: str) -> str | None:
    """The region of an ARN (``arn:partition:service:region:...``), or None."""
    parts = arn.split(":")
    return parts[_ARN_REGION] if len(parts) > _ARN_REGION and parts[_ARN_REGION] else None


DEFAULT_TURN_TIMEOUT_SECONDS = 300.0  # as AgentCore's own runner uses


def check_turn_timeout(seconds: float) -> float:
    """A finite number of seconds above zero, else a usage error (``nan`` and ``inf`` pass ``> 0``)."""
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise UsageError(f"the turn timeout must be a number of seconds, got {seconds!r}")
    if not math.isfinite(seconds) or seconds <= 0:
        raise UsageError(
            f"the turn timeout must be a finite number above 0 seconds, got {seconds!r}"
        )
    return float(seconds)


# AgentCore's own span collector polls this long for each session (max_wait_seconds=300). Here it
# is one budget for all of a run's sessions: see _SharedSpanWait.
DEFAULT_SPAN_TIMEOUT_SECONDS = 300.0


def check_span_timeout(seconds: float) -> float:
    """A finite number of seconds, 0 or more (0: look once and do not poll), else a usage error."""
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise UsageError(f"the span timeout must be a number of seconds, got {seconds!r}")
    if not math.isfinite(seconds) or seconds < 0:
        raise UsageError(
            f"the span timeout must be a finite number of seconds, 0 or more, got {seconds!r}"
        )
    return float(seconds)


class _SharedSpanWait:
    """AgentCore's span collector, with one waiting budget for every session of a run.

    The runner collects each session's spans on a pool of ``--concurrency`` workers, and the
    collector polls up to its own ``max_wait_seconds`` (300) for each session whose spans have
    not shown up. A session with spans finds them on the first look and never waits. But when the
    agent emits none, every session waits the full time, in turn, so a run takes
    ``ceil(sessions / concurrency) x ~270 s``: hours for a few hundred sessions.

    Here the budget starts when the first session is collected and is shared: a session waits for
    what is left of it, and one that finds none left looks once. A run's wait for missing spans
    is then at most the budget, however many sessions there are, and a lone session waits as long
    as it would have (the default budget is the collector's own 300 s). A session that is found is
    unaffected, and one that is not ends as it does when the collector's own wait runs out (an
    empty list, scored as ``SPANS_MISSING``).

    Each call polls on a copy of the collector with its own ``max_wait_seconds`` set to what is
    left, so the collector's attributes are never changed while other sessions use them. A
    collector without a numeric ``max_wait_seconds`` is called as it is.
    """

    def __init__(
        self,
        collector: Any,
        budget_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._collector = collector
        self._budget = budget_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._deadline: float | None = None

    def collect(self, session_id: str, start_time: datetime, end_time: datetime) -> Any:
        """The session's spans, waiting no longer than what is left of the run's budget."""
        supported = getattr(self._collector, "max_wait_seconds", None)
        if isinstance(supported, bool) or not isinstance(supported, (int, float)):
            return self._collector.collect(session_id, start_time, end_time)
        with self._lock:
            now = self._clock()
            if self._deadline is None:
                self._deadline = now + self._budget
            left = max(0.0, self._deadline - now)
        try:
            limited = copy.copy(self._collector)
            limited.max_wait_seconds = left
        except (AttributeError, TypeError, copy.Error):
            # A collector that cannot be copied or whose wait cannot be set: use it as it is. The
            # run then waits as it did before this budget, which is slow but not wrong. Errors
            # from collect() itself are not caught here.
            return self._collector.collect(session_id, start_time, end_time)
        return limited.collect(session_id, start_time, end_time)


def _runtime_client(region: str | None, turn_timeout_seconds: float | None = None) -> Any:
    _evaluation()  # a clear message when the extra is missing
    boto3: Any = importlib.import_module("boto3")
    botocore_config: Any = importlib.import_module("botocore.config")
    # The SDK retries the turn itself; botocore's own retries would stack under it. The read
    # timeout is how long one turn may take: it covers slow agents.
    config = botocore_config.Config(
        read_timeout=(
            DEFAULT_TURN_TIMEOUT_SECONDS if turn_timeout_seconds is None else turn_timeout_seconds
        ),
        connect_timeout=5,
        retries={"max_attempts": 1},
    )
    return boto3.client("bedrock-agentcore", region_name=region, config=config)


def _read_capped(body: Any, limit: int) -> bytes:
    """Read until EOF or ``limit`` bytes: a stream's ``read(n)`` may return fewer than ``n``."""
    chunks: list[bytes] = []
    remaining = limit
    while remaining > 0:
        chunk: bytes = body.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _event_stream_chunks(text: str) -> list[Any]:
    chunks: list[Any] = []
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        chunk = line[len("data:") :].strip()
        try:
            chunks.append(json.loads(chunk))
        except ValueError:
            chunks.append(chunk)
    return chunks


def _answer(value: Any, output_path: str | None) -> str | None:
    if output_path:
        try:
            value = _extract(value, output_path)
        except (KeyError, ValueError):
            return None
        return value if isinstance(value, str) else None
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in _OUTPUT_KEYS:
            found: Any = value.get(key)
            if isinstance(found, str):
                return found
    return None


def _failure(status: str, reason: str, detail: str, trace_id: str, started: float) -> AgentOutput:
    return AgentOutput(
        output_text="",
        trace_id=trace_id,
        status=status,
        latency_ms=int((time.monotonic() - started) * 1000),
        error=detail[:_ERROR_DETAIL_MAX],
        status_reason=reason,
    )


# ----------------------------------------------------------------------------- dataset


def _input_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True)


def scenario_to_case(scenario: Any, ordinal: int) -> Case:
    """An AgentCore ``PredefinedScenario`` as an SDK :class:`Case`."""
    turns: Any = getattr(scenario, "turns", None)
    if turns is not None and not turns:
        raise UsageError(f"scenario {scenario.scenario_id!r} has no turns")
    if turns is None:
        raise UsageError(
            f"scenario {scenario.scenario_id!r} is a {type(scenario).__name__}; only predefined "
            "scenarios (explicit turns) are supported in this build"
        )
    return Case(
        case_id=scenario.scenario_id,
        turns=tuple(
            TurnInput(
                index=i, input=_input_text(turn.input), expected_response=turn.expected_response
            )
            for i, turn in enumerate(turns)
        ),
        ordinal=ordinal,
        assertions=tuple(scenario.assertions or ()),
        expected_trajectory=tuple(getattr(scenario, "expected_trajectory", None) or ()),
    )


def case_to_scenario(case: Case) -> Any:
    """An SDK :class:`Case` as an AgentCore ``PredefinedScenario``."""
    evaluation = _evaluation()
    return evaluation.PredefinedScenario(
        scenario_id=case.case_id,
        turns=[
            evaluation.Turn(input=t.input, expected_response=t.expected_response)
            for t in case.turns
        ],
        assertions=list(case.assertions) or None,
        expected_trajectory=list(case.expected_trajectory) or None,
    )


class AgentCoreDatasetSource:
    """A :class:`~omni_experiments.providers.DatasetSource` over an AgentCore dataset.

    Loads the dataset (a published version, or the draft when ``version`` is omitted) with
    AgentCore's ``DatasetManagementServiceProvider``. ``provider`` can be any object with a
    ``get_dataset()`` that returns an AgentCore ``Dataset`` (a ``FileDatasetProvider``, or a
    stand-in in tests).
    """

    def __init__(
        self,
        dataset_id: str,
        version: str | None = None,
        *,
        region: str | None = None,
        provider: Any = None,
    ) -> None:
        self.dataset_id = dataset_id
        self.version = version
        self._region = region
        self._provider: Any = provider

    @classmethod
    def from_reference(cls, reference: str, region: str | None = None) -> AgentCoreDatasetSource:
        """``agentcore:<datasetId>`` or ``agentcore:<datasetId>@<version>``."""
        body = reference.removeprefix("agentcore:")
        dataset_id, _, version = body.partition("@")
        if not dataset_id:
            raise UsageError(f"{reference!r}: expected agentcore:<datasetId>[@<version>]")
        return cls(dataset_id, version or None, region=region)

    def load(self) -> list[Case]:
        """The dataset's scenarios as cases.

        A dataset AgentCore's loader cannot fetch or read is a :class:`UsageError`, whatever the
        library raised: a missing dataset, a denied call, a record it cannot parse. The cause is
        chained, and the message names the exception and drops the query of any URL in it.
        """
        try:
            provider = self._provider
            if provider is None:
                evaluation = _evaluation()
                provider = evaluation.DatasetManagementServiceProvider(
                    self.dataset_id,
                    self.version,
                    client=evaluation.DatasetClient(region_name=self._region),
                )
            dataset: Any = provider.get_dataset()
        except ExperimentsError:
            raise
        except Exception as exc:
            raise UsageError(self._load_failure(exc)) from exc
        return [scenario_to_case(s, i) for i, s in enumerate(dataset.scenarios)]

    def _load_failure(self, exc: Exception) -> str:
        reference = f"{self.dataset_id}@{self.version}" if self.version else self.dataset_id
        detail = _URL_QUERY.sub(r"\1?<query removed>", f"{type(exc).__name__}: {exc}")
        message = (
            f"AgentCore dataset {reference!r} couldn't be loaded: {detail[:_ERROR_DETAIL_MAX]}"
        )
        if isinstance(exc, _UNREADABLE_DATASET):
            message = (
                message.rstrip(". ")
                + ". A client-side run reads only predefined scenarios (each with turns)."
            )
        return message

    def describe(self, case_count: int) -> DatasetInfo:
        """How a run names this dataset."""
        return DatasetInfo("AGENTCORE", self.dataset_id, None, self.version, case_count, None)


# ------------------------------------------------------------------------------ engine


# How often a run waiting on AgentCore's runner looks at the stop flag.
_STOP_POLL_SECONDS = 0.25
# Progress: the agent counts as done once no turn has been in flight for this long, and while
# waiting for spans the time left is shown this often.
_IDLE_SECONDS = 2.0
_PROGRESS_EVERY_SECONDS = 30.0


_LOOKUP_ATTEMPTS = 4
# What ``GetEvaluator`` answers for an id that is not an evaluator: it is not there, or it is not
# even shaped like one. Both are about the id alone: the call takes no other argument.
_NO_SUCH_EVALUATOR = frozenset({"ResourceNotFoundException", "ValidationException"})
_DENIED = "AccessDeniedException"
# What a client-side run's scoring calls with the caller's credentials (AgentCore's on-demand
# runner): the evaluator's level, then the score.
_SCORING_ACTIONS = "bedrock-agentcore:GetEvaluator and bedrock-agentcore:Evaluate"


def _look_up_evaluators(runner: Any, evaluator_ids: Sequence[str]) -> None:
    """Look each evaluator up once, one at a time, before the cases run.

    AgentCore's runner looks up an evaluator's level (session, trace, tool) the first time a case
    needs it and caches the answer. Its cases run concurrently, so they all ask at once, and
    ``GetEvaluator`` throttles: a 3-case run was seen to lose a case to that. Asking here first fills
    the runner's cache, so the cases don't ask at all.

    Best effort, with one exception. If this runner has no such cache or the lookup keeps
    failing, the runner asks for itself as before. But an evaluator that does not exist is an
    answer, not a failure: no case could be scored, and the run would invoke the agent, wait for
    spans and then report every case NOT_SCORED. That is a :class:`UsageError`, naming every such
    id, before any turn is taken.

    Two answers count, and both are about the id alone, since ``GetEvaluator`` takes nothing else:
    ``ResourceNotFoundException`` (no such evaluator) and ``ValidationException`` (the id cannot
    be one). ``AccessDeniedException`` is not an answer about the id: it is also what a caller
    without ``GetEvaluator`` gets for an evaluator that exists, and the service answers it for a
    few malformed ids too. It is still final for the run, though: the runner scores with the same
    credentials and asks the same question, so every case would fail to score after the agent had
    been called. So a denial is a :class:`UsageError` of its own, about the permission (and, for a
    custom id, the id), never "not found". A missing evaluator is reported first. Throttling and
    server errors are left to the runner.
    """
    look_up = getattr(runner, "_get_evaluator_level", None)
    if not callable(look_up):
        return
    missing: list[str] = []
    denied: list[str] = []
    for evaluator_id in evaluator_ids:
        for attempt in range(_LOOKUP_ATTEMPTS):
            try:
                look_up(evaluator_id)
                break
            except Exception as exc:  # noqa: BLE001 - best effort; the runner retries for itself
                code = _error_code(exc)
                if code in _NO_SUCH_EVALUATOR:
                    missing.append(evaluator_id)
                    break
                if code == _DENIED:
                    denied.append(evaluator_id)
                    break
                if "hrottl" not in str(exc) or attempt == _LOOKUP_ATTEMPTS - 1:
                    break
                time.sleep(2.0**attempt)
    if missing:
        missing = list(dict.fromkeys(missing))
        region = getattr(runner, "region", None)
        where = f" in the AgentCore region {region}" if isinstance(region, str) and region else ""
        names = ", ".join(repr(e) for e in missing)
        subject = f"evaluator {names} was" if len(missing) == 1 else f"evaluators {names} were"
        raise UsageError(
            f"{subject} not found{where}, so no case could be scored. Check the evaluator ids "
            "in the rule and in --evaluators"
        )
    if denied:
        raise UsageError(_scoring_denied("bedrock-agentcore:GetEvaluator", denied))


def _scoring_denied(action: str, evaluator_ids: Sequence[str]) -> str:
    """The message for a scoring call the caller's credentials are refused, before any turn."""
    names = ", ".join(repr(e) for e in dict.fromkeys(evaluator_ids))
    custom = [e for e in evaluator_ids if not e.startswith("Builtin.")]
    check_id = " If the id is a custom evaluator's, also check the id." if custom else ""
    return (
        f"{action} was denied for {names}, so no case could be scored; the agent was not called. "
        "A client-side run scores with your own credentials: your identity needs "
        f"{_SCORING_ACTIONS}, built-in evaluators included. See {CLIENT_SIDE_PERMISSIONS_DOC}."
        f"{check_id}"
    )


def _probe_evaluate(runner: Any, evaluator_ids: Sequence[str]) -> None:
    """Ask ``Evaluate`` once per evaluator, before the cases run, whether the caller may call it.

    The request carries one empty span, which the service refuses as invalid after it has
    authorized the call: ``ValidationException`` means the caller may score, and nothing is
    scored or written. ``AccessDeniedException`` means every case would fail to score after the
    agent had been called, so it is a :class:`UsageError` now. Anything else (throttling, a
    server error, a runner without the library's data-plane client) is left to the run.
    """
    client = getattr(runner, "_client", None)
    evaluate = getattr(client, "evaluate", None)
    if not callable(evaluate):
        return
    denied: list[str] = []
    for evaluator_id in dict.fromkeys(evaluator_ids):
        try:
            evaluate(evaluatorId=evaluator_id, evaluationInput={"sessionSpans": [{}]})
        except Exception as exc:  # noqa: BLE001 - only a denial is an answer here
            if _error_code(exc) == _DENIED:
                denied.append(evaluator_id)
    if denied:
        raise UsageError(_scoring_denied("bedrock-agentcore:Evaluate", denied))


class _Progress:
    """Turns what the recording invoker has seen into a few lines of progress.

    AgentCore's runner is one blocking call (call the agent, wait for spans, score), so the phase
    is inferred: turns are being answered; then no turn has run for a moment, so the runner is
    waiting ``evaluation_delay_seconds`` for spans; then that wait is over, so it is scoring.
    """

    def __init__(self, emit: Callable[[str], None], total_turns: int, delay: int) -> None:
        self._emit = emit
        self._total = total_turns
        self._delay = delay
        self._phase = ""
        self._turns_shown = -1
        self._last_shown = 0.0

    def poll(self, recorder: _RecordingInvoker, now: float) -> None:
        with recorder.lock:
            done, inflight, last = recorder.turns_done, recorder.inflight, recorder.last_activity
        idle = last is not None and inflight == 0 and now - last >= _IDLE_SECONDS
        if not idle:
            if done != self._turns_shown and (
                self._phase != "calling" or now - self._last_shown >= _PROGRESS_EVERY_SECONDS / 3
            ):
                self._show(
                    "calling", f"calling the agent: {done}/{self._total} turns answered", now
                )
                self._turns_shown = done
            return
        assert last is not None  # noqa: S101 - idle implies a turn has ended
        left = self._delay - (now - last)
        if left > 0:
            if self._phase != "waiting" or now - self._last_shown >= _PROGRESS_EVERY_SECONDS:
                self._show(
                    "waiting",
                    f"{done}/{self._total} turns answered; waiting for the agent's spans to reach "
                    f"CloudWatch ({int(left) // 60}:{int(left) % 60:02d} left)",
                    now,
                )
        elif self._phase != "scoring":
            self._show(
                "scoring", "collecting the spans and scoring them with AgentCore Evaluate", now
            )

    def _show(self, phase: str, message: str, now: float) -> None:
        self._phase = phase
        self._last_shown = now
        self._emit(message)


# How long a stop gives a turn that is already being asked of the agent before it gives up on it.
DEFAULT_STOP_GRACE_SECONDS = 30.0


class _RunStoppedError(Exception):
    """Raised into the runner to stop a scenario because the run is being stopped."""


class _TurnFailedError(Exception):
    """Raised into the runner to end a scenario at a failed turn (the rest are not run)."""


@dataclass
class _Session:
    outputs: list[AgentOutput] = field(default_factory=lambda: list[AgentOutput]())
    started_at: datetime | None = None
    completed_at: datetime | None = None
    stopped: bool = False


class _RecordingInvoker:
    """The runner's ``AgentInvokerFn`` over an SDK ``AgentInvoker``, keeping every turn."""

    def __init__(self, invoker: AgentInvoker, stop: threading.Event) -> None:
        self._invoker = invoker
        self._stop = stop
        self.lock = threading.Lock()
        self.sessions: dict[str, _Session] = {}
        self.inflight = 0  # turns being asked of the agent right now
        self.turns_done = 0  # turns the agent has answered (or failed)
        self.last_activity: float | None = None  # time.monotonic() of the last turn's end

    def __call__(self, invoker_input: Any) -> Any:
        session_id: str = invoker_input.session_id or ""
        with self.lock:
            session = self.sessions.setdefault(session_id, _Session())
            if session.started_at is None:
                session.started_at = datetime.now(timezone.utc)
        if self._stop.is_set():
            session.stopped = True
            raise _RunStoppedError("the run is being stopped")
        trace_id = secrets.token_hex(16)
        with self.lock:
            self.inflight += 1
        try:
            output = self._invoker.invoke(_input_text(invoker_input.payload), session_id, trace_id)
        except Exception as exc:  # noqa: BLE001 - a custom invoker's failure must not take the run down
            output = AgentOutput(
                "",
                trace_id,
                TARGET_ERROR,
                error=f"{type(exc).__name__}: {exc}",
                status_reason="TARGET_RESPONSE_INVALID",
            )
        with self.lock:
            self.inflight -= 1
            self.turns_done += 1
            self.last_activity = time.monotonic()
            session.outputs.append(output)
            session.completed_at = datetime.now(timezone.utc)
        if output.status != COMPLETED:
            raise _TurnFailedError(output.error or output.status)
        return _evaluation().AgentInvokerOutput(agent_output=output.output_text)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _scoring_error_code(result: JsonDict) -> str:
    text = f"{result.get('errorCode', '')} {result.get('errorMessage', '')}"
    return "SCORING_THROTTLED" if "hrottl" in text else "SCORING_ERROR"


def evaluator_result_from_agentcore(
    evaluator_id: str, results: Sequence[JsonDict]
) -> EvaluatorResult:
    """One case's entry for an evaluator, from its raw ``Evaluate`` results.

    A session-level evaluator returns one result (``SINGLE``). A trace- or tool-level one
    returns one per trace or tool call: the case gets the lowest score (``MIN``, the API's
    default), or the last label when the evaluator only labels (``LAST``), with the counts of
    units scored and errored. No result at all means the runner found no spans or traces to
    score (``SPANS_MISSING``).
    """
    if not results:
        return EvaluatorResult(
            evaluator_id,
            error_code="SPANS_MISSING",
            error_message="AgentCore returned no result: no spans or traces were found for the session",
        )
    scored = [r for r in results if not r.get("errorCode")]
    errored = [r for r in results if r.get("errorCode")]
    if not scored:
        first = errored[0]
        return EvaluatorResult(
            evaluator_id,
            error_code=_scoring_error_code(first),
            error_message=str(first.get("errorMessage") or first.get("errorCode"))[
                :_ERROR_DETAIL_MAX
            ],
            units_errored=len(errored) if len(results) > 1 else None,
        )
    numeric = [r for r in scored if _is_number(r.get("value"))]
    if len(results) == 1:
        chosen, aggregation = scored[0], "SINGLE"
    elif numeric:
        chosen, aggregation = min(numeric, key=lambda r: float(r["value"])), "MIN"
    else:
        chosen, aggregation = scored[-1], "LAST"
    value: Any = chosen.get("value")
    label: Any = chosen.get("label")
    explanation: Any = chosen.get("explanation")
    multi = len(results) > 1
    return EvaluatorResult(
        evaluator_id,
        score=float(value) if _is_number(value) else None,
        label=label if isinstance(label, str) and label else None,
        explanation=explanation if isinstance(explanation, str) and explanation else None,
        aggregation=aggregation,
        units_scored=len(scored) if multi else None,
        units_errored=len(errored) if multi else None,
    )


class AgentCoreEngine:
    """Runs cases through AgentCore's ``OnDemandEvaluationDatasetRunner`` and assembles them.

    The experiment's declared evaluators go to ``Evaluate``, except ``local_evaluator_ids``,
    which ``local_evaluator`` scores in-process from the recorded outputs. ``runner`` and
    ``span_collector`` default to AgentCore's own, which reads ``aws/spans`` and
    ``event_log_group`` (the agent's event log group; see :func:`runtime_event_log_group`).
    ``evaluation_delay_seconds`` is how long the runner waits for spans to land before scoring.
    ``span_timeout_seconds`` is how long, after that, it keeps looking for the spans of sessions
    that have none yet: one budget for all sessions together, not one per session (see
    :class:`_SharedSpanWait`). It applies to the default collector only; a ``span_collector`` you
    pass keeps its own policy.

    The runner scores the whole dataset before it returns, so the cases are reported after it
    finishes. A stop request is acted on at once, not when the runner returns: scenarios stop
    asking the agent for their next turn, a turn already being asked gets ``stop_grace_seconds``
    to answer, and then the engine stops waiting for the runner, whatever it is doing (the
    ingestion wait, collecting spans, ``Evaluate``). Nothing has been scored by then, so every
    case comes back unreported: the run loop reports them ``NOT_RUN`` and stops the run, or, when
    nothing at all was reported, creates no run.
    """

    def __init__(
        self,
        *,
        region: str | None = None,
        event_log_group: str = SPANS_LOG_GROUP,
        evaluation_delay_seconds: int = DEFAULT_EVALUATION_DELAY_SECONDS,
        max_concurrent_scenarios: int = 5,
        local_evaluator: Evaluator | None = None,
        local_evaluator_ids: Sequence[str] = (),
        runner: Any = None,
        span_collector: Any = None,
        stop_grace_seconds: float = DEFAULT_STOP_GRACE_SECONDS,
        span_timeout_seconds: float = DEFAULT_SPAN_TIMEOUT_SECONDS,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        if local_evaluator_ids and local_evaluator is None:
            raise UsageError("local_evaluator_ids need a local_evaluator to score them")
        if evaluation_delay_seconds < 0 or max_concurrent_scenarios < 1:
            raise UsageError(
                "evaluation_delay_seconds must be >= 0 and max_concurrent_scenarios >= 1"
            )
        if not stop_grace_seconds >= 0:
            raise UsageError("stop_grace_seconds must be >= 0")
        self._stop_grace = stop_grace_seconds
        self._span_timeout = check_span_timeout(span_timeout_seconds)
        self._region = region
        self._event_log_group = event_log_group
        self._delay = evaluation_delay_seconds
        self._concurrency = max_concurrent_scenarios
        self._local_evaluator = local_evaluator
        self._local_ids = list(local_evaluator_ids)
        self._runner: Any = runner
        self._collector: Any = span_collector
        self._progress = progress

    @property
    def region(self) -> str | None:
        """The AgentCore region (None: AgentCore's own default)."""
        return self._region

    @property
    def event_log_group(self) -> str:
        """The log group the span collector reads beside ``aws/spans``."""
        return self._event_log_group

    def execute(
        self,
        cases: list[Case],
        *,
        run_id: str,  # noqa: ARG002 - the runner mints its own session ids
        invoker: AgentInvoker,
        evaluator_ids: list[str],
        report: Callable[[CaseResult], None],
        stop: threading.Event,
    ) -> list[Case]:
        """Run every case, hand each finished one to ``report``; return the unreported ones."""
        evaluation = _evaluation()
        unknown = [e for e in self._local_ids if e not in evaluator_ids]
        if unknown:
            raise UsageError(f"local evaluator id(s) {unknown} are not declared on the experiment")
        remote_ids = [e for e in evaluator_ids if e not in self._local_ids]
        if not remote_ids and self._local_evaluator is None:
            raise UsageError("no evaluators to score with")

        runner: Any = self._runner or evaluation.OnDemandEvaluationDatasetRunner(
            region=self._region
        )
        collector: Any = self._collector or _SharedSpanWait(
            evaluation.CloudWatchAgentSpanCollector(
                log_group_name=self._event_log_group,
                region=self._region or runner.region,
            ),
            self._span_timeout,
        )
        recorder = _RecordingInvoker(invoker, stop)
        config = evaluation.EvaluationRunConfig(
            # The runner needs at least one evaluator id; with only local evaluators the
            # remote scores are ignored below (remote_ids is empty).
            evaluator_config=evaluation.EvaluatorConfig(
                evaluator_ids=remote_ids or [evaluator_ids[0]]
            ),
            evaluation_delay_seconds=self._delay,
            max_concurrent_scenarios=self._concurrency,
        )
        dataset = evaluation.Dataset(scenarios=[case_to_scenario(c) for c in cases])
        _look_up_evaluators(runner, remote_ids)
        _probe_evaluate(runner, remote_ids)
        progress = (
            _Progress(self._progress, sum(len(c.turns) for c in cases), self._delay)
            if self._progress is not None
            else None
        )
        outcome = self._run_until_stopped(
            runner, config, dataset, recorder, collector, stop, progress
        )
        if outcome is None:
            return list(cases)  # stopped before the runner returned: nothing was scored

        by_id = {c.case_id: c for c in cases}
        unreported: list[Case] = []
        for scenario_result in outcome.scenario_results:
            case = by_id[scenario_result.scenario_id]
            session = recorder.sessions.get(scenario_result.session_id, _Session())
            result = self._assemble(case, scenario_result, session, remote_ids)
            if result is None:
                unreported.append(case)
            else:
                report(result)
        return unreported

    def _run_until_stopped(
        self,
        runner: Any,
        config: Any,
        dataset: Any,
        recorder: _RecordingInvoker,
        collector: Any,
        stop: threading.Event,
        progress: _Progress | None = None,
    ) -> Any:
        """``runner.run(...)``, or None when a stop made this stop waiting for it.

        The runner is one blocking call: it waits for spans to land (minutes by default), collects
        them and scores, and never looks at ``stop``. It runs on a daemon thread so a stop is
        acted on at once. A turn already being asked of the agent gets ``stop_grace_seconds``;
        then the runner is left behind, and the process may exit while it is still waiting.
        """
        box: dict[str, Any] = {}
        finished = threading.Event()

        def work() -> None:
            try:
                box["outcome"] = runner.run(config, dataset, recorder, collector)
            except BaseException as exc:  # noqa: BLE001 - handed to the thread that called execute
                box["error"] = exc
            finally:
                finished.set()

        threading.Thread(target=work, name="omni-experiments-runner", daemon=True).start()
        deadline: float | None = None
        while not finished.wait(_STOP_POLL_SECONDS):
            if not stop.is_set():
                if progress is not None:
                    progress.poll(recorder, time.monotonic())
                continue
            if deadline is None:
                deadline = time.monotonic() + self._stop_grace
            with recorder.lock:
                in_flight = recorder.inflight
            if in_flight == 0 or time.monotonic() >= deadline:
                return None
        if "error" in box:
            raise box["error"]
        return box["outcome"]

    def _assemble(
        self, case: Case, scenario_result: Any, session: _Session, remote_ids: list[str]
    ) -> CaseResult | None:
        """One case from the runner's result and the recorded turns; None when stopped unreported."""
        result = CaseResult(
            case=case,
            execution_status=COMPLETED,
            session_id=scenario_result.session_id,
            started_at=session.started_at,
            completed_at=session.completed_at,
        )
        for turn, output in zip(case.turns, session.outputs, strict=False):
            no_trace = (
                output.status == TARGET_ERROR and output.status_reason == "TARGET_INVOKE_ERROR"
            )
            result.turns.append(
                TurnRecord(
                    trace_id=None if no_trace else output.trace_id,
                    latency_ms=output.latency_ms,
                    input=turn.input,
                    expected_response=turn.expected_response,
                    output=output.output_text if output.status == COMPLETED else None,
                )
            )
        failed = next((o for o in session.outputs if o.status != COMPLETED), None)
        if failed is not None:
            result.execution_status = failed.status
            result.status_reason = failed.status_reason or "TARGET_RESPONSE_INVALID"
            result.status_detail = failed.error
            return result
        if len(session.outputs) < len(case.turns):
            if session.stopped:
                return None  # stopped before it finished: the run loop reports it NOT_RUN
            # The runner failed the scenario without a failed turn of ours (a runner error).
            result.execution_status = TARGET_ERROR
            result.status_reason = "TARGET_INVOKE_ERROR"
            result.status_detail = str(scenario_result.error or "the scenario did not run")
            return result

        # Every turn completed: score it.
        if scenario_result.status == "COMPLETED":
            raw = {r.evaluator_id: list(r.results) for r in scenario_result.evaluator_results}
            result.evaluators = [
                evaluator_result_from_agentcore(e, raw.get(e, [])) for e in remote_ids
            ]
        else:  # the runner failed after the agent answered: collecting spans or Evaluate
            detail = str(scenario_result.error or "AgentCore evaluation failed")[:_ERROR_DETAIL_MAX]
            code = "SCORING_THROTTLED" if "hrottl" in detail else "SCORING_ERROR"
            result.evaluators = [
                EvaluatorResult(e, error_code=code, error_message=detail) for e in remote_ids
            ]
        if self._local_evaluator is not None:
            result.evaluators += self._score_locally(case, session.outputs)
        return result

    def _score_locally(self, case: Case, outputs: list[AgentOutput]) -> list[EvaluatorResult]:
        assert self._local_evaluator is not None  # noqa: S101 - checked by the caller
        try:
            scored = [
                s
                for s in self._local_evaluator.score(case, outputs)
                if s.evaluator_id in self._local_ids
            ]
        except Exception as exc:  # noqa: BLE001 - a custom evaluator's failure is a scoring error
            message = f"{type(exc).__name__}: {exc}"
            return [
                EvaluatorResult(e, error_code="SCORING_ERROR", error_message=message)
                for e in self._local_ids
            ]
        have = {s.evaluator_id for s in scored}
        return scored + [
            EvaluatorResult(e, error_code="EVALUATOR_ERROR", error_message="no result")
            for e in self._local_ids
            if e not in have
        ]
