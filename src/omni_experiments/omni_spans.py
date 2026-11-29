# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The agent's spans from the workspace's ``.omni`` folder, for AgentCore ``Evaluate``.

In local mode the agent sends its telemetry to the CloudWatch Omni extension's local collector,
which appends it to ``.omni/traces.jsonl`` (OTLP/JSON ``{"resourceSpans": [...]}``, one export per line) and
``.omni/logs.jsonl`` (``{"resourceLogs": [...]}``). :class:`OmniSpanCollector` is a span collector
for :class:`~omni_experiments.agentcore.AgentCoreEngine`: for each session it finds that session's
spans there and returns them as the ADOT documents ``Evaluate`` takes, the same documents
AgentCore's CloudWatch collector reads from ``aws/spans``.

A span belongs to a session when its trace is one the SDK started for the session's turns (each
turn sends a ``traceparent`` with a new trace id, which an instrumented agent continues), or when
it, or its resource, has ``session.id`` set to the session id. Every span of a matched trace is
returned, and every log record of one. Spans become ADOT documents with AgentCore's own converter
(``bedrock_agentcore.evaluation.span_to_adot_serializer``), so span events (``gen_ai.*``) become
the same conversation records ``Evaluate`` reads from CloudWatch.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import importlib
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from omni_experiments.http_invoker import phantom_parent_span_id

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import datetime

    from omni_experiments.providers import AgentInvoker
    from omni_experiments.types import AgentOutput, JsonDict

# An unset kind (0, or none in the JSON) is INTERNAL, the OTel default.
_KINDS = {0: "INTERNAL", 1: "INTERNAL", 2: "SERVER", 3: "CLIENT", 4: "PRODUCER", 5: "CONSUMER"}
_STATUS = {0: "UNSET", 1: "OK", 2: "ERROR"}
DEFAULT_SPAN_WAIT_SECONDS = 30.0
_POLL_SECONDS = 1.0


class SessionTraces:
    """The trace ids the SDK sent on each session's turns."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_session: dict[str, list[str]] = {}

    def add(self, session_id: str, trace_id: str) -> None:
        with self._lock:
            self._by_session.setdefault(session_id, []).append(trace_id.lower())

    def of(self, session_id: str) -> list[str]:
        with self._lock:
            return list(self._by_session.get(session_id, []))


class TraceRecordingInvoker:
    """An ``AgentInvoker`` that notes each turn's trace id under its session, then calls ``invoker``."""

    def __init__(self, invoker: AgentInvoker, traces: SessionTraces) -> None:
        self._invoker = invoker
        self._traces = traces

    def __getattr__(self, name: str) -> Any:
        return getattr(self._invoker, name)

    def invoke(self, turn_input: str, session_id: str, trace_id: str) -> AgentOutput:
        output = self._invoker.invoke(turn_input, session_id, trace_id)
        # A turn the agent didn't answer may have no spans: don't wait for them.
        if output.status == "COMPLETED":
            self._traces.add(session_id, trace_id)
        return output


# ------------------------------------------------------------------------- OTLP/JSON


def _hex_id(value: Any, size: int) -> str | None:
    """An OTLP/JSON id as lowercase hex: hex already (as the extension writes), or base64."""
    if not isinstance(value, str) or not value:
        return None
    text = value.strip()
    if len(text) == size * 2:
        try:
            int(text, 16)
        except ValueError:
            pass
        else:
            return text.lower()
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        return None
    return raw.hex() if len(raw) == size else None


def any_value(value: Any) -> Any:
    """An OTLP ``AnyValue`` as plain JSON."""
    if not isinstance(value, dict):
        return value
    if "stringValue" in value:
        return value["stringValue"]
    if "boolValue" in value:
        return bool(value["boolValue"])
    if "intValue" in value:
        try:
            return int(value["intValue"])
        except (TypeError, ValueError):
            return value["intValue"]
    if "doubleValue" in value:
        return float(value["doubleValue"])
    if "arrayValue" in value:
        return [any_value(v) for v in (value["arrayValue"] or {}).get("values") or []]
    if "kvlistValue" in value:
        return attributes((value["kvlistValue"] or {}).get("values"))
    if "bytesValue" in value:
        return value["bytesValue"]
    return None


def attributes(items: Any) -> dict[str, Any]:
    """OTLP ``KeyValue`` list as a dict."""
    out: dict[str, Any] = {}
    for item in items or []:
        if isinstance(item, dict) and isinstance(item.get("key"), str):
            out[item["key"]] = any_value(item.get("value"))
    return out


def _nanos(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _enum(value: Any, names: dict[int, str], prefix: str) -> str:
    if isinstance(value, int):
        return names.get(value, names[0])
    if isinstance(value, str):
        name = value.removeprefix(prefix)
        return names[0] if name in ("", "UNSPECIFIED") else name
    return names[0]


def _named(name: str) -> str:
    """``Kind.NAME``: AgentCore's converter takes what follows the last dot (``str(span.kind)``)."""
    return f"Kind.{name}"


def _span_object(
    span: JsonDict, resource: dict[str, Any], scope: JsonDict
) -> SimpleNamespace | None:
    """An OTLP/JSON span shaped as the OTel SDK span AgentCore's converter reads."""
    trace_id = _hex_id(span.get("traceId"), 16)
    span_id = _hex_id(span.get("spanId"), 8)
    if trace_id is None or span_id is None:
        return None
    parent_id = _hex_id(span.get("parentSpanId"), 8)
    status = span.get("status") or {}
    return SimpleNamespace(
        context=SimpleNamespace(
            trace_id=int(trace_id, 16),
            span_id=int(span_id, 16),
            trace_flags=int(span.get("flags") or 1) & 0xFF,
        ),
        parent=SimpleNamespace(span_id=int(parent_id, 16)) if parent_id else None,
        name=span.get("name") or "",
        start_time=_nanos(span.get("startTimeUnixNano")),
        end_time=_nanos(span.get("endTimeUnixNano")),
        kind=_named(_enum(span.get("kind"), _KINDS, "SPAN_KIND_")),
        status=SimpleNamespace(
            status_code=_named(_enum(status.get("code"), _STATUS, "STATUS_CODE_"))
        ),
        attributes=attributes(span.get("attributes")),
        resource=SimpleNamespace(attributes=resource),
        instrumentation_scope=SimpleNamespace(
            name=scope.get("name") or "", version=scope.get("version") or ""
        ),
        events=[
            SimpleNamespace(name=e.get("name") or "", attributes=attributes(e.get("attributes")))
            for e in span.get("events") or []
            if isinstance(e, dict)
        ],
        trace_hex=trace_id,
    )


def _log_document(record: JsonDict, resource: dict[str, Any], scope: JsonDict) -> JsonDict | None:
    """An OTLP/JSON log record as the ADOT log document CloudWatch keeps."""
    trace_id = _hex_id(record.get("traceId"), 16)
    if trace_id is None:
        return None
    doc: JsonDict = {
        "resource": {"attributes": resource},
        "scope": {"name": scope.get("name") or ""},
        "timeUnixNano": _nanos(record.get("timeUnixNano")),
        "observedTimeUnixNano": _nanos(record.get("observedTimeUnixNano"))
        or _nanos(record.get("timeUnixNano")),
        "severityNumber": record.get("severityNumber") or 0,
        "severityText": record.get("severityText") or "",
        "body": any_value(record.get("body")),
        "attributes": attributes(record.get("attributes")),
        "flags": int(record.get("flags") or 0),
        "traceId": trace_id,
    }
    span_id = _hex_id(record.get("spanId"), 8)
    if span_id is not None:
        doc["spanId"] = span_id
    return doc


class _Tail:
    """Reads the whole lines a JSONL file has gained since the last read.

    ``from_end`` starts at the file's current end, so the spans of earlier runs aren't read. A file
    that gets shorter (truncated or replaced) is read again from its start.
    """

    def __init__(self, path: Path, *, from_end: bool = True) -> None:
        self.path = path
        self._offset = 0
        if from_end:
            with contextlib.suppress(OSError):
                self._offset = path.stat().st_size

    def new_lines(self) -> list[JsonDict]:
        try:
            size = self.path.stat().st_size
            if size < self._offset:
                self._offset = 0
            with self.path.open("rb") as file:
                file.seek(self._offset)
                data = file.read()
        except FileNotFoundError:
            self._offset = 0
            return []
        end = data.rfind(b"\n")
        if end < 0:
            return []  # a line still being written
        self._offset += end + 1
        out: list[JsonDict] = []
        for line in data[: end + 1].splitlines():
            if line.strip():
                try:
                    parsed = json.loads(line)
                except ValueError:
                    continue
                if isinstance(parsed, dict):
                    out.append(parsed)
        return out


@dataclass(frozen=True)
class SpanSummary:
    """What ``.omni/traces.jsonl`` holds: its spans, their traces and sessions, and the
    ``service.name`` values on their resources."""

    spans: int
    traces: int
    sessions: int
    service_names: tuple[str, ...]


def summarize_spans(path: str | Path) -> SpanSummary | None:
    """The spans in an OTLP/JSON file such as ``.omni/traces.jsonl``, or None when there is no
    such file. Read a line at a time; a line that isn't a JSON object, or a span without valid
    ids, is skipped, as the collector skips it."""
    traces: set[str] = set()
    sessions: set[str] = set()
    services: set[str] = set()
    spans = 0
    file = Path(path)
    if not file.is_file():
        return None
    with file.open("rb") as lines:
        for line in lines:
            try:
                export = json.loads(line)
            except ValueError:
                continue
            if not isinstance(export, dict):
                continue
            for rs in export.get("resourceSpans") or []:
                if not isinstance(rs, dict):
                    continue
                resource = attributes((rs.get("resource") or {}).get("attributes"))
                for ss in rs.get("scopeSpans") or rs.get("instrumentationLibrarySpans") or []:
                    if not isinstance(ss, dict):
                        continue
                    scope = ss.get("scope") or ss.get("instrumentationLibrary") or {}
                    for raw in ss.get("spans") or []:
                        if not isinstance(raw, dict):
                            continue
                        span = _span_object(raw, resource, scope)
                        if span is None:
                            continue
                        spans += 1
                        traces.add(span.trace_hex)
                        session = span.attributes.get("session.id") or resource.get("session.id")
                        if isinstance(session, str):
                            sessions.add(session)
                        service = resource.get("service.name")
                        if isinstance(service, str):
                            services.add(service)
    return SpanSummary(spans, len(traces), len(sessions), tuple(sorted(services)))


class OmniSpanCollector:
    """A span collector over ``.omni/traces.jsonl`` and ``.omni/logs.jsonl``.

    ``collect`` waits up to ``max_wait_seconds`` for the session's spans: until every trace the
    session's turns started has its root span (agents export a trace's spans in batches, its root
    last). Then, or when the time is up, it returns what it found, as ADOT documents.
    """

    def __init__(
        self,
        omni_dir: str | Path,
        traces: SessionTraces,
        *,
        max_wait_seconds: float = DEFAULT_SPAN_WAIT_SECONDS,
        poll_interval_seconds: float = _POLL_SECONDS,
        from_start: bool = False,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        omni = Path(omni_dir)
        # Built before the first turn: only what the agent exports from now on is read.
        self._spans = _Tail(omni / "traces.jsonl", from_end=not from_start)
        self._logs = _Tail(omni / "logs.jsonl", from_end=not from_start)
        self._traces = traces
        self.max_wait_seconds = max_wait_seconds
        self._poll = poll_interval_seconds
        self._sleep = sleep
        self._clock = clock
        self._lock = threading.Lock()
        # Every span and log record read so far, by trace id.
        self._by_trace: dict[str, list[SimpleNamespace]] = {}
        self._logs_by_trace: dict[str, list[JsonDict]] = {}
        self._by_session: dict[str, set[str]] = {}

    def _read(self) -> None:
        with self._lock:
            for export in self._spans.new_lines():
                for rs in export.get("resourceSpans") or []:
                    resource = attributes((rs.get("resource") or {}).get("attributes"))
                    for ss in rs.get("scopeSpans") or rs.get("instrumentationLibrarySpans") or []:
                        scope = ss.get("scope") or ss.get("instrumentationLibrary") or {}
                        for raw in ss.get("spans") or []:
                            span = _span_object(raw, resource, scope)
                            if span is None:
                                continue
                            self._by_trace.setdefault(span.trace_hex, []).append(span)
                            session = span.attributes.get("session.id") or resource.get(
                                "session.id"
                            )
                            if isinstance(session, str):
                                self._by_session.setdefault(session, set()).add(span.trace_hex)
            for export in self._logs.new_lines():
                for rl in export.get("resourceLogs") or []:
                    resource = attributes((rl.get("resource") or {}).get("attributes"))
                    for sl in rl.get("scopeLogs") or []:
                        scope = sl.get("scope") or {}
                        for raw in sl.get("logRecords") or []:
                            doc = _log_document(raw, resource, scope)
                            if doc is not None:
                                self._logs_by_trace.setdefault(doc["traceId"], []).append(doc)

    def _matched(self, session_id: str) -> tuple[list[str], bool]:
        """The session's traces that have spans, and whether the session is complete.

        Complete when every trace its turns started has the agent's root span for the turn (the
        span whose parent is the ``traceparent`` parent the SDK sent), or, for an agent that starts
        its own traces, when a trace found by the session's ``session.id`` has a root (a span
        with no parent).
        """
        started = self._traces.of(session_id)
        with self._lock:
            by_session = sorted(self._by_session.get(session_id, ()))
            wanted = list(dict.fromkeys(started + by_session))
            found = [t for t in wanted if t in self._by_trace]
            continued = bool(started) and all(
                any(
                    s.parent is not None and s.parent.span_id == _phantom_parent(t)
                    for s in self._by_trace.get(t, [])
                )
                for t in started
            )
            own_root = any(s.parent is None for t in by_session for s in self._by_trace.get(t, []))
        return found, continued or own_root

    def collect(self, session_id: str, start_time: datetime, end_time: datetime) -> list[JsonDict]:
        """The session's spans and log records as ADOT documents, oldest end first."""
        del start_time, end_time  # matched by trace and session, not by time
        deadline = self._clock() + max(0.0, float(self.max_wait_seconds))
        while True:
            self._read()
            found, complete = self._matched(session_id)
            if complete or self._clock() + self._poll > deadline:
                return self._documents(session_id, found)
            self._sleep(self._poll)

    def _documents(self, session_id: str, trace_ids: list[str]) -> list[JsonDict]:
        # Imported only when spans are scored.
        convert_strands_to_adot: Any = importlib.import_module(
            "bedrock_agentcore.evaluation.span_to_adot_serializer"
        ).convert_strands_to_adot

        with self._lock:
            spans = [s for t in trace_ids for s in self._by_trace.get(t, [])]
            logs = [d for t in trace_ids for d in self._logs_by_trace.get(t, [])]
        documents: list[JsonDict] = list(convert_strands_to_adot(spans))
        for doc in documents:
            attrs = doc.get("attributes")
            # Evaluate groups a session's spans by session.id, which CloudWatch's collector
            # filters on. A span found by its trace may not carry it: give it the session's.
            if "spanId" in doc and "kind" in doc and isinstance(attrs, dict):
                attrs.setdefault("session.id", session_id)
        documents.extend(logs)
        documents.sort(key=lambda d: d.get("endTimeUnixNano") or d.get("timeUnixNano") or 0)
        return documents


def _phantom_parent(trace_id: str) -> int:
    return int(phantom_parent_span_id(trace_id), 16)
