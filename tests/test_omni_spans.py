# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local mode with AgentCore evaluators: the agent's spans read from .omni, scored by Evaluate."""

from __future__ import annotations

import base64
import json
import threading
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import pytest

from omni_experiments import cli
from omni_experiments.agentcore import AgentCoreEngine
from omni_experiments.http_invoker import phantom_parent_span_id
from omni_experiments.local import LocalExperimentsApi
from omni_experiments.omni_spans import OmniSpanCollector, SessionTraces, TraceRecordingInvoker
from omni_experiments.runner import run_experiment
from omni_experiments.types import COMPLETED, AgentOutput, EvaluatorResult

_evaluation: Any = pytest.importorskip("bedrock_agentcore.evaluation")
OnDemandEvaluationDatasetRunner: Any = _evaluation.OnDemandEvaluationDatasetRunner

if TYPE_CHECKING:
    from pathlib import Path

    from omni_experiments.types import Case

NOW = datetime(2026, 11, 18, tzinfo=timezone.utc)
CASES = [
    {"case_id": "capital", "input": "capital of France?", "expected_response": "Paris"},
    {"case_id": "math", "input": "math: 2+2?", "expected_response": "4"},
]
RULE: dict[str, Any] = {
    "caseCriteria": [
        {"evaluator": {"evaluatorId": "Builtin.Helpfulness", "threshold": {"minScore": 0.5}}}
    ],
    "gates": [{"metric": {"passRate": {}}, "bound": {"min": 0.9}}],
}


def _kv(attrs: dict[str, Any]) -> list[dict[str, Any]]:
    def value(v: Any) -> dict[str, Any]:
        if isinstance(v, bool):
            return {"boolValue": v}
        if isinstance(v, int):
            return {"intValue": str(v)}
        if isinstance(v, float):
            return {"doubleValue": v}
        return {"stringValue": str(v)}

    return [{"key": k, "value": value(v)} for k, v in attrs.items()]


def _export(spans: list[dict[str, Any]], resource: dict[str, Any] | None = None) -> str:
    return json.dumps(
        {
            "resourceSpans": [
                {
                    "resource": {"attributes": _kv(resource or {"service.name": "agent"})},
                    "scopeSpans": [
                        {"scope": {"name": "strands.telemetry", "version": "1"}, "spans": spans}
                    ],
                }
            ]
        }
    )


def _span(
    trace_id: str, span_id: str, parent: str | None, name: str, **extra: Any
) -> dict[str, Any]:
    span: dict[str, Any] = {
        "traceId": trace_id,
        "spanId": span_id,
        "name": name,
        "kind": 2 if parent and parent == phantom_parent_span_id(trace_id) else 1,
        "startTimeUnixNano": "1000",
        "endTimeUnixNano": "2000",
        "attributes": _kv(extra.pop("attributes", {})),
        "status": {"code": 1},
    }
    if parent:
        span["parentSpanId"] = parent
    span.update(extra)
    return span


class _Agent:
    """An instrumented agent: answers, and exports its spans to .omni like the CloudWatch Omni
    extension's collector, the child first and the root (whose parent is the traceparent's) after."""

    def __init__(self, omni: Path, answers: dict[str, str]) -> None:
        self._path = omni / "traces.jsonl"
        self._answers = answers
        self._lock = threading.Lock()

    def invoke(self, turn_input: str, session_id: str, trace_id: str) -> AgentOutput:
        key = next(k for k in self._answers if k in turn_input)
        answer = self._answers[key]
        root = f"{abs(hash(trace_id)) % 16**16:016x}"
        child = _span(
            trace_id,
            f"{(abs(hash(trace_id)) + 1) % 16**16:016x}",
            root,
            "chat",
            events=[
                {"name": "gen_ai.user.message", "attributes": _kv({"content": turn_input})},
                {
                    "name": "gen_ai.choice",
                    "attributes": _kv({"message": answer, "finish_reason": "end_turn"}),
                },
            ],
        )
        top = _span(
            trace_id,
            root,
            phantom_parent_span_id(trace_id),
            "invoke_agent",
            attributes={"gen_ai.operation.name": "invoke_agent"},
        )
        with self._lock, self._path.open("a") as out:
            out.write(_export([child]) + "\n")
            out.write(_export([top]) + "\n")
        return AgentOutput(answer, trace_id, COMPLETED, latency_ms=3)


def _session_level(_evaluator_id: str) -> str:
    return "SESSION"


def _runner(scores: dict[str, float], requests: list[dict[str, Any]]) -> Any:
    runner: Any = OnDemandEvaluationDatasetRunner(region="us-east-1")

    def evaluate(evaluator_id: str, request: dict[str, Any]) -> list[dict[str, Any]]:
        requests.append(request)
        text = json.dumps(request)
        value = next(v for k, v in scores.items() if k in text)
        return [{"evaluatorId": evaluator_id, "value": value}]

    runner._call_evaluator = evaluate
    runner._get_evaluator_level = _session_level
    runner._client = None  # no permission probe
    return runner


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    (tmp_path / ".omni").mkdir()
    (tmp_path / "cases.jsonl").write_text("\n".join(json.dumps(c) for c in CASES) + "\n")
    return tmp_path


# ------------------------------------------------------------------ the collector


def test_spans_are_found_by_the_turns_trace_and_converted_to_adot(tmp_path: Path) -> None:
    traces = SessionTraces()
    trace = "ab" * 16
    traces.add("sess-1", trace)
    root = "1" * 16
    lines = [
        # base64 ids, as a standard OTLP/JSON exporter writes them
        _export(
            [
                _span(
                    base64.b64encode(bytes.fromhex(trace)).decode(),
                    base64.b64encode(bytes.fromhex("2" * 16)).decode(),
                    base64.b64encode(bytes.fromhex(root)).decode(),
                    "tool",
                    attributes={"gen_ai.tool.name": "search"},
                )
            ]
        ),
        _export(
            [
                _span(
                    trace,
                    root,
                    phantom_parent_span_id(trace),
                    "invoke_agent",
                    events=[
                        {"name": "gen_ai.user.message", "attributes": _kv({"content": "hi"})},
                        {"name": "gen_ai.choice", "attributes": _kv({"message": "hello"})},
                    ],
                )
            ]
        ),
        _export([_span("cd" * 16, "3" * 16, None, "someone else's")]),
    ]
    (tmp_path / "traces.jsonl").write_text("\n".join(lines) + "\n")
    (tmp_path / "logs.jsonl").write_text(
        json.dumps(
            {
                "resourceLogs": [
                    {
                        "resource": {"attributes": []},
                        "scopeLogs": [
                            {
                                "scope": {"name": "strands"},
                                "logRecords": [
                                    {
                                        "traceId": trace,
                                        "spanId": root,
                                        "timeUnixNano": "1500",
                                        "body": {"stringValue": "event"},
                                    }
                                ],
                            }
                        ],
                    }
                ]
            }
        )
        + "\n"
    )
    docs = OmniSpanCollector(tmp_path, traces, max_wait_seconds=0, from_start=True).collect(
        "sess-1", NOW, NOW
    )
    spans = [d for d in docs if "kind" in d]
    assert sorted(d["spanId"] for d in spans) == ["1" * 16, "2" * 16]
    top = next(d for d in spans if d["name"] == "invoke_agent")
    assert (top["traceId"], top["kind"], top["status"], top["scope"]["name"]) == (
        trace,
        "SERVER",
        {"code": "OK"},
        "strands.telemetry",
    )
    assert (
        top["attributes"]["session.id"] == "sess-1"
    )  # given the session's id, as CloudWatch filters on it
    conversation = [
        d for d in docs if "body" in d and isinstance(d["body"], dict) and "input" in d["body"]
    ]
    assert conversation[0]["body"]["output"]["messages"][0]["content"]["message"] == "hello"
    assert any(d.get("body") == "event" for d in docs)  # the trace's log records come too


def test_a_session_is_found_by_its_session_id_when_the_agent_starts_its_own_trace(
    tmp_path: Path,
) -> None:
    (tmp_path / "traces.jsonl").write_text(
        _export([_span("ef" * 16, "4" * 16, None, "agent")], resource={"session.id": "sess-2"})
        + "\n"
    )
    docs = OmniSpanCollector(
        tmp_path, SessionTraces(), max_wait_seconds=0, from_start=True
    ).collect("sess-2", NOW, NOW)
    assert [d["spanId"] for d in docs] == ["4" * 16]


def test_the_collector_waits_for_the_root_span_then_stops(tmp_path: Path) -> None:
    traces = SessionTraces()
    trace = "12" * 16
    traces.add("s", trace)
    path = tmp_path / "traces.jsonl"
    path.write_text(_export([_span("99" * 16, "9" * 16, None, "an earlier run's")]) + "\n")
    now = [0.0]
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds
        if len(sleeps) == 3:  # the root arrives in a later export
            with path.open("a") as out:
                out.write(
                    _export([_span(trace, "6" * 16, phantom_parent_span_id(trace), "root")]) + "\n"
                )

    collector = OmniSpanCollector(
        tmp_path, traces, max_wait_seconds=30, sleep=sleep, clock=lambda: now[0]
    )
    # The child is exported first, after the collector was built; the earlier run's span isn't read.
    with path.open("a") as out:
        out.write(_export([_span(trace, "5" * 16, "6" * 16, "child")]) + "\n")
    docs = collector.collect("s", NOW, NOW)
    assert len(sleeps) == 3
    assert sorted(d["name"] for d in docs) == ["child", "root"]


def test_an_agent_that_starts_its_own_trace_is_complete_without_waiting(tmp_path: Path) -> None:
    traces = SessionTraces()
    traces.add("s", "56" * 16)  # the trace the SDK sent, which the agent didn't continue
    sleeps: list[float] = []
    collector = OmniSpanCollector(tmp_path, traces, max_wait_seconds=30, sleep=sleeps.append)
    (tmp_path / "traces.jsonl").write_text(
        _export([_span("78" * 16, "7" * 16, None, "own root")], resource={"session.id": "s"}) + "\n"
    )
    docs = collector.collect("s", NOW, NOW)
    assert sleeps == []
    assert [d["name"] for d in docs] == ["own root"]


def test_a_truncated_trace_file_is_read_again_from_its_start(tmp_path: Path) -> None:
    path = tmp_path / "traces.jsonl"
    path.write_text(_export([_span("aa" * 16, "a" * 16, None, "old")]) * 50 + "\n")
    traces = SessionTraces()
    trace = "bc" * 16
    traces.add("s", trace)
    collector = OmniSpanCollector(tmp_path, traces, max_wait_seconds=0)
    path.write_text(_export([_span(trace, "b" * 16, phantom_parent_span_id(trace), "root")]) + "\n")
    assert [d["name"] for d in collector.collect("s", NOW, NOW)] == ["root"]


def test_a_failed_turn_is_not_waited_for(tmp_path: Path) -> None:
    traces = SessionTraces()

    class Down:
        def invoke(self, turn_input: str, session_id: str, trace_id: str) -> AgentOutput:
            del turn_input, session_id
            return AgentOutput("", trace_id, "TARGET_ERROR", status_reason="TARGET_INVOKE_ERROR")

    TraceRecordingInvoker(Down(), traces).invoke("hi", "s", "de" * 16)
    assert traces.of("s") == []


def test_without_spans_the_collector_gives_up_after_its_wait(tmp_path: Path) -> None:
    traces = SessionTraces()
    traces.add("s", "34" * 16)
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    docs = OmniSpanCollector(
        tmp_path, traces, max_wait_seconds=5, sleep=sleep, clock=lambda: now[0]
    ).collect("s", NOW, NOW)
    assert docs == []
    assert now[0] >= 4


# ------------------------------------------------------------------- end to end


def test_a_local_run_scores_omni_spans_with_agentcore_and_computes_the_verdict(
    workspace: Path,
) -> None:
    omni = workspace / ".omni"
    traces = SessionTraces()
    requests: list[dict[str, Any]] = []
    engine = AgentCoreEngine(
        runner=_runner({"Paris": 0.9, "five": 0.1}, requests),
        span_collector=OmniSpanCollector(omni, traces, max_wait_seconds=5),
        evaluation_delay_seconds=0,
    )
    agent = TraceRecordingInvoker(_Agent(omni, {"capital": "Paris", "math": "five"}), traces)
    result = run_experiment(
        dataset=str(workspace / "cases.jsonl"),
        agent_endpoint="http://localhost:9/agent",
        service_name="local",
        environment="local",
        api=LocalExperimentsApi(workspace),
        engine=engine,
        agent_invoker=agent,
        rule=RULE,
        run_id="ac-1",
    )
    assert (result.verdict, result.verdict_reason) == ("FAILED", "pass rate 50% (required 90%)")
    assert [c.case_id for c in result.failed_cases] == ["math"]
    # Evaluate got each session's spans from .omni, with the session's id.
    assert len(requests) == 2
    for request in requests:
        spans = [d for d in request["evaluationInput"]["sessionSpans"] if "kind" in d]
        assert {s["name"] for s in spans} == {"chat", "invoke_agent"}
        assert len({s["attributes"]["session.id"] for s in spans}) == 1


class _Mixed:
    evaluator_id = "length"

    def score(self, case: Case, outputs: list[AgentOutput]) -> list[EvaluatorResult]:
        return [EvaluatorResult("length", score=float(len(outputs[-1].output_text)))]


def test_code_and_agentcore_evaluators_score_the_same_run(workspace: Path) -> None:
    omni = workspace / ".omni"
    traces = SessionTraces()
    engine = AgentCoreEngine(
        runner=_runner({"Paris": 0.9, "five": 0.9}, []),
        span_collector=OmniSpanCollector(omni, traces, max_wait_seconds=5),
        evaluation_delay_seconds=0,
        local_evaluator=_Mixed(),
        local_evaluator_ids=["length"],
    )
    api = LocalExperimentsApi(workspace)
    result = run_experiment(
        dataset=str(workspace / "cases.jsonl"),
        agent_endpoint="http://localhost:9/agent",
        service_name="local",
        environment="local",
        api=api,
        engine=engine,
        agent_invoker=TraceRecordingInvoker(
            _Agent(omni, {"capital": "Paris", "math": "five"}), traces
        ),
        rule=RULE,
        evaluators=["length"],
        run_id="mixed",
    )
    assert result.verdict == "PASSED"
    cases = api.cases(result.experiment_id, "mixed")
    assert {e["evaluatorId"] for e in cases["capital"]["evaluators"]} == {
        "Builtin.Helpfulness",
        "length",
    }


def _reachable(_url: str) -> None:
    return None


def _caller(*_args: object) -> str:
    return "arn:aws:sts::111122223333:assumed-role/dev"


def _no_service(*_args: object, **_kwargs: object) -> Any:
    pytest.fail("called the Experiments service")


def test_cli_local_with_an_agentcore_evaluator(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from .test_local import _Agent as HttpAgent  # the loopback HTTP agent

    server_mod = pytest.importorskip("http.server")
    server = server_mod.HTTPServer(("127.0.0.1", 0), HttpAgent)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    built: list[dict[str, Any]] = []

    def engine(**kwargs: Any) -> AgentCoreEngine:
        built.append(kwargs)
        return AgentCoreEngine(runner=_runner({"": 0.9}, []), **kwargs)

    monkeypatch.setattr(cli, "AgentCoreEngine", engine)
    monkeypatch.setattr(
        cli.local_run,
        "check_aws_credentials",
        _caller,
    )
    monkeypatch.setattr(cli, "create_client", _no_service)
    monkeypatch.chdir(workspace)
    (workspace / ".omni" / "traces.jsonl").write_text("")
    try:
        code = cli.main(
            [
                "run",
                "--local",
                "--dataset",
                "cases.jsonl",
                "--agent-endpoint",
                f"http://127.0.0.1:{server.server_port}/invoke",
                "--evaluator",
                "Builtin.Helpfulness",
                "--span-timeout-seconds",
                "0",
                "--evaluation-delay",
                "0",
                "--experiment",
                "e",
                "--run-id",
                "r",
            ]
        )
    finally:
        server.shutdown()
    err = capsys.readouterr().err
    assert code == 0
    assert "AgentCore evaluators Builtin.Helpfulness" in err
    assert built[0]["evaluation_delay_seconds"] == 0
    assert isinstance(built[0]["span_collector"], OmniSpanCollector)
    run = json.loads(next((workspace / ".omni").rglob("r/run.json")).read_text())
    assert run["local"]["evaluators"] == [
        {"evaluatorId": "Builtin.Helpfulness", "kind": "agentcore"}
    ]


def test_cli_local_agentcore_evaluators_need_working_credentials(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from omni_experiments.errors import UsageError

    def expired(*_a: Any) -> str:
        raise UsageError(
            "AgentCore evaluators score with AgentCore Evaluate, which needs AWS credentials, and these don't work: expired"
        )

    monkeypatch.setattr(cli.local_run, "check_aws_credentials", expired)
    monkeypatch.setattr(cli.local_run, "check_agent_reachable", _reachable)
    monkeypatch.chdir(workspace)
    code = cli.main(
        [
            "run",
            "--local",
            "--dataset",
            "cases.jsonl",
            "--agent-endpoint",
            "http://127.0.0.1:9/x",
            "--evaluator",
            "Builtin.Helpfulness",
        ]
    )
    assert code == 3
    assert "needs AWS credentials" in capsys.readouterr().err
    assert not (workspace / ".omni" / "experiments").exists()


# ------------------------------------------------------------ a live control agent


def test_with_a_control_agent_each_runs_spans_are_its_own(workspace: Path) -> None:
    from omni_experiments.runner import LiveControl

    omni = workspace / ".omni"
    (omni / "traces.jsonl").write_text("")

    def engine(requests: list[dict[str, Any]], traces: SessionTraces) -> AgentCoreEngine:
        return AgentCoreEngine(
            runner=_runner({"Paris": 0.9, "five": 0.1, "4": 0.9}, requests),
            span_collector=OmniSpanCollector(omni, traces, max_wait_seconds=5),
            evaluation_delay_seconds=0,
        )

    # Both agents export to the same .omni/traces.jsonl, as they do through the CloudWatch Omni
    # extension.
    target_traces, control_traces = SessionTraces(), SessionTraces()
    target_requests: list[dict[str, Any]] = []
    control_requests: list[dict[str, Any]] = []
    control = LiveControl(
        "http://localhost:9/control",
        engine(control_requests, control_traces),
        TraceRecordingInvoker(_Agent(omni, {"capital": "Paris", "math": "4"}), control_traces),
    )
    api = LocalExperimentsApi(workspace)
    vs_control: dict[str, Any] = {
        "caseCriteria": RULE["caseCriteria"],
        "gates": [{"metric": {"regressedCases": {}}, "bound": {"max": 0}}],
    }
    result = run_experiment(
        dataset=str(workspace / "cases.jsonl"),
        agent_endpoint="http://localhost:9/agent",
        service_name="local",
        environment="local",
        api=api,
        engine=engine(target_requests, target_traces),
        agent_invoker=TraceRecordingInvoker(
            _Agent(omni, {"capital": "Paris", "math": "five"}), target_traces
        ),
        rule=vs_control,
        live_control=control,
        run_id="ac",
    )
    # The control answered math right and the run didn't: a regression, judged from each run's
    # own spans.
    assert (result.verdict, result.verdict_reason) == ("FAILED", "regressed cases 1 (maximum 0)")
    scores = {
        run_id: {
            case_id: case["evaluators"][0]["score"]
            for case_id, case in api.cases(result.experiment_id, run_id).items()
        }
        for run_id in ("ac", "ac-control")
    }
    assert scores == {
        "ac": {"capital": 0.9, "math": 0.1},
        "ac-control": {"capital": 0.9, "math": 0.9},
    }

    def sessions(requests: list[dict[str, Any]]) -> dict[str, set[str]]:
        """Each scored session's id, with the trace ids of the spans sent for it."""
        out: dict[str, set[str]] = {}
        for request in requests:
            spans = [d for d in request["evaluationInput"]["sessionSpans"] if "kind" in d]
            (session,) = {s["attributes"]["session.id"] for s in spans}
            out[session] = {s["traceId"] for s in spans}
        return out

    target_sessions, control_sessions = sessions(target_requests), sessions(control_requests)
    assert len(target_sessions) == len(control_sessions) == 2
    assert not set(target_sessions) & set(control_sessions)
    for session, trace_ids in target_sessions.items():
        assert trace_ids == set(target_traces.of(session))
    for session, trace_ids in control_sessions.items():
        assert trace_ids == set(control_traces.of(session))
    # The sessions' ids are on the cases, so each run's cases link to their own spans.
    stored = {
        run_id: {c["sessionId"] for c in api.cases(result.experiment_id, run_id).values()}
        for run_id in ("ac", "ac-control")
    }
    assert stored == {"ac": set(target_sessions), "ac-control": set(control_sessions)}


def test_cli_local_with_a_control_agent_and_an_agentcore_evaluator(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from .test_local import _Agent as HttpAgent  # the loopback HTTP agent

    server_mod = pytest.importorskip("http.server")
    servers = [server_mod.HTTPServer(("127.0.0.1", 0), HttpAgent) for _ in range(2)]
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    built: list[dict[str, Any]] = []
    checked: list[object] = []

    def engine(**kwargs: Any) -> AgentCoreEngine:
        built.append(kwargs)
        return AgentCoreEngine(runner=_runner({"": 0.9}, []), **kwargs)

    def caller(*args: object) -> str:
        checked.append(args)
        return _caller()

    monkeypatch.setattr(cli, "AgentCoreEngine", engine)
    monkeypatch.setattr(cli.local_run, "check_aws_credentials", caller)
    monkeypatch.setattr(cli, "create_client", _no_service)
    monkeypatch.chdir(workspace)
    (workspace / ".omni" / "traces.jsonl").write_text("")
    target, control = (f"http://127.0.0.1:{s.server_port}/invoke" for s in servers)
    try:
        code = cli.main(
            [
                "run",
                "--local",
                "--dataset",
                "cases.jsonl",
                "--agent-endpoint",
                target,
                "--control-endpoint",
                control,
                "--evaluator",
                "Builtin.Helpfulness",
                "--span-timeout-seconds",
                "0",
                "--evaluation-delay",
                "0",
                "--experiment",
                "e",
                "--run-id",
                "r",
            ]
        )
    finally:
        for server in servers:
            server.shutdown()
    err = capsys.readouterr().err
    assert code == 0
    assert len(checked) == 1  # the credentials are checked once for the run
    assert err.count("AgentCore evaluators Builtin.Helpfulness") == 1
    # One engine per agent, each with its own span collector.
    assert len(built) == 2
    assert built[0]["span_collector"] is not built[1]["span_collector"]
    assert "[local] control: running" in err
    control_run = json.loads(next((workspace / ".omni").rglob("r-control/run.json")).read_text())
    assert (control_run["role"], control_run["targetRunId"]) == ("CONTROL", "r")
