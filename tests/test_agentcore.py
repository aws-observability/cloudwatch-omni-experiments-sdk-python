# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The AgentCore engine, invoker and dataset source.

The engine tests drive AgentCore's real ``OnDemandEvaluationDatasetRunner`` (its scenario
executor, phases and request building) end to end against the fake Experiments API. Only the
runner's two service calls are stood in for: ``Evaluate`` and the evaluator-level lookup.
"""

from __future__ import annotations

import importlib
import io
import json
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from omni_experiments import (
    AgentCoreDatasetSource,
    AgentCoreEngine,
    AgentCoreRuntimeInvoker,
    AgentOutput,
    Case,
    EvaluatorResult,
    UsageError,
    run_experiment,
)
from omni_experiments import agentcore as agentcore_module
from omni_experiments.agentcore import evaluator_result_from_agentcore, runtime_event_log_group
from omni_experiments.types import COMPLETED, TARGET_ERROR, TurnInput

from .fake_api import FakeExperimentsApi
from .helpers import ROLE, RULE, ScriptedInvoker

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# Imported like the SDK imports it (the type check runs without it).
_evaluation: Any = importlib.import_module("bedrock_agentcore.evaluation")
Dataset: Any = _evaluation.Dataset
OnDemandEvaluationDatasetRunner: Any = _evaluation.OnDemandEvaluationDatasetRunner
PredefinedScenario: Any = _evaluation.PredefinedScenario
SimulatedScenario: Any = _evaluation.SimulatedScenario
Turn: Any = _evaluation.Turn

RUNTIME_ARN = "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/support-agent-AbC123"


# ------------------------------------------------------------------------ result mapping


def test_a_session_level_result_is_single() -> None:
    entry = evaluator_result_from_agentcore(
        "Builtin.Helpfulness", [{"value": 0.8, "label": "Very Helpful", "explanation": "good"}]
    )
    assert entry == EvaluatorResult(
        "Builtin.Helpfulness",
        score=0.8,
        label="Very Helpful",
        explanation="good",
        aggregation="SINGLE",
    )


def test_per_trace_results_take_the_lowest_score_with_unit_counts() -> None:
    entry = evaluator_result_from_agentcore(
        "Builtin.Correctness",
        [
            {"value": 0.9, "label": "Correct"},
            {"value": 0.2, "label": "Incorrect", "explanation": "wrong total"},
            {"errorCode": "ValidationException", "errorMessage": "bad span"},
        ],
    )
    assert entry.aggregation == "MIN"
    assert entry.score == 0.2
    assert entry.label == "Incorrect"
    assert entry.explanation == "wrong total"
    assert (entry.units_scored, entry.units_errored) == (2, 1)
    assert entry.error_code is None


def test_label_only_results_keep_the_last_label() -> None:
    entry = evaluator_result_from_agentcore("Custom.Tone", [{"label": "Rude"}, {"label": "Polite"}])
    assert (entry.aggregation, entry.label, entry.score) == ("LAST", "Polite", None)


def test_no_result_means_no_spans_were_found() -> None:
    assert evaluator_result_from_agentcore("Builtin.Helpfulness", []).error_code == "SPANS_MISSING"


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (
            {"errorCode": "SDKError", "errorMessage": "ThrottlingException: slow down"},
            "SCORING_THROTTLED",
        ),
        ({"errorCode": "SDKError", "errorMessage": "boom"}, "SCORING_ERROR"),
    ],
)
def test_all_errored_results_are_a_scoring_error(error: dict[str, Any], code: str) -> None:
    entry = evaluator_result_from_agentcore("Builtin.Helpfulness", [error])
    assert entry.error_code == code
    assert entry.score is None
    assert entry.error_message


# ------------------------------------------------------------------------------ invoker


class _Body:
    def __init__(self, data: bytes) -> None:
        self._data = io.BytesIO(data)

    def read(self, size: int = -1) -> bytes:
        return self._data.read(size)


class _ClientError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(f"{code}: failed")
        self.response = {"Error": {"Code": code, "Message": "failed"}}


class ReadTimeoutError(Exception):
    """Named like botocore's, which the invoker recognises by name."""


class _RuntimeClient:
    def __init__(self, replies: list[Any]) -> None:
        self.replies = replies
        self.requests: list[dict[str, Any]] = []

    def invoke_agent_runtime(self, **request: Any) -> dict[str, Any]:
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        content_type, data = reply
        return {"contentType": content_type, "response": _Body(data)}


def _invoker(client: _RuntimeClient, **kwargs: Any) -> AgentCoreRuntimeInvoker:
    return AgentCoreRuntimeInvoker(RUNTIME_ARN, client=client, sleep=lambda _s: None, **kwargs)


def test_the_invoker_sends_the_session_trace_and_templated_payload() -> None:
    client = _RuntimeClient([("application/json", b'{"result": "refunded"}')])
    out = _invoker(client, qualifier="prod").invoke("charged twice", "s" * 40, "a" * 32)

    assert (out.status, out.output_text, out.trace_id) == (COMPLETED, "refunded", "a" * 32)
    request = client.requests[0]
    assert request["agentRuntimeArn"] == RUNTIME_ARN
    assert request["runtimeSessionId"] == "s" * 40
    assert request["traceParent"].startswith("00-" + "a" * 32 + "-")
    assert request["qualifier"] == "prod"
    assert json.loads(request["payload"]) == {"prompt": "charged twice"}


def test_an_endpoint_arn_is_sent_as_the_runtime_arn_and_the_endpoint_as_qualifier() -> None:
    # InvokeAgentRuntime refuses a runtime endpoint ARN as agentRuntimeArn.
    client = _RuntimeClient([("text/plain", b"ok"), ("text/plain", b"ok")])
    endpoint_arn = RUNTIME_ARN + "/runtime-endpoint/live"
    invoker = AgentCoreRuntimeInvoker(endpoint_arn, client=client, sleep=lambda _s: None)
    assert invoker.invoke("hi", "s" * 40, "a" * 32).status == COMPLETED
    assert (client.requests[0]["agentRuntimeArn"], client.requests[0]["qualifier"]) == (
        RUNTIME_ARN,
        "live",
    )
    assert invoker.qualifier == "live"
    # The same endpoint named twice is one endpoint.
    same = AgentCoreRuntimeInvoker(endpoint_arn, qualifier="live", client=client)
    same.invoke("hi", "s" * 40, "a" * 32)
    assert client.requests[1]["agentRuntimeArn"] == RUNTIME_ARN


def test_an_endpoint_arn_and_another_qualifier_are_refused() -> None:
    with pytest.raises(UsageError, match="names endpoint 'live' but the qualifier is 'prod'"):
        AgentCoreRuntimeInvoker(
            RUNTIME_ARN + "/runtime-endpoint/live", qualifier="prod", client=object()
        )


def test_a_malformed_endpoint_arn_is_refused() -> None:
    with pytest.raises(UsageError, match="is not an AgentCore Runtime ARN"):
        AgentCoreRuntimeInvoker(RUNTIME_ARN + "/runtime-endpoint/", client=object())


def test_the_invoker_joins_an_event_stream_and_honours_output_path() -> None:
    stream = b'data: "Hello"\n\ndata: ", world"\n\n'
    client = _RuntimeClient(
        [("text/event-stream", stream), ("application/json", b'{"a": {"b": "deep"}}')]
    )
    invoker = _invoker(client)
    assert invoker.invoke("hi", "s" * 40, "a" * 32).output_text == "Hello, world"
    deep = _invoker(client, output_path="a.b").invoke("hi", "s" * 40, "a" * 32)
    assert deep.output_text == "deep"


def test_the_invoker_retries_throttling_then_succeeds() -> None:
    client = _RuntimeClient([_ClientError("ThrottlingException"), ("text/plain", b"ok")])
    assert _invoker(client).invoke("hi", "s" * 40, "a" * 32).output_text == "ok"
    assert len(client.requests) == 2


@pytest.mark.parametrize(
    ("reply", "status", "reason", "attempts"),
    [
        (_ClientError("RuntimeClientError"), TARGET_ERROR, "TARGET_RESPONSE_INVALID", 1),
        (_ClientError("ValidationException"), TARGET_ERROR, "TARGET_INVOKE_ERROR", 1),
        (_ClientError("ThrottlingException"), TARGET_ERROR, "TARGET_INVOKE_ERROR", 4),
        (ReadTimeoutError("read timed out"), "TIMED_OUT", "TURN_TIME_LIMIT", 1),
    ],
)
def test_the_invoker_turns_failures_into_turn_statuses(
    reply: Exception, status: str, reason: str, attempts: int
) -> None:
    client = _RuntimeClient([reply] * 4)
    out = _invoker(client).invoke("hi", "s" * 40, "a" * 32)
    assert (out.status, out.status_reason) == (status, reason)
    assert len(client.requests) == attempts


class _BrokenBody:
    def read(self, size: int = -1) -> bytes:
        raise ConnectionError("stream reset by peer")


class _BrokenReplyClient(_RuntimeClient):
    def invoke_agent_runtime(self, **request: Any) -> dict[str, Any]:
        self.requests.append(request)
        return {"contentType": "application/json", "response": _BrokenBody()}


def test_a_failed_read_after_the_agent_ran_is_an_invalid_response_not_a_retry() -> None:
    client = _BrokenReplyClient([])
    out = _invoker(client).invoke("hi", "s" * 40, "a" * 32)
    # The agent ran, so the turn keeps its trace (not TARGET_INVOKE_ERROR) and is not re-sent.
    assert (out.status, out.status_reason) == (TARGET_ERROR, "TARGET_RESPONSE_INVALID")
    assert out.error is not None
    assert "stream reset" in out.error
    assert len(client.requests) == 1


@pytest.mark.parametrize("stream", [b"", b"event: ping\n\n", b'data: {"unexpected": 1}\n\n'])
def test_an_event_stream_without_text_is_an_invalid_response(stream: bytes) -> None:
    client = _RuntimeClient([("text/event-stream", stream)])
    out = _invoker(client).invoke("hi", "s" * 40, "a" * 32)
    assert (out.status, out.status_reason) == (TARGET_ERROR, "TARGET_RESPONSE_INVALID")


def test_a_scenario_without_turns_is_refused() -> None:
    dataset = SimpleNamespace(scenarios=[SimpleNamespace(scenario_id="empty-1", turns=[])])
    provider = SimpleNamespace(get_dataset=lambda: dataset)
    with pytest.raises(UsageError, match="no turns"):
        AgentCoreDatasetSource("ds", provider=provider).load()


def test_a_reply_without_an_answer_is_an_invalid_response() -> None:
    client = _RuntimeClient([("application/json", b'{"unexpected": 1}')])
    out = _invoker(client).invoke("hi", "s" * 40, "a" * 32)
    assert (out.status, out.status_reason) == (TARGET_ERROR, "TARGET_RESPONSE_INVALID")


def test_a_runtime_arn_names_its_event_log_group() -> None:
    assert runtime_event_log_group(RUNTIME_ARN) == (
        "/aws/bedrock-agentcore/runtimes/support-agent-AbC123-DEFAULT"
    )
    assert runtime_event_log_group(RUNTIME_ARN, "prod").endswith("-prod")
    # An endpoint ARN names its endpoint.
    assert runtime_event_log_group(RUNTIME_ARN + "/runtime-endpoint/live") == (
        "/aws/bedrock-agentcore/runtimes/support-agent-AbC123-live"
    )


def test_an_agentcore_dataset_is_loaded_in_the_agent_arns_region(
    api: FakeExperimentsApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str | None] = []

    def from_reference(_reference: str, region: str | None = None) -> AgentCoreDatasetSource:
        seen.append(region)
        raise UsageError("stop here")

    monkeypatch.setattr(AgentCoreDatasetSource, "from_reference", staticmethod(from_reference))
    with pytest.raises(UsageError, match="stop here"):
        _run(
            api,
            "agentcore:ds-1@1",
            _TracingInvoker(),
            _engine(_TracingInvoker(), lambda _e, _r: []),
        )
    assert seen == ["us-east-1"]
    assert api.calls == []


def test_an_agentcore_dataset_is_loaded_in_the_engines_region(
    api: FakeExperimentsApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The engine's region (where it scores) wins over the Runtime ARN's, so all AgentCore calls agree.
    seen: list[str | None] = []

    def from_reference(_reference: str, region: str | None = None) -> AgentCoreDatasetSource:
        seen.append(region)
        raise UsageError("stop here")

    monkeypatch.setattr(AgentCoreDatasetSource, "from_reference", staticmethod(from_reference))
    engine = AgentCoreEngine(region="eu-west-1", runner=object(), span_collector=object())
    http_agent = "https://agent.example.com/invoke"
    with pytest.raises(UsageError, match="stop here"):
        _run(api, "agentcore:ds-1@1", _TracingInvoker(), engine, agent_endpoint=http_agent)
    assert seen == ["eu-west-1"]


def test_an_engine_region_other_than_the_runtime_arns_is_refused(api: FakeExperimentsApi) -> None:
    # RUNTIME_ARN is in us-east-1: invoking there and scoring in eu-west-1 would find no spans.
    engine = AgentCoreEngine(region="eu-west-1", runner=object(), span_collector=object())
    with pytest.raises(UsageError, match="differs from the agent's"):
        _run(api, "agentcore:ds-1@1", _TracingInvoker(), engine)
    assert api.calls == []


class _ShortReadBody:
    """Returns at most 3 bytes per read, as a stream may."""

    def __init__(self, data: bytes) -> None:
        self._data = io.BytesIO(data)

    def read(self, size: int = -1) -> bytes:
        return self._data.read(min(3, size) if size > 0 else 3)


class _ShortReadClient(_RuntimeClient):
    def invoke_agent_runtime(self, **request: Any) -> dict[str, Any]:
        self.requests.append(request)
        return {
            "contentType": "application/json",
            "response": _ShortReadBody(b'{"result": "refunded"}'),
        }


def test_a_reply_is_read_to_the_end_across_short_reads() -> None:
    out = _invoker(_ShortReadClient([])).invoke("hi", "s" * 40, "a" * 32)
    assert (out.status, out.output_text) == (COMPLETED, "refunded")


def test_the_invoker_refuses_a_non_agentcore_arn() -> None:
    with pytest.raises(UsageError):
        AgentCoreRuntimeInvoker("arn:aws:lambda:us-east-1:1:function:f", client=object())


# ------------------------------------------------------------------------------ dataset


class _Provider:
    def __init__(self, scenarios: list[Any]) -> None:
        self._dataset = Dataset(scenarios=scenarios)

    def get_dataset(self) -> Any:
        return self._dataset


def test_an_agentcore_dataset_becomes_cases() -> None:
    provider = _Provider(
        [
            PredefinedScenario(
                scenario_id="refund-01",
                turns=[
                    Turn(input="charged twice", expected_response="refund"),
                    Turn(input={"q": 1}),
                ],
                assertions=["offers a refund"],
                expected_trajectory=["lookup_order"],
            )
        ]
    )
    source = AgentCoreDatasetSource("ds-123", "3", provider=provider)
    [case] = source.load()
    assert case.case_id == "refund-01"
    assert [(t.index, t.input, t.expected_response) for t in case.turns] == [
        (0, "charged twice", "refund"),
        (1, '{"q": 1}', None),
    ]
    assert case.assertions == ("offers a refund",)
    assert case.expected_trajectory == ("lookup_order",)
    info = source.describe(1)
    assert (info.source, info.id, info.version, info.case_count) == ("AGENTCORE", "ds-123", "3", 1)


def test_simulated_scenarios_are_refused_for_now() -> None:
    scenario = SimulatedScenario(
        scenario_id="sim-1",
        actor_profile={"context": "a customer", "goal": "get a refund"},
        input="hello",
    )
    with pytest.raises(UsageError, match="predefined"):
        AgentCoreDatasetSource("ds", provider=_Provider([scenario])).load()


# A dataset AgentCore's loader cannot fetch or read is a setup problem (exit 3), not a crash.

# Flat records as a dataset can hold them: no `turns`, so the loader takes them for simulated
# scenarios and asks for an `actor_profile`.
# Neither `turns` nor `input`: every bedrock-agentcore version refuses it. (Newer versions read a
# record with `input` alone as a one-turn scenario.)
_FLAT_RECORD = {
    "exampleId": "ex-1",
    "scenario_id": "refund-1",
    "scenario_description": "A question about returns",
    "expected_output": "Yes, within 30 days",
}
_PRESIGNED = (
    "https://bucket.s3.us-east-1.amazonaws.com/ds/v1.jsonl?X-Amz-Algorithm=AWS4-HMAC-SHA256"
    "&X-Amz-Credential=AKIAEXAMPLE%2F20261111%2Fus-east-1%2Fs3%2Faws4_request"
    "&X-Amz-Security-Token=SECRETTOKEN123&X-Amz-Signature=SECRETSIG456"
)


def _flat_dataset_provider(tmp_path: Path) -> Any:
    path = tmp_path / "flat.jsonl"
    path.write_text(json.dumps(_FLAT_RECORD) + "\n")
    return _evaluation.FileDatasetProvider(str(path))


def _raising(exc: BaseException) -> Any:
    def get_dataset() -> Any:
        raise exc

    return SimpleNamespace(get_dataset=get_dataset)


def test_a_dataset_the_library_cannot_parse_is_a_usage_error(tmp_path: Path) -> None:
    # AgentCore's own parser, on a record without `turns` or `input`: its ValueError used to
    # escape as a traceback with exit 1.
    source = AgentCoreDatasetSource("ds-1", "1", provider=_flat_dataset_provider(tmp_path))
    with pytest.raises(UsageError) as caught:
        source.load()
    message = str(caught.value)
    assert message.startswith("AgentCore dataset 'ds-1@1' couldn't be loaded: ValueError: ")
    assert "refund-1" in message
    assert message.endswith("A client-side run reads only predefined scenarios (each with turns).")
    assert isinstance(caught.value.__cause__, ValueError)
    assert caught.value.exit_code == 3


def test_a_draft_dataset_is_named_without_a_version() -> None:
    source = AgentCoreDatasetSource("ds-9", provider=_raising(ValueError("bad")))
    with pytest.raises(UsageError, match=r"^AgentCore dataset 'ds-9' couldn't be loaded: "):
        source.load()


@pytest.mark.parametrize(
    ("exc", "named", "predefined_note"),
    [
        # A record the loader cannot read.
        (ValueError("Dataset ds has no downloadUrl. Status: CREATING"), "ValueError", True),
        (KeyError("scenario_id"), "KeyError", True),
        (TypeError("'NoneType' object is not iterable"), "TypeError", True),
        (AttributeError("'list' object has no attribute 'get'"), "AttributeError", True),
        # A dataset it cannot reach: the service, the network or the caller's setup.
        (_ClientError("ResourceNotFoundException"), "_ClientError", False),
        (RuntimeError("Couldn't download dataset from S3 bucket"), "RuntimeError", False),
        (ConnectionResetError("connection reset"), "ConnectionResetError", False),
    ],
)
def test_every_way_the_library_fails_to_load_a_dataset_is_a_usage_error(
    exc: Exception, named: str, predefined_note: bool
) -> None:
    with pytest.raises(UsageError) as caught:
        AgentCoreDatasetSource("ds", "2", provider=_raising(exc)).load()
    message = str(caught.value)
    assert f"couldn't be loaded: {named}: " in message
    assert ("only predefined scenarios" in message) is predefined_note
    assert caught.value.__cause__ is exc
    assert caught.value.exit_code == 3


def test_an_error_the_sdk_raised_itself_passes_through_unchanged() -> None:
    own = UsageError("a provider that refuses on purpose")
    with pytest.raises(UsageError) as caught:
        AgentCoreDatasetSource("ds", provider=_raising(own)).load()
    assert caught.value is own


def test_a_missing_agentcore_extra_still_says_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing() -> Any:
        raise UsageError("AgentCore support needs the agentcore extra")

    monkeypatch.setattr(agentcore_module, "_evaluation", missing)
    with pytest.raises(UsageError) as caught:
        AgentCoreDatasetSource("ds").load()
    assert str(caught.value) == "AgentCore support needs the agentcore extra"


def test_a_failure_creating_the_dataset_client_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # E.g. a profile that does not exist: the client is built before any call is made.
    class ProfileNotFound(Exception):  # noqa: N818 - named like botocore's
        pass

    def no_client(**_kwargs: Any) -> Any:
        raise ProfileNotFound("The config profile (nope) could not be found")

    stub = SimpleNamespace(DatasetClient=no_client, DatasetManagementServiceProvider=object)
    monkeypatch.setattr(agentcore_module, "_evaluation", lambda: stub)
    with pytest.raises(UsageError, match=r"'ds@3' couldn't be loaded: ProfileNotFound: The config"):
        AgentCoreDatasetSource("ds", "3", region="us-east-1").load()


def test_a_presigned_download_url_never_reaches_the_message() -> None:
    # The library's download failure quotes the whole URL, signature and session token included.
    exc = RuntimeError(
        f"Couldn't download dataset from S3 bucket: 403 Forbidden for url: {_PRESIGNED}"
    )
    with pytest.raises(UsageError) as caught:
        AgentCoreDatasetSource("ds", "1", provider=_raising(exc)).load()
    message = str(caught.value)
    for secret in ("SECRETTOKEN123", "SECRETSIG456", "AKIAEXAMPLE", "X-Amz-"):
        assert secret not in message
    # Where it went wrong is still there.
    assert "https://bucket.s3.us-east-1.amazonaws.com/ds/v1.jsonl?<query removed>" in message


def test_a_real_download_failure_never_shows_the_presigned_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The library's own provider and its own requests error, with only the network stood in for.
    requests: Any = importlib.import_module("requests")
    response = requests.Response()
    response.status_code = 403
    response.reason = "Forbidden"
    response.url = _PRESIGNED

    def get(*_args: Any, **_kwargs: Any) -> Any:
        return response

    def get_dataset(**_kwargs: Any) -> dict[str, str]:
        return {"downloadUrl": _PRESIGNED}

    monkeypatch.setattr(requests, "get", get)
    client = SimpleNamespace(get_dataset=get_dataset)
    provider = _evaluation.DatasetManagementServiceProvider("ds", "1", client=client)
    with pytest.raises(UsageError) as caught:
        AgentCoreDatasetSource("ds", "1", provider=provider).load()
    message = str(caught.value)
    assert "403 Client Error" in message
    assert "SECRETTOKEN123" not in message
    assert "SECRETSIG456" not in message
    assert "<query removed>" in message


def test_only_the_query_of_a_url_is_removed() -> None:
    exc = ValueError("see https://example.com/a/b and http://h.example/x?token=1&y=2 now")
    with pytest.raises(UsageError) as caught:
        AgentCoreDatasetSource("ds", provider=_raising(exc)).load()
    message = str(caught.value)
    assert "https://example.com/a/b and " in message
    assert "http://h.example/x?<query removed>" in message
    assert "token=1" not in message


def test_a_long_library_message_is_cut() -> None:
    exc = ValueError("x" * 5000)
    with pytest.raises(UsageError) as caught:
        AgentCoreDatasetSource("ds", provider=_raising(exc)).load()
    assert len(str(caught.value)) < 1400


def test_a_dataset_reference_names_the_id_and_version() -> None:
    source = AgentCoreDatasetSource.from_reference("agentcore:ds-123@7")
    assert (source.dataset_id, source.version) == ("ds-123", "7")
    assert AgentCoreDatasetSource.from_reference("agentcore:ds-9").version is None
    with pytest.raises(UsageError):
        AgentCoreDatasetSource.from_reference("agentcore:")


# ------------------------------------------------------------------------------- engine


class _Collector:
    """Returns one span per recorded turn, carrying the turn's trace id."""

    def __init__(self, traces: Callable[[str], list[str]]) -> None:
        self._traces = traces
        self.sessions: list[str] = []

    def collect(self, session_id: str, start_time: Any, end_time: Any) -> list[dict[str, Any]]:
        self.sessions.append(session_id)
        return [
            {"traceId": t, "spanId": "0" * 16, "attributes": {}} for t in self._traces(session_id)
        ]


class _TracingInvoker(ScriptedInvoker):
    def traces(self, session_id: str) -> list[str]:
        return [trace for _text, session, trace in self.calls if session == session_id]


def _runner(
    evaluate: Callable[[str, dict[str, Any]], list[dict[str, Any]]],
    levels: dict[str, str] | None = None,
) -> Any:
    runner = OnDemandEvaluationDatasetRunner(region="us-east-1")
    # Stand in for the runner's two service calls only: Evaluate and the evaluator-level lookup.
    runner._call_evaluator = evaluate
    runner._get_evaluator_level = lambda e: (levels or {}).get(e, "SESSION")
    # And for the engine's permission probe, which asks the runner's data-plane client directly.
    runner._client = _AllowedEvaluate()
    return runner


class _AllowedEvaluate:
    """A data-plane client whose Evaluate refuses the probe's empty span: the caller may score."""

    def __init__(self, code: str = "ValidationException") -> None:
        self.code = code
        self.calls: list[dict[str, Any]] = []

    def evaluate(self, **params: Any) -> dict[str, Any]:
        self.calls.append(params)
        botocore_exceptions = pytest.importorskip("botocore.exceptions")
        raise botocore_exceptions.ClientError(
            {"Error": {"Code": self.code, "Message": "probe"}}, "Evaluate"
        )


def _engine(
    invoker: _TracingInvoker,
    evaluate: Callable[[str, dict[str, Any]], list[dict[str, Any]]],
    **kwargs: Any,
) -> AgentCoreEngine:
    levels = kwargs.pop("levels", None)
    return AgentCoreEngine(
        runner=_runner(evaluate, levels),
        span_collector=_Collector(invoker.traces),
        evaluation_delay_seconds=0,
        **kwargs,
    )


def _run(
    api: FakeExperimentsApi, dataset: Path | str, invoker: Any, engine: AgentCoreEngine, **kw: Any
) -> Any:
    kwargs: dict[str, Any] = {
        "dataset": str(dataset),
        "agent_endpoint": RUNTIME_ARN,
        "service_name": "support-agent",
        "environment": "beta",
        "api": api,
        "engine": engine,
        "agent_invoker": invoker,
        "rule": RULE,
        "experiment": "pr-gate",
        "results_log_group": "/aws/cloudwatch/experiments/results",
        "execution_role_arn": ROLE,
        "run_id": "ci-42",
        "sleep": lambda _s: None,
        "env": {},
    }
    kwargs.update(kw)
    return run_experiment(**kwargs)


def _put_results(api: FakeExperimentsApi) -> list[dict[str, Any]]:
    return [
        item for op, req in api.calls if op == "PutExperimentRunResults" for item in req["results"]
    ]


def test_cases_are_run_scored_by_agentcore_and_reported(
    api: FakeExperimentsApi, dataset_file: Path
) -> None:
    invoker = _TracingInvoker()
    requests: list[dict[str, Any]] = []

    def evaluate(evaluator_id: str, request: dict[str, Any]) -> list[dict[str, Any]]:
        requests.append(request)
        return [{"evaluatorId": evaluator_id, "value": 0.9, "label": "Very Helpful"}]

    result = _run(api, dataset_file, invoker, _engine(invoker, evaluate))

    assert result.status == "COMPLETED"
    assert result.verdict == "PASSED"
    items = _put_results(api)
    assert sorted(i["caseId"] for i in items) == ["refund-01", "refund-02", "refund-03"]
    for item in items:
        assert item["executionStatus"] == COMPLETED
        assert item["evaluators"] == [
            {
                "evaluatorId": "Builtin.Helpfulness",
                "score": 0.9,
                "label": "Very Helpful",
            }
        ]
        [turn] = item["turns"]
        # The trace id the invoker was given is the one reported, and the one the spans carry.
        assert turn["traceId"] in invoker.traces(item["sessionId"])
        assert turn["output"].startswith("answer: ")
        assert item["sessionId"].startswith(item["caseId"] + "-")
    # The runner sent the expected response as a reference input on the turn's trace.
    assert all("evaluationReferenceInputs" in r for r in requests)
    experiment = next(req for op, req in api.calls if op == "CreateExperiment")
    assert experiment["target"]["definition"] == {"agentCoreRuntime": {"runtimeArn": RUNTIME_ARN}}
    (put, *_rest) = (req for op, req in api.calls if op == "PutExperimentRunResults")
    # The runtime ARN alone calls its DEFAULT endpoint, so that is the run's target.
    assert put["run"]["target"] == {
        "agentCoreRuntime": {"endpointArn": RUNTIME_ARN + "/runtime-endpoint/DEFAULT"}
    }


def test_a_failed_turn_ends_the_case_and_skips_scoring(
    api: FakeExperimentsApi, tmp_path: Path
) -> None:
    dataset = tmp_path / "two-turns.jsonl"
    dataset.write_text(
        json.dumps({"case_id": "c1", "turns": [{"input": "first"}, {"input": "second"}]}) + "\n",
        encoding="utf-8",
    )

    class Failing(_TracingInvoker):
        def invoke(self, turn_input: str, session_id: str, trace_id: str) -> AgentOutput:
            self.calls.append((turn_input, session_id, trace_id))
            return AgentOutput(
                "",
                trace_id,
                TARGET_ERROR,
                error="HTTP 500",
                status_reason="TARGET_RESPONSE_INVALID",
            )

    invoker = Failing()
    evaluated: list[str] = []
    result = _run(api, dataset, invoker, _engine(invoker, lambda e, _r: evaluated.append(e) or []))

    [item] = _put_results(api)
    assert item["executionStatus"] == TARGET_ERROR
    assert item["statusReason"] == "TARGET_RESPONSE_INVALID"
    assert [t["input"] for t in item["turns"]] == ["first"]
    assert "evaluators" not in item
    assert evaluated == []
    assert len(invoker.calls) == 1
    assert result.status == "COMPLETED"


def test_an_evaluator_that_does_not_exist_stops_the_run_before_the_agent_is_asked(
    api: FakeExperimentsApi, dataset_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The bug: a typo in an evaluator id cost a full run (turns, the span wait, scoring) and
    then reported every case NOT_SCORED with exit 1. It is a setup error: exit 3, nothing run.
    """
    invoker = _TracingInvoker()
    runner = TestEvaluatorLookup._library_runner({"Builtin.Helpfulness"})
    collector = _Collector(invoker.traces)
    engine = AgentCoreEngine(runner=runner, span_collector=collector, evaluation_delay_seconds=0)
    rule = {**RULE, "evaluators": [{"evaluatorId": "Builtin.DoesNotExistXyz", "minScore": 0.5}]}
    with pytest.raises(UsageError, match=r"evaluator 'Builtin\.DoesNotExistXyz' was not found"):
        _run(api, dataset_file, invoker, engine, rule=rule)
    assert invoker.calls == []  # the agent was never asked
    assert collector.sessions == []  # no span was waited for
    assert not any(op == "PutExperimentRunResults" for op, _ in api.calls)  # no run was reported
    assert not any(op == "StopExperimentRun" for op, _ in api.calls)  # and none needed stopping


def test_the_cli_exits_three_with_one_error_line_for_a_missing_evaluator(
    api: FakeExperimentsApi,
    dataset_file: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from omni_experiments import cli
    from omni_experiments import runner as runner_module

    runner = TestEvaluatorLookup._library_runner(set())
    invoker = _TracingInvoker()
    engine = AgentCoreEngine(
        runner=runner, span_collector=_Collector(invoker.traces), evaluation_delay_seconds=0
    )

    def build_api(_args: Any) -> FakeExperimentsApi:
        return api

    def build_engine(_args: Any) -> AgentCoreEngine:
        return engine

    def resolve_invoker(*_args: Any, **_kwargs: Any) -> tuple[Any, str]:
        return invoker, RUNTIME_ARN

    monkeypatch.setattr(cli, "_build_api", build_api)
    monkeypatch.setattr(cli, "_agentcore_engine", build_engine)
    # Hermetic: were the check ever skipped, the agent would be this stand-in, not a real call.
    monkeypatch.setattr(runner_module, "_resolve_invoker", resolve_invoker)
    args = [
        "run", "--dataset", str(dataset_file), "--agent-endpoint", RUNTIME_ARN,
        "--service-name", "svc", "--environment", "beta", "--experiment", "gate",
        "--execution-role-arn", ROLE, "--rule", json.dumps(RULE),
    ]  # fmt: skip
    assert cli.main(args) == 3
    errors = [ln for ln in capsys.readouterr().err.splitlines() if ln.startswith("error:")]
    assert len(errors) == 1
    assert "evaluator 'Builtin.Helpfulness' was not found" in errors[0]
    assert invoker.calls == []


def test_a_trace_level_evaluator_without_traces_reports_spans_missing(
    api: FakeExperimentsApi, dataset_file: Path
) -> None:
    invoker = _TracingInvoker()
    engine = AgentCoreEngine(
        runner=_runner(lambda _e, _r: [{"value": 1.0}], {"Builtin.Helpfulness": "TRACE"}),
        span_collector=_Collector(lambda _s: []),  # the agent emitted no spans
        evaluation_delay_seconds=0,
    )
    _run(api, dataset_file, invoker, engine)
    codes = {i["evaluators"][0]["error"]["code"] for i in _put_results(api)}
    assert codes == {"SPANS_MISSING"}


def test_an_evaluate_failure_is_a_scoring_error(
    api: FakeExperimentsApi, dataset_file: Path
) -> None:
    invoker = _TracingInvoker()

    def evaluate(_evaluator_id: str, _request: dict[str, Any]) -> list[dict[str, Any]]:
        raise RuntimeError("AccessDeniedException: not allowed")

    _run(api, dataset_file, invoker, _engine(invoker, evaluate))
    errors = [i["evaluators"][0]["error"] for i in _put_results(api)]
    assert errors
    assert errors == [{"code": "SCORING_ERROR"}] * len(errors)


def test_a_throttled_evaluate_is_scoring_throttled(
    api: FakeExperimentsApi, dataset_file: Path
) -> None:
    invoker = _TracingInvoker()

    def evaluate(_evaluator_id: str, _request: dict[str, Any]) -> list[dict[str, Any]]:
        raise RuntimeError("ThrottlingException: Request rate exceeded")

    _run(api, dataset_file, invoker, _engine(invoker, evaluate))
    assert {i["evaluators"][0]["error"]["code"] for i in _put_results(api)} == {"SCORING_THROTTLED"}


def test_a_local_evaluator_scores_the_evaluators_agentcore_does_not(
    api: FakeExperimentsApi, dataset_file: Path
) -> None:
    invoker = _TracingInvoker()
    remote: list[str] = []

    class Exact:
        def score(self, case: Case, outputs: list[AgentOutput]) -> list[EvaluatorResult]:
            return [EvaluatorResult("Local.Exact", score=1.0 if outputs[0].output_text else 0.0)]

    def evaluate(evaluator_id: str, _request: dict[str, Any]) -> list[dict[str, Any]]:
        remote.append(evaluator_id)
        return [{"value": 0.9}]

    engine = _engine(
        invoker, evaluate, local_evaluator=Exact(), local_evaluator_ids=["Local.Exact"]
    )
    _run(api, dataset_file, invoker, engine, evaluators=["Local.Exact"])

    assert set(remote) == {"Builtin.Helpfulness"}
    for item in _put_results(api):
        by_id = {e["evaluatorId"]: e for e in item["evaluators"]}
        assert by_id["Builtin.Helpfulness"]["score"] == 0.9
        assert by_id["Local.Exact"]["score"] == 1.0


def test_a_stop_before_any_turn_creates_no_run(api: FakeExperimentsApi, dataset_file: Path) -> None:
    invoker = _TracingInvoker()
    stop = threading.Event()
    stop.set()
    with pytest.raises(UsageError, match="no run was created"):
        _run(api, dataset_file, invoker, _engine(invoker, lambda _e, _r: []), stop_event=stop)
    assert invoker.calls == []
    assert not any(op == "PutExperimentRunResults" for op, _ in api.calls)


def test_local_evaluator_ids_must_be_declared(api: FakeExperimentsApi, dataset_file: Path) -> None:
    invoker = _TracingInvoker()

    class Nothing:
        def score(self, case: Case, outputs: list[AgentOutput]) -> list[EvaluatorResult]:
            return []

    engine = _engine(
        invoker, lambda _e, _r: [], local_evaluator=Nothing(), local_evaluator_ids=["X"]
    )
    with pytest.raises(UsageError, match="not declared"):
        _run(api, dataset_file, invoker, engine)


def test_exactly_one_of_engine_or_evaluator(api: FakeExperimentsApi, dataset_file: Path) -> None:
    with pytest.raises(UsageError, match="exactly one"):
        _run(api, dataset_file, _TracingInvoker(), None)  # type: ignore[arg-type]


# ----------------------------------------------------------- a stop while the runner is waiting


class _BlockingRunner:
    """Stands in for AgentCore's runner: ``run`` blocks, as it does while waiting for spans.

    ``ask`` is called first with the recording invoker, to put a turn in flight the way the
    runner's invocation phase does.
    """

    region = "us-east-1"

    def __init__(self, ask: Callable[[Any], None] | None = None, fail: Exception | None = None):
        self.entered = threading.Event()
        self.release = threading.Event()
        self._ask = ask
        self._fail = fail

    def run(self, _config: Any, _dataset: Any, recorder: Any, _collector: Any) -> Any:
        self.entered.set()
        if self._ask is not None:
            self._ask(recorder)
        if self._fail is not None:
            raise self._fail
        self.release.wait(30)
        return SimpleNamespace(scenario_results=[])


class _HeldInvoker:
    """An agent that answers a turn only when told to."""

    def __init__(self) -> None:
        self.asked = threading.Event()
        self.answer = threading.Event()

    def invoke(self, turn_input: str, session_id: str, trace_id: str) -> AgentOutput:
        self.asked.set()
        self.answer.wait(30)
        return AgentOutput("ok", trace_id)


CASE = Case("c1", (TurnInput(0, "hi"),))


def _ask_one_turn(recorder: Any) -> None:
    recorder(SimpleNamespace(session_id="s1", payload="hi"))


def _blocking_engine(runner: _BlockingRunner, **kwargs: Any) -> AgentCoreEngine:
    return AgentCoreEngine(
        runner=runner, span_collector=object(), evaluation_delay_seconds=0, **kwargs
    )


@pytest.fixture
def fast_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agentcore_module, "_STOP_POLL_SECONDS", 0.01)


def test_a_stop_while_the_runner_waits_ends_the_run_at_once(
    api: FakeExperimentsApi, dataset_file: Path, fast_polling: None
) -> None:
    runner = _BlockingRunner()
    stop = threading.Event()
    threading.Timer(0.1, stop.set).start()
    started = time.monotonic()
    try:
        with pytest.raises(UsageError, match="no run was created"):
            _run(
                api,
                dataset_file,
                _TracingInvoker(),
                _blocking_engine(runner),
                stop_event=stop,
            )
    finally:
        runner.release.set()
    assert runner.entered.is_set()  # it really was stuck in the runner
    assert time.monotonic() - started < 5
    assert not any(op == "PutExperimentRunResults" for op, _ in api.calls)


def test_a_stop_gives_a_turn_in_flight_time_to_answer(fast_polling: None) -> None:
    held = _HeldInvoker()
    runner = _BlockingRunner(_ask_one_turn)
    engine = _blocking_engine(runner, stop_grace_seconds=10)
    stop = threading.Event()
    answered_at: list[float] = []

    def stop_then_answer() -> None:
        held.asked.wait(5)
        stop.set()
        time.sleep(0.3)
        answered_at.append(time.monotonic())
        held.answer.set()

    threading.Thread(target=stop_then_answer, daemon=True).start()
    try:
        unreported = engine.execute(
            [CASE], run_id="r", invoker=held, evaluator_ids=["E"], report=lambda _r: None, stop=stop
        )
    finally:
        held.answer.set()
        runner.release.set()
    returned_at = time.monotonic()
    assert unreported == [CASE]
    assert answered_at and returned_at >= answered_at[0]  # it waited for the answer
    assert returned_at - answered_at[0] < 3  # and not for the rest of the grace


def test_a_turn_that_never_answers_is_given_up_on_after_the_grace(fast_polling: None) -> None:
    held = _HeldInvoker()
    runner = _BlockingRunner(_ask_one_turn)
    engine = _blocking_engine(runner, stop_grace_seconds=0.2)
    stop = threading.Event()
    threading.Thread(target=lambda: (held.asked.wait(5), stop.set()), daemon=True).start()
    started = time.monotonic()
    try:
        unreported = engine.execute(
            [CASE], run_id="r", invoker=held, evaluator_ids=["E"], report=lambda _r: None, stop=stop
        )
        elapsed = time.monotonic() - started
    finally:
        held.answer.set()
        runner.release.set()
    assert unreported == [CASE]
    assert 0.15 <= elapsed < 5  # it did wait out the grace, and no longer


def test_an_error_from_the_runner_still_reaches_the_caller(fast_polling: None) -> None:
    runner = _BlockingRunner(fail=RuntimeError("boom"))
    engine = _blocking_engine(runner)
    with pytest.raises(RuntimeError, match="boom"):
        engine.execute(
            [CASE],
            run_id="r",
            invoker=_HeldInvoker(),
            evaluator_ids=["E"],
            report=lambda _r: None,
            stop=threading.Event(),
        )


@pytest.mark.parametrize("grace", [-1, float("nan")])
def test_a_bad_stop_grace_is_a_usage_error(grace: float) -> None:
    with pytest.raises(UsageError, match="stop_grace_seconds"):
        AgentCoreEngine(stop_grace_seconds=grace)


class TestTurnTimeoutOnTheRuntimeClient:
    ARN = "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/agent-AbC123"

    def test_the_default_is_300_seconds(self) -> None:
        assert AgentCoreRuntimeInvoker(self.ARN)._client.meta.config.read_timeout == 300

    def test_it_is_the_clients_read_timeout(self) -> None:
        invoker = AgentCoreRuntimeInvoker(self.ARN, turn_timeout_seconds=12.5)
        assert invoker._client.meta.config.read_timeout == 12.5

    def test_the_connect_timeout_and_retries_are_not_touched_by_it(self) -> None:
        with_limit = AgentCoreRuntimeInvoker(self.ARN, turn_timeout_seconds=9)._client.meta.config
        without = AgentCoreRuntimeInvoker(self.ARN)._client.meta.config
        assert with_limit.connect_timeout == without.connect_timeout == 5
        assert with_limit.retries == without.retries  # the SDK retries turns itself

    @pytest.mark.parametrize("bad", [0, -3, float("nan"), float("inf"), True, "9"])
    def test_a_bad_value_is_refused_not_turned_into_the_default(self, bad: Any) -> None:
        with pytest.raises(UsageError, match="turn timeout"):
            AgentCoreRuntimeInvoker(self.ARN, turn_timeout_seconds=bad)

    def test_a_timeout_and_a_client_together_are_refused(self) -> None:
        with pytest.raises(UsageError, match="not both"):
            AgentCoreRuntimeInvoker(self.ARN, client=object(), turn_timeout_seconds=9)

    def test_a_read_timeout_from_the_client_is_a_timed_out_turn_with_the_limit_reason(self) -> None:
        class ReadTimeoutError(Exception):
            pass

        class Client:
            def invoke_agent_runtime(self, **_kw: Any) -> Any:
                raise ReadTimeoutError("timed out")

        out = AgentCoreRuntimeInvoker(self.ARN, client=Client(), sleep=lambda _s: None).invoke(
            "q", "s" * 33, "a" * 32
        )
        assert (out.status, out.status_reason) == ("TIMED_OUT", "TURN_TIME_LIMIT")


class TestProgress:
    """While AgentCore's runner blocks, the engine says what it is waiting for."""

    def _recorder(self, done: int, inflight: int, last: float | None) -> Any:
        from omni_experiments.agentcore import _RecordingInvoker

        recorder = _RecordingInvoker(ScriptedInvoker(), threading.Event())
        recorder.turns_done, recorder.inflight, recorder.last_activity = done, inflight, last
        return recorder

    def test_it_goes_from_calling_to_waiting_to_scoring(self) -> None:
        from omni_experiments.agentcore import _Progress

        lines: list[str] = []
        progress = _Progress(lines.append, total_turns=4, delay=180)
        progress.poll(self._recorder(1, 1, 10.0), now=10.5)
        progress.poll(self._recorder(4, 0, 20.0), now=21.0)  # not idle long enough yet
        progress.poll(self._recorder(4, 0, 20.0), now=23.0)  # idle: waiting for spans
        progress.poll(self._recorder(4, 0, 20.0), now=30.0)  # too soon to repeat the wait line
        progress.poll(self._recorder(4, 0, 20.0), now=60.0)  # 30 s later: the time left again
        progress.poll(self._recorder(4, 0, 20.0), now=201.0)  # the wait is over
        progress.poll(self._recorder(4, 0, 20.0), now=230.0)  # scoring is said once
        assert lines == [
            "calling the agent: 1/4 turns answered",
            "calling the agent: 4/4 turns answered",
            "4/4 turns answered; waiting for the agent's spans to reach CloudWatch (2:57 left)",
            "4/4 turns answered; waiting for the agent's spans to reach CloudWatch (2:20 left)",
            "collecting the spans and scoring them with AgentCore Evaluate",
        ]

    def test_it_starts_by_saying_the_agent_is_being_called(self) -> None:
        from omni_experiments.agentcore import _Progress

        lines: list[str] = []
        _Progress(lines.append, total_turns=2, delay=180).poll(self._recorder(0, 1, None), now=5.0)
        assert lines == ["calling the agent: 0/2 turns answered"]


def _no_wait(_seconds: float) -> None:
    return None


class TestEvaluatorLookup:
    """Each evaluator is looked up once, before the cases run, so they don't throttle each other."""

    def test_each_evaluator_is_looked_up_once_in_order(self) -> None:
        from omni_experiments.agentcore import _look_up_evaluators

        asked: list[str] = []

        class Runner:
            def _get_evaluator_level(self, evaluator_id: str) -> str:
                asked.append(evaluator_id)
                return "TRACE"

        _look_up_evaluators(Runner(), ["Builtin.Helpfulness", "Builtin.Correctness"])
        assert asked == ["Builtin.Helpfulness", "Builtin.Correctness"]

    def test_a_throttled_lookup_is_tried_again_and_any_other_failure_is_left_to_the_runner(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from omni_experiments import agentcore

        def no_wait(_seconds: float) -> None:
            return None

        monkeypatch.setattr(agentcore.time, "sleep", no_wait)
        asked: list[str] = []

        class Runner:
            def _get_evaluator_level(self, evaluator_id: str) -> str:
                asked.append(evaluator_id)
                if evaluator_id == "throttled" and asked.count("throttled") < 3:
                    raise RuntimeError("ThrottlingException: Request rate exceeded")
                if evaluator_id == "broken":
                    raise RuntimeError("AccessDeniedException")
                return "SESSION"

        agentcore._look_up_evaluators(Runner(), ["throttled", "broken", "fine"])
        assert asked == ["throttled", "throttled", "throttled", "broken", "fine"]

    def test_a_runner_without_the_cache_is_left_alone(self) -> None:
        from omni_experiments.agentcore import _look_up_evaluators

        _look_up_evaluators(object(), ["Builtin.Helpfulness"])  # nothing to call, no error

    # ---------------------------------------------- an evaluator that does not exist is an answer

    @staticmethod
    def _real_client_error(code: str, message: str) -> Exception:
        botocore_exceptions = pytest.importorskip("botocore.exceptions")
        error: Exception = botocore_exceptions.ClientError(
            {"Error": {"Code": code, "Message": message}}, "GetEvaluator"
        )
        return error

    @staticmethod
    def _library_runner(known: set[str], errors: dict[str, Exception] | None = None) -> Any:
        """The library's real runner, with only the control client's ``get_evaluator`` stood in.

        ``_get_evaluator_level`` is the library's own, so what it raises for an unknown id is what
        it raises in a real run.
        """
        calls: list[str] = []

        class Control:
            def get_evaluator(self, evaluatorId: str) -> dict[str, str]:  # noqa: N803
                calls.append(evaluatorId)
                if errors and evaluatorId in errors:
                    raise errors[evaluatorId]
                if evaluatorId not in known:
                    raise TestEvaluatorLookup._real_client_error(
                        "ResourceNotFoundException", "Evaluator does not exist"
                    )
                return {"level": "SESSION"}

        runner = OnDemandEvaluationDatasetRunner(region="us-east-1")
        runner._control_client = Control()
        runner.asked = calls  # type: ignore[attr-defined]
        return runner

    def test_an_evaluator_that_does_not_exist_is_a_usage_error_naming_it(self) -> None:
        runner = self._library_runner({"Builtin.Helpfulness"})
        with pytest.raises(UsageError) as caught:
            agentcore_module._look_up_evaluators(
                runner, ["Builtin.Helpfulness", "Builtin.DoesNotExistXyz"]
            )
        message = str(caught.value)
        assert message.startswith(
            "evaluator 'Builtin.DoesNotExistXyz' was not found in the AgentCore region us-east-1"
        )
        assert "no case could be scored" in message
        assert "Builtin.Helpfulness" not in message  # the one that exists is not blamed
        assert caught.value.exit_code == 3

    def test_every_missing_evaluator_is_named_at_once_and_only_once(self) -> None:
        runner = self._library_runner({"Builtin.Helpfulness"})
        with pytest.raises(UsageError) as caught:
            agentcore_module._look_up_evaluators(
                runner, ["Typo.A", "Builtin.Helpfulness", "Typo.B", "Typo.A"]
            )
        message = str(caught.value)
        assert message.startswith("evaluators 'Typo.A', 'Typo.B' were not found")
        assert message.count("Typo.A") == 1

    def test_the_lookup_finishes_every_id_before_it_refuses(self) -> None:
        runner = self._library_runner({"Builtin.Helpfulness"})
        with pytest.raises(UsageError):
            agentcore_module._look_up_evaluators(
                runner, ["Typo.A", "Builtin.Helpfulness", "Typo.B"]
            )
        assert runner.asked == ["Typo.A", "Builtin.Helpfulness", "Typo.B"]

    def test_evaluators_that_all_exist_pass_and_fill_the_runners_cache(self) -> None:
        runner = self._library_runner({"Builtin.Helpfulness", "Builtin.Correctness"})
        agentcore_module._look_up_evaluators(runner, ["Builtin.Helpfulness", "Builtin.Correctness"])
        assert runner.asked == ["Builtin.Helpfulness", "Builtin.Correctness"]
        assert runner._get_evaluator_level("Builtin.Helpfulness") == "SESSION"
        assert runner.asked == ["Builtin.Helpfulness", "Builtin.Correctness"]  # cached: no new call

    @pytest.mark.parametrize("code", ["ThrottlingException", "InternalServerException"])
    def test_any_other_failure_is_still_left_to_the_runner(
        self, code: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A failed lookup says nothing about the evaluator or the caller's permissions, so the
        # runner asks again and reports it per case as before.
        monkeypatch.setattr(agentcore_module.time, "sleep", _no_wait)
        failure = self._real_client_error(code, "failed")
        runner = self._library_runner(set(), {"Builtin.Helpfulness": failure})
        agentcore_module._look_up_evaluators(runner, ["Builtin.Helpfulness"])  # no error

    def test_an_id_the_service_says_is_not_shaped_like_an_evaluator_is_refused_too(self) -> None:
        # The service's own answer for a plain-word typo such as "helpfulness": not "not found",
        # but a ValidationException about the id's format. GetEvaluator takes no other argument,
        # so it can only be about the id.
        service_message = (
            "1 validation error detected: Value at 'evaluatorId' failed to satisfy constraint: "
            "Member must satisfy regular expression pattern: (Builtin\\.[a-zA-Z0-9._-]+|...)"
        )
        failure = self._real_client_error("ValidationException", service_message)
        runner = self._library_runner({"Builtin.Helpfulness"}, {"helpfulness": failure})
        with pytest.raises(UsageError) as caught:
            agentcore_module._look_up_evaluators(runner, ["helpfulness", "Builtin.Helpfulness"])
        message = str(caught.value)
        assert message.startswith("evaluator 'helpfulness' was not found in the AgentCore region")
        assert "Builtin.Helpfulness" not in message
        assert runner.asked == ["helpfulness", "Builtin.Helpfulness"]

    def test_a_denied_lookup_stops_the_run_about_the_permission_never_as_a_typo(self) -> None:
        # A role without GetEvaluator is denied for an evaluator that exists, so the message must
        # not say it is missing. But the runner scores with the same credentials, so every case
        # would fail to score after the agent had been called: it stops here, about the
        # permission.
        denied = self._real_client_error("AccessDeniedException", "not authorized to perform")
        runner = self._library_runner({"Builtin.Helpfulness"}, {"Builtin.Helpfulness": denied})
        with pytest.raises(UsageError) as caught:
            agentcore_module._look_up_evaluators(runner, ["Builtin.Helpfulness"])
        message = str(caught.value)
        assert caught.value.exit_code == 3
        assert message.startswith(
            "bedrock-agentcore:GetEvaluator was denied for 'Builtin.Helpfulness'"
        )
        assert "not found" not in message
        assert "the agent was not called" in message
        assert "bedrock-agentcore:GetEvaluator and bedrock-agentcore:Evaluate" in message
        assert '"Client-side runs" in docs/permissions.md' in message
        assert "check the id" not in message  # a built-in id is not in doubt

    def test_a_denied_custom_evaluator_also_says_to_check_the_id(self) -> None:
        # The service also answers AccessDenied for a few malformed ids, so for an id that isn't
        # a built-in the message keeps that possibility open.
        denied = self._real_client_error("AccessDeniedException", "not authorized to perform")
        runner = self._library_runner(set(), {"Typo.A": denied})
        with pytest.raises(UsageError) as caught:
            agentcore_module._look_up_evaluators(runner, ["Typo.A"])
        assert "If the id is a custom evaluator's, also check the id." in str(caught.value)

    def test_a_missing_evaluator_is_reported_before_a_denied_one(self) -> None:
        denied = self._real_client_error("AccessDeniedException", "not authorized to perform")
        runner = self._library_runner(set(), {"Builtin.Helpfulness": denied})
        with pytest.raises(UsageError) as caught:
            agentcore_module._look_up_evaluators(runner, ["Builtin.Helpfulness", "Typo.B"])
        assert str(caught.value).startswith("evaluator 'Typo.B' was not found")
        assert runner.asked == ["Builtin.Helpfulness", "Typo.B"]

    def test_a_missing_evaluator_found_after_a_throttled_attempt_is_still_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(agentcore_module.time, "sleep", _no_wait)
        attempts: list[str] = []

        class Runner:
            region = "eu-west-1"

            def _get_evaluator_level(self, evaluator_id: str) -> str:
                attempts.append(evaluator_id)
                if len(attempts) < 2:
                    raise RuntimeError("ThrottlingException: Request rate exceeded")
                raise TestEvaluatorLookup._real_client_error("ResourceNotFoundException", "gone")

        with pytest.raises(UsageError, match="was not found in the AgentCore region eu-west-1"):
            agentcore_module._look_up_evaluators(Runner(), ["Typo.A"])
        assert attempts == ["Typo.A", "Typo.A"]

    def test_a_runner_with_no_region_gives_a_message_without_one(self) -> None:
        class Runner:
            def _get_evaluator_level(self, evaluator_id: str) -> str:
                raise TestEvaluatorLookup._real_client_error("ResourceNotFoundException", "gone")

        with pytest.raises(UsageError) as caught:
            agentcore_module._look_up_evaluators(Runner(), ["Typo.A"])
        assert str(caught.value).startswith("evaluator 'Typo.A' was not found, so")


class TestEvaluateProbe:
    """Before the cases run, Evaluate is asked whether the caller may score at all."""

    @staticmethod
    def _runner(client: Any) -> Any:
        runner = OnDemandEvaluationDatasetRunner(region="us-east-1")
        runner._client = client
        return runner

    def test_an_allowed_caller_passes_and_nothing_is_scored(self) -> None:
        client = _AllowedEvaluate()
        agentcore_module._probe_evaluate(
            self._runner(client),
            ["Builtin.Helpfulness", "Builtin.Correctness", "Builtin.Helpfulness"],
        )
        assert client.calls == [
            {"evaluatorId": "Builtin.Helpfulness", "evaluationInput": {"sessionSpans": [{}]}},
            {"evaluatorId": "Builtin.Correctness", "evaluationInput": {"sessionSpans": [{}]}},
        ]

    def test_a_denied_caller_is_a_usage_error_naming_evaluate(self) -> None:
        client = _AllowedEvaluate("AccessDeniedException")
        with pytest.raises(UsageError) as caught:
            agentcore_module._probe_evaluate(self._runner(client), ["Builtin.Helpfulness"])
        message = str(caught.value)
        assert caught.value.exit_code == 3
        assert message.startswith("bedrock-agentcore:Evaluate was denied for 'Builtin.Helpfulness'")
        assert "the agent was not called" in message

    @pytest.mark.parametrize("code", ["ThrottlingException", "InternalServerException"])
    def test_any_other_answer_is_left_to_the_run(self, code: str) -> None:
        agentcore_module._probe_evaluate(
            self._runner(_AllowedEvaluate(code)), ["Builtin.Helpfulness"]
        )

    def test_a_runner_without_the_data_plane_client_is_left_alone(self) -> None:
        agentcore_module._probe_evaluate(object(), ["Builtin.Helpfulness"])


def test_a_caller_who_may_not_score_stops_the_run_before_the_agent_is_called(
    api: FakeExperimentsApi, dataset_file: Path
) -> None:
    invoker = _TracingInvoker()

    def evaluate(evaluator_id: str, request: dict[str, Any]) -> list[dict[str, Any]]:
        raise AssertionError("nothing is scored")

    engine = _engine(invoker, evaluate)
    engine._runner._client = _AllowedEvaluate("AccessDeniedException")
    with pytest.raises(UsageError, match="bedrock-agentcore:Evaluate was denied"):
        _run(api, dataset_file, invoker, engine)
    assert invoker.calls == []  # the agent was never called
    assert not any(op == "PutExperimentRunResults" for op, _req in api.calls)


# ----------------------------------------------- one budget for waiting on missing spans

_SPAN_COLLECTOR: Any = importlib.import_module(
    "bedrock_agentcore.evaluation.agent_span_collector.agent_span_collector"
)
SPAN: dict[str, Any] = {"traceId": "t", "spanId": "0" * 16, "attributes": {}}


class _Clock:
    """Time that moves only when the collector sleeps, so a 5-minute wait takes no time."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    """AgentCore's span collector runs on this clock (its module's ``time``, not the real one)."""
    fake = _Clock()
    monkeypatch.setattr(
        _SPAN_COLLECTOR,
        "time",
        SimpleNamespace(monotonic=fake.monotonic, sleep=fake.sleep),
    )
    return fake


class _Looking(_evaluation.CloudWatchAgentSpanCollector):
    """AgentCore's own collector and polling loop; only the CloudWatch Logs query is replaced.

    ``appear_on`` maps a session to the look on which its spans first show up (never, if absent).
    The record is shared, because the engine's wrapper polls on a copy of this object.
    """

    def __init__(self, appear_on: dict[str, int] | None = None, **kwargs: Any) -> None:
        kwargs.setdefault("log_group_name", "/aws/test")
        kwargs.setdefault("region", "us-east-1")
        super().__init__(**kwargs)
        self.appear_on: dict[str, int] = appear_on or {}
        self.looks: dict[str, int] = {}

    def _fetch_spans(self, session_id: str, start_time: Any, end_time: Any) -> list[dict[str, Any]]:
        self.looks[session_id] = self.looks.get(session_id, 0) + 1
        found_on = self.appear_on.get(session_id)
        return [SPAN] if found_on is not None and self.looks[session_id] >= found_on else []


def _collect(collector: Any, session_id: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = collector.collect(session_id, NOW, NOW)
    return result


NOW = importlib.import_module("datetime").datetime(2026, 11, 4)


def _session_collector(target: Any) -> Callable[[int], list[dict[str, Any]]]:
    def collect_one(number: int) -> list[dict[str, Any]]:
        return _collect(target, f"s{number}")

    return collect_one


class TestSharedSpanWait:
    def test_the_sessions_of_an_agent_with_no_spans_wait_one_budget_not_one_each(
        self, clock: _Clock
    ) -> None:
        from omni_experiments.agentcore import _SharedSpanWait

        collector = _Looking()  # AgentCore's defaults: 300 s a session, a look every 30 s
        shared = _SharedSpanWait(collector, 300, clock=clock.monotonic)
        for number in range(100):
            assert _collect(shared, f"s{number}") == []
        assert clock.now - 1000.0 <= 300
        assert len(collector.looks) == 100
        assert all(looks >= 1 for looks in collector.looks.values())

    def test_without_the_budget_the_same_run_waits_for_each_session_in_turn(
        self, clock: _Clock
    ) -> None:
        """What the budget fixes, measured: AgentCore's collector alone, on the same clock."""
        collector = _Looking()
        for number in range(100):
            assert _collect(collector, f"s{number}") == []
        assert clock.now - 1000.0 > 20 * 300

    def test_a_session_whose_spans_are_there_never_waits(self, clock: _Clock) -> None:
        from omni_experiments.agentcore import _SharedSpanWait

        collector = _Looking({f"s{n}": 1 for n in range(100)})
        shared = _SharedSpanWait(collector, 300, clock=clock.monotonic)
        for number in range(100):
            assert _collect(shared, f"s{number}") == [SPAN]
        assert clock.sleeps == []
        assert set(collector.looks.values()) == {1}

    def test_spans_that_land_late_are_found_within_the_budget(self, clock: _Clock) -> None:
        from omni_experiments.agentcore import _SharedSpanWait

        collector = _Looking({"late": 4})  # found on the 4th look, 90 s in
        shared = _SharedSpanWait(collector, 300, clock=clock.monotonic)
        assert _collect(shared, "late") == [SPAN]
        assert clock.now - 1000.0 == 90

    def test_after_the_budget_is_spent_a_session_still_looks_once(self, clock: _Clock) -> None:
        from omni_experiments.agentcore import _SharedSpanWait

        collector = _Looking({"there": 1})
        shared = _SharedSpanWait(collector, 60, clock=clock.monotonic)
        assert _collect(shared, "never") == []  # uses up the 60 s
        spent = clock.now
        assert _collect(shared, "there") == [SPAN]  # its spans are there: one look is enough
        assert _collect(shared, "never-either") == []
        assert clock.now == spent
        assert collector.looks["there"] == 1

    def test_a_budget_of_zero_looks_once_and_never_sleeps(self, clock: _Clock) -> None:
        from omni_experiments.agentcore import _SharedSpanWait

        collector = _Looking()
        shared = _SharedSpanWait(collector, 0, clock=clock.monotonic)
        for number in range(5):
            assert _collect(shared, f"s{number}") == []
        assert clock.sleeps == []
        assert set(collector.looks.values()) == {1}

    def test_a_budget_above_the_collectors_default_is_honored_so_the_flag_can_be_raised(
        self, clock: _Clock
    ) -> None:
        from omni_experiments.agentcore import _SharedSpanWait

        collector = _Looking({"slow": 41})  # its spans land on the 41st look, 20 minutes in
        shared = _SharedSpanWait(collector, 1800, clock=clock.monotonic)
        assert _collect(shared, "slow") == [SPAN]
        assert clock.now - 1000.0 == 1200
        assert collector.max_wait_seconds == 300  # the collector itself is unchanged

    def test_a_lone_session_waits_as_long_as_the_collector_alone_would(self, clock: _Clock) -> None:
        """At the default budget a run of one session is exactly what it was."""
        from omni_experiments.agentcore import DEFAULT_SPAN_TIMEOUT_SECONDS, _SharedSpanWait

        alone = _Looking()
        _collect(alone, "s")
        waited_alone = clock.now - 1000.0
        clock.now = 1000.0
        shared = _SharedSpanWait(_Looking(), DEFAULT_SPAN_TIMEOUT_SECONDS, clock=clock.monotonic)
        _collect(shared, "s")
        assert clock.now - 1000.0 == waited_alone

    def test_each_call_is_given_what_is_left_of_the_budget_and_never_less_than_zero(self) -> None:
        from omni_experiments.agentcore import _SharedSpanWait

        seen: list[float] = []

        class Spy:
            max_wait_seconds = 100

            def collect(self, session_id: str, start_time: Any, end_time: Any) -> list[Any]:
                seen.append(self.max_wait_seconds)
                return []

        now = [50.0]
        shared = _SharedSpanWait(Spy(), 60, clock=lambda: now[0])
        for moment in (50.0, 80.0, 100.0, 110.0, 500.0):
            now[0] = moment
            _collect(shared, "s")
        # The budget is 60 s from the first call (t=50): 60, 30, 10, 0, and 0 once it is past.
        assert seen == [60, 30, 10, 0, 0]

    def test_a_collector_whose_wait_cannot_be_set_is_used_as_it_is(self) -> None:
        """A library that made the wait read-only must not break every run: no cap, but it works."""
        from omni_experiments.agentcore import _SharedSpanWait

        calls: list[str] = []

        class ReadOnlyWait:
            @property
            def max_wait_seconds(self) -> int:
                return 300

            def collect(self, session_id: str, start_time: Any, end_time: Any) -> list[Any]:
                calls.append(session_id)
                return [SPAN]

        assert _collect(_SharedSpanWait(ReadOnlyWait(), 10), "s1") == [SPAN]
        assert calls == ["s1"]

    def test_a_collector_that_cannot_be_copied_is_used_as_it_is(self) -> None:
        from omni_experiments.agentcore import _SharedSpanWait

        class NoCopy:
            max_wait_seconds = 300

            def __copy__(self) -> Any:
                message = "no copies"
                raise TypeError(message)

            def collect(self, session_id: str, start_time: Any, end_time: Any) -> list[Any]:
                return [SPAN]

        assert _collect(_SharedSpanWait(NoCopy(), 10), "s") == [SPAN]

    def test_an_error_from_the_collector_itself_still_reaches_the_caller(
        self, clock: _Clock
    ) -> None:
        """Only the copy is guarded: a failing query must not be swallowed and reported as no spans."""
        from omni_experiments.agentcore import _SharedSpanWait

        class Failing(_Looking):
            def _fetch_spans(
                self, session_id: str, start_time: Any, end_time: Any
            ) -> list[dict[str, Any]]:
                message = "AccessDeniedException: logs:StartQuery"
                raise RuntimeError(message)

        shared = _SharedSpanWait(Failing(), 30, clock=clock.monotonic)
        with pytest.raises(RuntimeError, match="AccessDenied"):
            _collect(shared, "s")

    def test_the_collector_is_polled_on_a_copy_and_never_changed(self, clock: _Clock) -> None:
        from omni_experiments.agentcore import _SharedSpanWait

        collector = _Looking()
        shared = _SharedSpanWait(collector, 30, clock=clock.monotonic)
        _collect(shared, "s")
        assert collector.max_wait_seconds == 300

    def test_sessions_collected_on_a_pool_share_one_budget(self) -> None:
        """AgentCore's runner collects on a thread pool: real threads, real clock, a short budget."""
        from concurrent.futures import ThreadPoolExecutor

        from omni_experiments.agentcore import _SharedSpanWait

        collector = _Looking(poll_interval_seconds=0.01)
        shared = _SharedSpanWait(collector, 0.3)
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_session_collector(shared), range(40)))
        assert results == [[]] * 40
        # Ten waves of 300 s without the budget; about 0.3 s with it.
        assert time.monotonic() - started < 5
        assert len(collector.looks) == 40

    @pytest.mark.parametrize(
        "attributes", [{}, {"max_wait_seconds": "300"}, {"max_wait_seconds": True}]
    )
    def test_a_collector_without_a_numeric_wait_is_called_as_it_is(
        self, attributes: dict[str, Any]
    ) -> None:
        from omni_experiments.agentcore import _SharedSpanWait

        collector = SimpleNamespace(**attributes)
        calls: list[str] = []

        def collect(session_id: str, start_time: Any, end_time: Any) -> list[dict[str, Any]]:
            calls.append(session_id)
            return [SPAN]

        collector.collect = collect
        assert _collect(_SharedSpanWait(collector, 0), "s1") == [SPAN]
        assert calls == ["s1"]


class TestSpanTimeout:
    @pytest.mark.parametrize("value", [0, 1, 300, 12.5])
    def test_a_finite_number_of_seconds_is_accepted(self, value: float) -> None:
        assert agentcore_module.check_span_timeout(value) == float(value)

    @pytest.mark.parametrize("value", [-1, -0.001, float("nan"), float("inf"), True, "300", None])
    def test_anything_else_is_a_usage_error(self, value: Any) -> None:
        with pytest.raises(UsageError, match="span timeout"):
            agentcore_module.check_span_timeout(value)

    def test_the_engine_rejects_a_bad_value_before_anything_runs(self) -> None:
        with pytest.raises(UsageError, match="span timeout"):
            AgentCoreEngine(region="us-east-1", span_timeout_seconds=-5)

    def test_the_default_matches_agentcores_own_wait_for_one_session(self) -> None:
        assert _Looking().max_wait_seconds == agentcore_module.DEFAULT_SPAN_TIMEOUT_SECONDS

    def test_the_engines_own_collector_gets_the_budget_and_a_run_ends_with_spans_missing(
        self,
        clock: _Clock,
        monkeypatch: pytest.MonkeyPatch,
        api: FakeExperimentsApi,
        dataset_file: Path,
    ) -> None:
        """The whole path: the engine builds its collector, 3 sessions emit no spans, none waits."""
        monkeypatch.setattr(
            agentcore_module,
            "_evaluation",
            lambda: SimpleNamespace(
                **{**vars(_evaluation), "CloudWatchAgentSpanCollector": _Looking}
            ),
        )
        invoker = _TracingInvoker()
        engine = AgentCoreEngine(
            runner=_runner(lambda _e, _r: [{"value": 1.0}], {"Builtin.Helpfulness": "TRACE"}),
            evaluation_delay_seconds=0,
            span_timeout_seconds=0,
        )
        _run(api, dataset_file, invoker, engine)
        codes = {i["evaluators"][0]["error"]["code"] for i in _put_results(api)}
        assert codes == {"SPANS_MISSING"}
        assert len(_put_results(api)) == 3
        assert clock.sleeps == []
