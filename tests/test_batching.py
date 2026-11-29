# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reporting cases in requests that fit the service's size limit.

The oracle is botocore's serializer for botocore's own CloudWatch Omni model, not the SDK's own
estimate: a test that asked the estimator whether the estimator was right could not fail.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import pytest

from omni_experiments import ApiError, run_experiment
from omni_experiments.types import Case, CaseResult, EvaluatorResult, TurnInput, TurnRecord
from omni_experiments.wire import REQUEST_BUDGET, case_result_to_wire, wire_size

from .fake_api import FakeExperimentsApi
from .helpers import ROLE, RULE, ScriptedInvoker
from .stubs import StubEvaluator

if TYPE_CHECKING:
    from pathlib import Path

botocore_loaders = pytest.importorskip("botocore.loaders")
botocore_model = pytest.importorskip("botocore.model")
botocore_serialize = pytest.importorskip("botocore.serialize")

_SERVICE = botocore_model.ServiceModel(
    botocore_loaders.Loader().load_service_model("cloudwatchomni", "service-2"),
    "cloudwatchomni",
)
_SERIALIZER = botocore_serialize.create_serializer(_SERVICE.metadata["protocol"])
_PUT = _SERVICE.operation_model("PutExperimentRunResults")

# The service documents 1,048,576 bytes. Measured against the service, requests of 1, 5 and 25
# cases were accepted up to at least 1,043,696 bytes, so this fake refuses just below that.
SAFE_LIMIT = 1_043_000


def real_size(request: dict[str, Any]) -> int:
    """The bytes of the CBOR body botocore would send for this request."""
    return len(_SERIALIZER.serialize_to_request(request, _PUT)["body"])


class SizedApi(FakeExperimentsApi):
    """The fake, plus the size limit measured on the wire, and a record of each request's size."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.sizes: list[int] = []

    def put_experiment_run_results(self, **kwargs: Any) -> dict[str, Any]:
        size = real_size(kwargs)
        self.sizes.append(size)
        if size > SAFE_LIMIT:
            raise ApiError(
                "ValidationException", f"Request payload exceeds the maximum of {SAFE_LIMIT} bytes"
            )
        return super().put_experiment_run_results(**kwargs)

    def put_requests(self) -> list[dict[str, Any]]:
        return [req for op, req in self.calls if op == "PutExperimentRunResults"]


def run(api: FakeExperimentsApi, dataset: Path, invoker: ScriptedInvoker, **overrides: Any) -> Any:
    kwargs: dict[str, Any] = {
        "dataset": str(dataset),
        "agent_endpoint": "https://agent.example.com/invoke",
        "service_name": "support-agent",
        "environment": "beta",
        "results_log_group": "/aws/cloudwatch/experiments/results",
        "sleep": lambda _s: None,
        "env": {},
        "api": api,
        "evaluator": StubEvaluator(["Builtin.Helpfulness"]),
        "agent_invoker": invoker,
        "rule": RULE,
        "experiment": "pr-gate",
        "execution_role_arn": ROLE,
    }
    kwargs.update(overrides)
    return run_experiment(**kwargs)


def write_dataset(path: Path, cases: int) -> Path:
    path.write_text(
        "".join(f'{{"case_id": "c{i:03d}", "input": "question {i}"}}\n' for i in range(cases)),
        encoding="utf-8",
    )
    return path


def answering(chars: int, char: str = "x") -> ScriptedInvoker:
    return ScriptedInvoker(lambda _text: char * chars)


def reported_ids(api: SizedApi) -> list[str]:
    return [item["caseId"] for req in api.put_requests() for item in req["results"]]


# ----------------------------------------------------------------------- the estimate


def _result(output: str, **extra: Any) -> dict[str, Any]:
    case = Case("c1", (TurnInput(0, "q"),), ordinal=extra.pop("ordinal", None))
    turn = TurnRecord(
        trace_id="ab" * 16,
        latency_ms=extra.pop("latency_ms", 5),
        input="q",
        output=output,
    )
    evaluator = EvaluatorResult(
        "Builtin.Helpfulness",
        score=extra.pop("score", 0.5),
        explanation=extra.pop("explanation", None),
        label="Helpful",
    )
    result = CaseResult(
        case,
        "COMPLETED",
        session_id="c1-" + "9" * 36,
        turns=[turn],
        evaluators=[evaluator],
        started_at=datetime(2026, 11, 4, tzinfo=timezone.utc),
        completed_at=datetime(2026, 11, 4, tzinfo=timezone.utc),
    )
    return case_result_to_wire(result)


def _request(results: list[dict[str, Any]], with_run: bool = False) -> dict[str, Any]:
    request: dict[str, Any] = {
        "experimentId": "exp-01AAAAAAAAAAAAAAAAAAAAAAAA",
        "runId": "r" * 40,
        "clientToken": "f" * 32,
        "results": results,
    }
    if with_run:
        request["run"] = {
            "producer": {"kind": "SDK", "name": "omni-experiments", "version": "3.0.0"},
            "dataset": {
                "source": "FILE",
                "id": "cases",
                "name": "cases.jsonl",
                "caseCount": 3,
                "contentHash": "sha256:" + "a" * 64,
            },
            "target": {"httpsEndpoint": {"url": "https://agent.example.com/invoke"}},
            "evaluators": [{"evaluatorId": "Builtin.Helpfulness", "ratingScale": "NUMERIC"}],
            "startedAt": datetime(2026, 11, 4, tzinfo=timezone.utc),
            "metadata": {"promptVersion": "7", "note": "é日😀"},
        }
    return request


ALPHABETS = {
    "ascii": "a",
    "two-byte": "é",
    "three-byte": "日",
    "four-byte": "😀",
    "quote and newline": '"\n',
    "control": "\x01",
}
# Lengths either side of the points where CBOR's length header grows (23/24, 255/256, 65535/65536).
LENGTHS = [0, 1, 23, 24, 255, 256, 65_535, 65_536, 200_000]


@pytest.mark.parametrize("length", LENGTHS)
@pytest.mark.parametrize("alphabet", list(ALPHABETS))
def test_the_estimate_is_never_below_the_bytes_botocore_sends(alphabet: str, length: int) -> None:
    text = (ALPHABETS[alphabet] * length)[:length]
    for with_run in (False, True):
        request = _request(
            [_result(text), _result(text, ordinal=70_000, latency_ms=2**40)], with_run
        )
        assert wire_size(request) >= real_size(request), (alphabet, length, with_run)


def test_long_run_metadata_keys_and_values_are_counted() -> None:
    """Metadata keys are the caller's, up to 128 characters; 50 entries of 128 + 256 characters."""
    request = _request([_result("a")], with_run=True)
    request["run"]["metadata"] = {f"{i:03d}" + "k" * 125: "v" * 256 for i in range(50)}
    assert wire_size(request) >= real_size(request)
    # Over by the 9-byte header allowance on each of the 100 strings, not by much more.
    assert wire_size(request) <= real_size(request) * 1.10


def test_a_boolean_member_is_counted() -> None:
    """explanationTruncated is a boolean: one byte on the wire, never less in the estimate."""
    result = _result("a")
    result["evaluators"][0]["explanationTruncated"] = True
    request = _request([result])
    assert wire_size(request) >= real_size(request)
    without = _request([_result("a")])
    assert real_size(request) > real_size(without)  # the oracle does see the member
    assert wire_size(request) > wire_size(without)  # and so does the estimate


def test_the_estimate_is_close_enough_not_to_split_requests_needlessly() -> None:
    request = _request([_result("é" * 100_000)])
    # A JSON copy of this (what an earlier draft measured) would be three times the real size.
    assert wire_size(request) <= real_size(request) * 1.01


def test_a_value_botocore_would_reject_does_not_break_the_estimate() -> None:
    assert wire_size({"output": "\ud800 lone surrogate"}) > 0


# ---------------------------------------------------------------------- the reporter


def test_25_cases_with_45k_character_answers_now_complete(tmp_path: Path) -> None:
    """The failure seen against the service: 1.1 MB in one request, exit 3, nothing saved."""
    api = SizedApi()
    result = run(api, write_dataset(tmp_path / "d.jsonl", 25), answering(45_000))
    assert (result.exit_code, result.status, result.verdict) == (0, "COMPLETED", "PASSED")
    assert len(api.sizes) > 1 and max(api.sizes) <= REQUEST_BUDGET
    assert sorted(reported_ids(api)) == [f"c{i:03d}" for i in range(25)]


def test_the_same_run_fails_without_the_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The oracle can fail: with the size check off, the same run is refused by the fake."""
    from omni_experiments import runner

    monkeypatch.setattr(runner, "REQUEST_BUDGET", 10**12)
    api = SizedApi()
    with pytest.raises(ApiError, match="exceeds the maximum"):
        run(api, write_dataset(tmp_path / "d.jsonl", 25), answering(45_000))


def test_small_cases_still_go_in_batches_of_25(tmp_path: Path) -> None:
    api = SizedApi()
    run(api, write_dataset(tmp_path / "d.jsonl", 60), ScriptedInvoker())
    assert [len(req["results"]) for req in api.put_requests()] == [25, 25, 10]


def test_batch_size_still_applies_when_everything_would_fit(tmp_path: Path) -> None:
    api = SizedApi()
    run(api, write_dataset(tmp_path / "d.jsonl", 7), ScriptedInvoker(), batch_size=3)
    assert [len(req["results"]) for req in api.put_requests()] == [3, 3, 1]


def test_every_case_is_reported_exactly_once_and_the_run_block_rides_only_first(
    tmp_path: Path,
) -> None:
    api = SizedApi()
    run(api, write_dataset(tmp_path / "d.jsonl", 40), answering(50_000), concurrency=1)
    puts = api.put_requests()
    assert len(puts) >= 3  # 40 x 50 KB is 2 MB: at most 17 cases fit in a request
    assert "run" in puts[0] and all("run" not in req for req in puts[1:])
    assert sorted(reported_ids(api)) == [f"c{i:03d}" for i in range(40)]
    assert len({req["clientToken"] for req in puts}) == len(puts)


def test_requests_are_not_split_more_than_the_size_needs(tmp_path: Path) -> None:
    """Non-ASCII answers: every request but the last is nearly full, so none was split early."""
    api = SizedApi()
    run(api, write_dataset(tmp_path / "d.jsonl", 24), answering(60_000, "日"), concurrency=1)
    assert max(api.sizes) <= REQUEST_BUDGET
    assert all(size > REQUEST_BUDGET * 0.7 for size in api.sizes[:-1]), api.sizes
    each = 3 * 60_000
    expected = math.ceil(24 * each / (REQUEST_BUDGET - 3_000))
    assert len(api.sizes) <= expected + 1


def test_a_case_over_the_budget_on_its_own_is_sent_alone_not_dropped(tmp_path: Path) -> None:
    api = SizedApi()
    invoker = ScriptedInvoker(lambda text: "x" * (240_000 if text == "question 1" else 100))
    # Four turns of 240,000 characters is about 960 KB: over the budget but under the 1 MiB request
    # cap. The design allows 256 KB for one case, so the real service would refuse this one; the
    # fake does not check that. What is tested is that such a case is sent alone and not dropped.
    path = tmp_path / "d.jsonl"
    path.write_text(
        '{"case_id": "a", "input": "question 0"}\n'
        '{"case_id": "big", "turns": ['
        + ",".join('{"input": "question 1"}' for _ in range(4))
        + "]}\n"
        '{"case_id": "z", "input": "question 2"}\n',
        encoding="utf-8",
    )
    result = run(api, path, invoker, concurrency=1)
    assert result.exit_code == 0
    sizes_by_request = [
        (len(r["results"]), s) for r, s in zip(api.put_requests(), api.sizes, strict=True)
    ]
    big = next(n for n, s in sizes_by_request if s > REQUEST_BUDGET)
    assert big == 1  # alone
    assert sorted(reported_ids(api)) == ["a", "big", "z"]


def test_a_retry_sends_the_same_request_with_the_same_token(tmp_path: Path) -> None:
    api = SizedApi()
    api.fail_next["PutExperimentRunResults"] = [ApiError("InternalServerException", "boom")]
    run(api, write_dataset(tmp_path / "d.jsonl", 25), answering(45_000), concurrency=1)
    first, retry = api.put_requests()[:2]
    assert first == retry and first["clientToken"] == retry["clientToken"]
    assert sorted(set(reported_ids(api))) == [f"c{i:03d}" for i in range(25)]


def test_a_large_run_block_is_counted_so_the_first_request_holds_fewer_cases(
    tmp_path: Path,
) -> None:
    metadata = {f"k{i:02d}": "v" * 4_000 for i in range(50)}
    plain, loaded = SizedApi(), SizedApi()
    path = write_dataset(tmp_path / "d.jsonl", 25)
    run(plain, path, answering(33_000), concurrency=1)
    run(loaded, path, answering(33_000), concurrency=1, metadata=metadata, experiment="other")
    assert len(loaded.put_requests()[0]["results"]) < len(plain.put_requests()[0]["results"])
    assert max(loaded.sizes) <= REQUEST_BUDGET


def test_a_stopped_run_still_reports_what_finished_in_requests_that_fit(
    tmp_path: Path,
) -> None:
    """A stop reports the cases that finished, then the rest as NOT_RUN, all under the budget."""
    import threading

    api = SizedApi()
    stop = threading.Event()
    answered = 0

    def answer(_text: str) -> str:
        nonlocal answered
        answered += 1
        if answered == 12:
            stop.set()  # as the CLI's SIGINT/SIGTERM handler does
        return "x" * 45_000

    result = run(
        api,
        write_dataset(tmp_path / "d.jsonl", 25),
        ScriptedInvoker(answer),
        concurrency=1,
        stop_event=stop,
    )
    assert result.status != "COMPLETED"
    assert max(api.sizes) <= REQUEST_BUDGET
    assert sorted(reported_ids(api)) == [f"c{i:03d}" for i in range(25)]
    statuses = {
        item["caseId"]: item["executionStatus"] for r in api.put_requests() for item in r["results"]
    }
    assert "NOT_RUN" in statuses.values() and "COMPLETED" in statuses.values()


def test_has_results_is_true_while_cases_wait_to_be_sent() -> None:
    from omni_experiments.runner import _Api, _Reporter

    reporter = _Reporter(
        _Api(FakeExperimentsApi(), lambda _s: None), "exp-1", "run-1", {}, batch_size=25
    )
    assert not reporter.has_results
    reporter.add(CaseResult(Case("c1", (TurnInput(0, "q"),)), "NOT_RUN"))
    assert reporter.has_results


# ------------------------------------------------- the reporter on its own (when it sends)


class _Recording(FakeExperimentsApi):
    """An API that records each put and accepts it, without checking it against a run."""

    def __init__(self) -> None:
        super().__init__()
        self.puts: list[dict[str, Any]] = []

    def put_experiment_run_results(self, **kwargs: Any) -> dict[str, Any]:
        self.puts.append(kwargs)
        return {"caseWrites": []}


def _reporter(batch_size: int = 25, run_block: dict[str, Any] | None = None) -> Any:
    from omni_experiments.runner import _Api, _Reporter

    api = _Recording()
    reporter = _Reporter(
        _Api(api, lambda _s: None),
        "exp-01AAAAAAAAAAAAAAAAAAAAAAAA",
        "run-1",
        run_block or {},
        batch_size,
    )
    return reporter, api


def _case(case_id: str, chars: int = 10) -> CaseResult:
    turn = TurnRecord(trace_id="ab" * 16, input="q", output="x" * chars)
    return CaseResult(Case(case_id, (TurnInput(0, "q"),)), "COMPLETED", turns=[turn])


def test_a_full_batch_is_sent_as_soon_as_its_last_case_is_added_and_not_before() -> None:
    reporter, api = _reporter(batch_size=3)
    reporter.add(_case("a"))
    reporter.add(_case("b"))
    assert api.puts == []  # two of three: nothing yet
    reporter.add(_case("c"))
    assert [len(p["results"]) for p in api.puts] == [3]
    assert reporter.reported == 3 and reporter.has_results


def test_a_case_that_does_not_fit_beside_the_waiting_ones_sends_them_without_it() -> None:
    reporter, api = _reporter()
    for name in ("a", "b", "c"):
        reporter.add(_case(name, 290_000))  # 3 x 290 KB = 871 KB: all three fit the 900 KB budget
    assert api.puts == []
    reporter.add(_case("d", 290_000))  # a fourth would be 1.16 MB
    assert [[i["caseId"] for i in p["results"]] for p in api.puts] == [["a", "b", "c"]]
    reporter.flush()
    assert [[i["caseId"] for i in p["results"]] for p in api.puts] == [["a", "b", "c"], ["d"]]
    assert reporter.reported == 4


def test_a_case_over_the_budget_alone_is_sent_alone_and_the_next_one_waits_for_company() -> None:
    reporter, api = _reporter()
    reporter.add(_case("small"))
    reporter.add(_case("huge", 1_000_000))  # over the budget by itself (the service decides)
    assert [[i["caseId"] for i in p["results"]] for p in api.puts] == [["small"]]
    reporter.add(_case("after"))
    assert [[i["caseId"] for i in p["results"]] for p in api.puts] == [["small"], ["huge"]]
    reporter.flush()
    assert [[i["caseId"] for i in p["results"]] for p in api.puts][-1] == ["after"]
    assert reporter.reported == 3


def test_flush_with_nothing_pending_sends_nothing() -> None:
    reporter, api = _reporter()
    reporter.flush()
    assert api.puts == [] and not reporter.has_results


def test_the_run_block_is_counted_in_the_first_request_only() -> None:
    block = _request([], with_run=True)["run"]
    block["metadata"] = {f"k{i:02d}": "v" * 250 for i in range(50)}
    reporter, api = _reporter(run_block=block)
    for name in ("a", "b", "c"):
        reporter.add(_case(name, 297_000))  # 892 KB: fits alone, but not beside a 13.6 KB block
    reporter.flush()
    assert [len(p["results"]) for p in api.puts] == [2, 1]
    assert "run" in api.puts[0] and "run" not in api.puts[1]
    assert all(real_size(p) <= REQUEST_BUDGET for p in api.puts)
