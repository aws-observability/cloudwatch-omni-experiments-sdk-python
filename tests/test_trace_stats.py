# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Trace stats: turning them on (create, reuse, update), and showing them (get).

The service collects statistics from the agent's spans after each run ends when the experiment's
configuration has ``collectTraceStats``, and returns them on the run as ``traceStats``.
"""

from __future__ import annotations

import importlib.util
import json
from typing import TYPE_CHECKING, Any

import pytest

from omni_experiments import ApiError, UsageError, cli, render
from omni_experiments.hosted import HostedCreate, start_run
from omni_experiments.manage import update_experiment
from omni_experiments.wire import dataset_experiment_config

from .fake_api import FakeExperimentsApi
from .helpers import ROLE, config_of
from .test_cli_commands import ARN, CREATE_FLAGS, RULE_JSON, _stored, make, run_cli
from .test_runner import creates, run

if TYPE_CHECKING:
    from pathlib import Path

    from .helpers import ScriptedInvoker

NEW_ROLE = "arn:aws:iam::111122223333:role/new-role"
NEW_RESULTS = "/aws/cloudwatch/new-results"


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> FakeExperimentsApi:
    """One fake for both the library calls and the CLI (through ``cli._build_api``)."""
    fake = FakeExperimentsApi()

    def build(_args: object) -> FakeExperimentsApi:
        return fake

    monkeypatch.setattr(cli, "_build_api", build)
    return fake


# ------------------------------------------------------------------ the create configuration


def test_the_create_config_carries_collect_trace_stats_only_when_on() -> None:
    on = dataset_experiment_config(
        execution_role_arn=ROLE,
        results_log_group="/aws/cloudwatch/r",
        trace_log_groups=None,
        collect_trace_stats=True,
    )
    off = dataset_experiment_config(
        execution_role_arn=ROLE, results_log_group="/aws/cloudwatch/r", trace_log_groups=None
    )
    assert on["experimentConfig"]["dataset"]["collectTraceStats"] is True
    # Off is left out, not sent as false: the service reads it absent as off.
    assert "collectTraceStats" not in off["experimentConfig"]["dataset"]


# ------------------------------------------------------------------ client-side runs


class TestRunCreatesOrReuses:
    def test_a_new_experiment_is_created_with_trace_stats_on(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        run(api, dataset_file, invoker, collect_trace_stats=True)
        (made,) = creates(api)
        assert config_of(made)["collectTraceStats"] is True

    def test_without_the_flag_the_new_experiment_has_none(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        run(api, dataset_file, invoker)
        (made,) = creates(api)
        assert "collectTraceStats" not in config_of(made)

    def test_a_create_refused_for_the_role_says_what_to_add(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        api.fail_next["CreateExperiment"] = [
            ApiError(
                "ValidationException",
                f"TRACE_STATS_ACCESS_DENIED: the execution role {ROLE} can't read telemetry",
                "TRACE_STATS_ACCESS_DENIED",
            )
        ]
        with pytest.raises(ApiError) as raised:
            run(api, dataset_file, invoker, collect_trace_stats=True)
        message = raised.value.message or ""
        assert message.startswith("TRACE_STATS_ACCESS_DENIED: the execution role")
        assert "docs/permissions.md (Trace stats)" in message
        assert "--collect-trace-stats out" in message
        assert raised.value.reason == "TRACE_STATS_ACCESS_DENIED"
        assert invoker.calls == []  # the agent was never called

    def test_other_create_refusals_are_unchanged(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        refusal = ApiError(
            "ValidationException",
            "EXECUTION_ROLE_NOT_ASSUMABLE: no",
            "EXECUTION_ROLE_NOT_ASSUMABLE",
        )
        api.fail_next["CreateExperiment"] = [refusal]
        with pytest.raises(ApiError) as raised:
            run(api, dataset_file, invoker, collect_trace_stats=True)
        assert raised.value.message == "EXECUTION_ROLE_NOT_ASSUMABLE: no"

    def test_an_experiment_without_trace_stats_is_refused_before_the_agent_is_called(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        first = run(api, dataset_file, invoker, run_id="a")
        turns = len(invoker.calls)
        with pytest.raises(UsageError, match="doesn't collect trace stats") as raised:
            run(api, dataset_file, invoker, run_id="b", collect_trace_stats=True)
        message = str(raised.value)
        assert f"experiments update {first.experiment_id} --collect-trace-stats" in message
        assert "two Trace stats statements" in message
        assert len(invoker.calls) == turns  # no case ran
        assert len(creates(api)) == 1  # and no second experiment was made

    def test_an_experiment_with_trace_stats_is_reused_with_the_flag(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        first = run(api, dataset_file, invoker, run_id="a", collect_trace_stats=True)
        second = run(api, dataset_file, invoker, run_id="b", collect_trace_stats=True)
        assert second.experiment_id == first.experiment_id
        assert len(creates(api)) == 1

    def test_an_experiment_with_trace_stats_is_reused_without_the_flag_and_keeps_them(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        first = run(api, dataset_file, invoker, run_id="a", collect_trace_stats=True)
        second = run(api, dataset_file, invoker, run_id="b")
        assert second.experiment_id == first.experiment_id
        assert config_of(_stored(api, first.experiment_id))["collectTraceStats"] is True

    def test_a_reused_experiment_that_turned_trace_stats_on_with_update_is_accepted(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        # The refusal's own advice works: update, then the run.
        first = run(api, dataset_file, invoker, run_id="a")
        update_experiment(api, first.experiment_id, collect_trace_stats=True)
        second = run(api, dataset_file, invoker, run_id="b", collect_trace_stats=True)
        assert second.experiment_id == first.experiment_id


# ------------------------------------------------------------------ hosted runs (start)


class TestStart:
    def _argv(self, *extra: str) -> list[str]:
        return [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--evaluators",
            "E1",
            "--experiment",
            "new-gate",
            "--agent-endpoint",
            ARN,
            "--rule",
            RULE_JSON,
            *extra,
        ]

    def test_start_creates_the_experiment_with_trace_stats_on(
        self, api: FakeExperimentsApi
    ) -> None:
        assert run_cli(*self._argv(*CREATE_FLAGS, "--collect-trace-stats")) == 0
        (made,) = (req for op, req in api.calls if op == "CreateExperiment")
        assert config_of(made)["collectTraceStats"] is True

    def test_start_without_the_flag_creates_it_without(self, api: FakeExperimentsApi) -> None:
        assert run_cli(*self._argv(*CREATE_FLAGS)) == 0
        (made,) = (req for op, req in api.calls if op == "CreateExperiment")
        assert "collectTraceStats" not in config_of(made)

    def test_start_create_refused_for_the_role_says_what_to_add(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        api.fail_next["CreateExperiment"] = [
            ApiError(
                "ValidationException",
                f"TRACE_STATS_ACCESS_DENIED: the execution role {ROLE} can't read telemetry",
                "TRACE_STATS_ACCESS_DENIED",
            )
        ]
        assert run_cli(*self._argv(*CREATE_FLAGS, "--collect-trace-stats")) != 0
        err = capsys.readouterr().err
        assert "TRACE_STATS_ACCESS_DENIED" in err and "docs/permissions.md (Trace stats)" in err
        assert not any(op == "StartExperimentRun" for op, _ in api.calls)

    def _existing_argv(self, exp: str) -> list[str]:
        return ["start", "--dataset", "agentcore:ds-1@1", "--evaluators", "E1", "--experiment", exp,
                "--agent-endpoint", ARN, "--rule", RULE_JSON, "--collect-trace-stats"]  # fmt: skip

    def test_the_flag_alone_refuses_an_existing_experiment_without_trace_stats(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        assert run_cli(*self._existing_argv(exp)) == 3
        assert f"experiments update {exp} --collect-trace-stats" in capsys.readouterr().err
        assert not any(op == "StartExperimentRun" for op, _ in api.calls)

    def test_the_flag_alone_starts_on_an_existing_experiment_with_trace_stats(
        self, api: FakeExperimentsApi
    ) -> None:
        # As `run` does: the flag asks for trace stats, and this experiment collects them.
        exp = make(api)
        assert run_cli("update", exp, "--collect-trace-stats") == 0
        assert run_cli(*self._existing_argv(exp)) == 0
        assert sum(op == "StartExperimentRun" for op, _ in api.calls) == 1

    def test_the_create_flags_reuse_an_experiment_with_trace_stats(
        self, api: FakeExperimentsApi
    ) -> None:
        assert run_cli(*self._argv(*CREATE_FLAGS, "--collect-trace-stats")) == 0
        assert run_cli(*self._argv(*CREATE_FLAGS, "--collect-trace-stats")) == 0
        assert sum(op == "CreateExperiment" for op, _ in api.calls) == 1
        assert sum(op == "StartExperimentRun" for op, _ in api.calls) == 2

    def test_an_existing_experiment_without_trace_stats_is_refused(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert run_cli(*self._argv(*CREATE_FLAGS)) == 0
        assert run_cli(*self._argv(*CREATE_FLAGS, "--collect-trace-stats")) == 3
        assert "doesn't collect trace stats" in capsys.readouterr().err
        assert sum(op == "StartExperimentRun" for op, _ in api.calls) == 1

    def test_start_run_from_python_turns_trace_stats_on_for_the_experiment_it_creates(
        self, api: FakeExperimentsApi
    ) -> None:
        create = HostedCreate(
            service_name="svc", environment="beta", trace_log_groups=["aws/spans"], evaluators=[],
            execution_role_arn=ROLE,
        )  # fmt: skip
        start_run(api, experiment="py-gate", agent_endpoint=ARN, dataset="agentcore:ds-1@1",
                  rule=RULE_JSON, create=create, collect_trace_stats=True)  # fmt: skip
        (made,) = (req for op, req in api.calls if op == "CreateExperiment")
        assert config_of(made)["collectTraceStats"] is True


# ------------------------------------------------------------------ update


def _config(api: FakeExperimentsApi, exp: str) -> dict[str, Any]:
    return config_of(_stored(api, exp))


class TestUpdate:
    def test_collect_trace_stats_alone_keeps_the_rest_of_the_config(
        self, api: FakeExperimentsApi
    ) -> None:
        exp = make(api)
        before = _config(api, exp)
        assert run_cli("update", exp, "--collect-trace-stats") == 0
        sent = next(req for op, req in api.calls if op == "UpdateExperiment")
        assert sent["experimentConfig"]["dataset"] == {**before, "collectTraceStats": True}
        assert _config(api, exp) == {**before, "collectTraceStats": True}

    def test_no_collect_trace_stats_alone_turns_them_off_and_keeps_the_rest(
        self, api: FakeExperimentsApi
    ) -> None:
        exp = make(api)
        before = _config(api, exp)
        assert run_cli("update", exp, "--collect-trace-stats") == 0
        assert run_cli("update", exp, "--no-collect-trace-stats") == 0
        assert _config(api, exp) == before
        assert "collectTraceStats" not in _config(api, exp)

    def test_a_role_change_keeps_trace_stats_on(self, api: FakeExperimentsApi) -> None:
        # The configuration is replaced in full: without this, a role change would turn them off.
        exp = make(api)
        assert run_cli("update", exp, "--collect-trace-stats") == 0
        assert (
            run_cli(
                "update", exp, "--execution-role-arn", NEW_ROLE, "--results-log-group", NEW_RESULTS
            )
            == 0
        )
        config = _config(api, exp)
        assert config["executionRoleArn"] == NEW_ROLE and config["resultsLogGroup"] == NEW_RESULTS
        assert config["collectTraceStats"] is True

    def test_a_role_change_keeps_trace_stats_off(self, api: FakeExperimentsApi) -> None:
        exp = make(api)
        assert (
            run_cli(
                "update", exp, "--execution-role-arn", NEW_ROLE, "--results-log-group", NEW_RESULTS
            )
            == 0
        )
        assert "collectTraceStats" not in _config(api, exp)

    def test_a_role_change_with_no_collect_trace_stats_turns_them_off(
        self, api: FakeExperimentsApi
    ) -> None:
        exp = make(api)
        assert run_cli("update", exp, "--collect-trace-stats") == 0
        argv = [
            "--execution-role-arn",
            NEW_ROLE,
            "--results-log-group",
            NEW_RESULTS,
            "--no-collect-trace-stats",
        ]
        assert run_cli("update", exp, *argv) == 0
        assert "collectTraceStats" not in _config(api, exp)

    def test_a_config_change_with_collect_trace_stats_turns_them_on(
        self, api: FakeExperimentsApi
    ) -> None:
        exp = make(api)
        argv = [
            "--execution-role-arn",
            NEW_ROLE,
            "--results-log-group",
            NEW_RESULTS,
            "--collect-trace-stats",
        ]
        assert run_cli("update", exp, *argv) == 0
        assert _config(api, exp)["collectTraceStats"] is True
        # The trace log groups were left out, so (as before) they're cleared.
        assert "traceLogGroups" not in _config(api, exp)

    def test_a_rename_alone_sends_no_config(self, api: FakeExperimentsApi) -> None:
        exp = make(api)
        assert run_cli("update", exp, "--collect-trace-stats") == 0
        assert run_cli("update", exp, "--name", "renamed") == 0
        sent = [req for op, req in api.calls if op == "UpdateExperiment"][-1]
        assert sent == {"experimentId": exp, "name": "renamed"}
        assert _config(api, exp)["collectTraceStats"] is True

    def test_an_experiment_with_no_role_to_keep_is_a_usage_error(
        self, api: FakeExperimentsApi
    ) -> None:
        exp = make(api)
        del config_of(api._experiments[exp])["executionRoleArn"]
        with pytest.raises(UsageError, match="has no executionRoleArn to keep"):
            update_experiment(api, exp, collect_trace_stats=True)
        assert not any(op == "UpdateExperiment" for op, _ in api.calls)

    def test_the_services_role_refusal_says_what_to_add(
        self,
        api: FakeExperimentsApi,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        exp = make(api)
        assert run_cli("update", exp, "--collect-trace-stats") == 0

        def refuse(**_request: Any) -> Any:
            raise ApiError(
                "ValidationException",
                f"TRACE_STATS_ACCESS_DENIED: the execution role {NEW_ROLE} can't read telemetry",
                "TRACE_STATS_ACCESS_DENIED",
            )

        monkeypatch.setattr(api, "update_experiment", refuse)
        argv = ["--execution-role-arn", NEW_ROLE, "--results-log-group", NEW_RESULTS]
        assert run_cli("update", exp, *argv) != 0
        err = capsys.readouterr().err
        assert "TRACE_STATS_ACCESS_DENIED" in err and NEW_ROLE in err
        assert "docs/permissions.md (Trace stats)" in err and "--no-collect-trace-stats" in err

    def test_other_refusals_get_no_trace_stats_hint(
        self,
        api: FakeExperimentsApi,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        exp = make(api)

        def refuse(**_request: Any) -> Any:
            raise ApiError(
                "ValidationException",
                "EXECUTION_ROLE_NOT_ASSUMABLE: no",
                "EXECUTION_ROLE_NOT_ASSUMABLE",
            )

        monkeypatch.setattr(api, "update_experiment", refuse)
        assert run_cli("update", exp, "--collect-trace-stats") != 0
        assert "--no-collect-trace-stats" not in capsys.readouterr().err

    def test_nothing_to_update_names_the_new_flags(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        assert run_cli("update", exp) == 3
        assert "--collect-trace-stats" in capsys.readouterr().err

    def test_the_trace_log_groups_alone_still_need_the_full_config(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        assert (
            run_cli("update", exp, "--trace-log-group", "/aws/spans", "--collect-trace-stats") == 3
        )
        assert "--execution-role-arn" in capsys.readouterr().err
        assert not any(op == "UpdateExperiment" for op, _ in api.calls)


# ------------------------------------------------------------------ showing it


STATS: dict[str, Any] = {
    "status": "AVAILABLE",
    "casesRead": 16,
    "casesWithSpans": 16,
    "sampled": False,
    "attributes": [
        {
            "name": "MODEL",
            "version": 1,
            "distinct": 1,
            "valuesHash": "sha256:a",
            "values": [{"value": "global.anthropic.claude-sonnet-4-6", "cases": 16}],
        },
        {
            "name": "TOOL_NAME",
            "version": 1,
            "distinct": 12,
            "valuesHash": "sha256:b",
            "values": [{"value": f"tool_{i}", "cases": 10 - i} for i in range(10)],
        },
        {
            "name": "SYSTEM_INSTRUCTIONS",
            "version": 1,
            "distinct": 2,
            "valuesHash": "sha256:c",
            "values": [
                {"value": "sha256:deadbeef", "cases": 15},
                {"value": "sha256:cafe", "cases": 1},
            ],
        },
    ],
    "metrics": [
        {"name": "MODEL_CALLS", "version": 1, "count": 16, "mean": 1.5625, "p50": 2.0, "p90": 2.0},
        {
            "name": "INPUT_TOKENS",
            "version": 1,
            "count": 16,
            "mean": 1579.688,
            "p50": 2018.0,
            "p90": 2145.0,
        },
        {
            "name": "TURN_LATENCY_MS",
            "version": 1,
            "count": 16,
            "mean": 3539.299,
            "p50": 3017.59,
            "p90": 5083.51,
        },
        {"name": "FAILED", "version": 1, "count": 16, "mean": 0.0625, "p50": 0.0, "p90": 0.0},
        {"name": "TOOL_CALLS", "version": 1, "count": 0},
    ],
}


class TestShow:
    def test_available_trace_stats(self) -> None:
        lines = render.trace_stats_lines(STATS)
        assert lines[0] == "trace stats AVAILABLE: 16 of 16 cases had spans"
        assert "  models: global.anthropic.claude-sonnet-4-6 (16)" in lines
        tools = next(line for line in lines if line.startswith("  tools: "))
        assert tools.startswith("  tools: tool_0 (10), tool_1 (9)") and tools.endswith(
            ", and 2 more"
        )
        # A prompt is a hash, never shown as if it were the prompt.
        assert "  prompts: 2 distinct" in lines
        assert not any("deadbeef" in line for line in lines)
        assert "  model calls: mean 1.6, p50 2, p90 2 (per case)" in lines
        assert "  input tokens: mean 1,579.7, p50 2,018, p90 2,145 (per case)" in lines
        assert "  turn latency: mean 3.54 s, p50 3.02 s, p90 5.08 s (per case)" in lines
        assert "  cases with a failure: 6%" in lines
        assert not any(line.startswith("  tool calls") for line in lines)  # no value to show

    def test_partial_and_sampled_trace_stats_say_so(self) -> None:
        lines = render.trace_stats_lines(
            {**STATS, "casesRead": 1000, "casesWithSpans": 403, "sampled": True}
        )
        assert lines[0] == (
            "trace stats AVAILABLE: 403 of 1000 cases had spans (partial: the rest had none), "
            "a sample of the run's cases"
        )

    @pytest.mark.parametrize(
        ("stats", "line"),
        [
            (
                {"status": "PENDING"},
                "trace stats PENDING: collected after the run ends, usually within a few minutes",
            ),
            (
                {"status": "UNAVAILABLE", "statusReason": "SOME_LATER_REASON"},
                "trace stats UNAVAILABLE (SOME_LATER_REASON)",
            ),
        ],
    )
    def test_the_other_states(self, stats: dict[str, Any], line: str) -> None:
        assert render.trace_stats_lines(stats) == [line]

    def test_spans_not_found_names_its_causes(self) -> None:
        # SS-B01, SS-B11, SS-B18: one reason for a wrong environment, spans without one, and
        # traces older than the 7 days read; the line names each.
        lines = render.trace_stats_lines(
            {"status": "UNAVAILABLE", "statusReason": "SPANS_NOT_FOUND"}
        )
        assert lines[0] == "trace stats UNAVAILABLE (SPANS_NOT_FOUND)"
        assert len(lines) == 2 and lines[1] == "  " + render.SPANS_NOT_FOUND_HINT
        for cause in ("service name", "its environment", "bedrock-agentcore:default", "7 days"):
            assert cause in lines[1]

    @pytest.mark.parametrize("reason", ["ACCESS_DENIED", "SCAN_LIMIT", "NO_TRACES", None])
    def test_other_reasons_have_no_hint(self, reason: str | None) -> None:
        stats = {"status": "UNAVAILABLE", **({"statusReason": reason} if reason else {})}
        assert len(render.trace_stats_lines(stats)) == 1

    def test_odd_entries_are_skipped_not_fatal(self) -> None:
        odd = {
            **STATS,
            "attributes": [
                "x",
                {"name": "SOMETHING_NEW", "distinct": 1, "values": [{"value": "v", "cases": 1}]},
            ],
            "metrics": ["y", {"name": "SOMETHING_NEW", "mean": 1}],
        }
        lines = render.trace_stats_lines(odd)
        assert "  something_new: v (1)" in lines

    @pytest.mark.parametrize(
        ("attribute", "line"),
        [
            ({"name": "TOOL_NAME", "distinct": 0, "values": []}, None),  # called no tools
            ({"name": "MODEL", "distinct": 12, "values": []}, "  models: 12 distinct"),
            (
                {"name": "MODEL", "distinct": 1, "values": [{"value": None, "cases": 2}]},
                "  models: 1 distinct",
            ),
            (
                {"name": "MODEL", "distinct": 1, "values": [{"value": "m", "cases": "x"}]},
                "  models: m",
            ),
            ({"name": ["MODEL"], "distinct": 1, "values": [{"value": "m", "cases": 1}]}, None),
            ({"name": "SYSTEM_INSTRUCTIONS", "distinct": 0, "values": []}, None),
        ],
    )
    def test_attributes_with_nothing_to_show(
        self, attribute: dict[str, Any], line: str | None
    ) -> None:
        lines = render.trace_stats_lines({**STATS, "attributes": [attribute], "metrics": []})
        assert lines[1:] == ([line] if line else [])

    @pytest.mark.parametrize(
        "stats",
        [
            {"attributes": 5, "metrics": "x"},
            {"metrics": [{"name": ["MODEL_CALLS"], "mean": 1}]},
            {"metrics": [{"name": "MODEL_CALLS", "mean": 10**400, "p50": 1, "p90": 1}]},
            {"metrics": [{"name": "MODEL_CALLS", "mean": float("nan"), "p50": 1, "p90": 1}]},
            {"metrics": [{"name": "FAILED", "mean": float("inf")}]},
            {"metrics": [{"name": "MODEL_CALLS", "mean": True}]},
            {"casesRead": True, "casesWithSpans": False},
            {"casesRead": -1, "casesWithSpans": 3},
        ],
    )
    def test_malformed_values_never_crash_or_show_as_numbers(self, stats: dict[str, Any]) -> None:
        lines = render.trace_stats_lines({**STATS, **stats})
        text = "\n".join(lines)
        assert lines[0].startswith("trace stats AVAILABLE")
        for bad in ("nan", "inf", "True", "False", "-1 "):
            assert bad not in text
        if "casesRead" in stats:
            assert lines[0] == "trace stats AVAILABLE"

    def test_a_metric_whose_mean_is_not_a_number_is_left_out(self) -> None:
        for mean in (True, "2", None, float("nan")):
            metric = {"name": "MODEL_CALLS", "mean": mean, "p50": 1, "p90": 1}
            lines = render.trace_stats_lines({**STATS, "attributes": [], "metrics": [metric]})
            assert lines[1:] == [], mean

    def test_a_metric_with_a_mean_but_no_percentiles(self) -> None:
        lines = render.trace_stats_lines(
            {**STATS, "attributes": [], "metrics": [{"name": "MODEL_CALLS", "mean": 2}]}
        )
        assert lines[1:] == ["  model calls: mean 2, p50 -, p90 - (per case)"]

    def test_a_list_rows_status_only_trace_stats(self) -> None:
        # ListExperimentRuns carries the status only; it renders as the state alone.
        row = {"status": "AVAILABLE", "computedAt": "2026-11-16T00:00:00Z"}
        assert render.trace_stats_lines(row) == ["trace stats AVAILABLE"]

    def test_run_lines_end_with_the_trace_stats_and_runs_without_them_are_unchanged(self) -> None:
        base: dict[str, Any] = {"runId": "r", "status": "COMPLETED"}
        assert not any("trace stats" in line for line in render.run_lines(base))
        assert (
            render.run_lines({**base, "traceStats": {"status": "PENDING"}})[-1]
            == "trace stats PENDING: collected after the run ends, usually within a few minutes"
        )

    def test_a_trace_stats_value_cannot_drive_the_terminal(self) -> None:
        evil = {
            **STATS,
            "attributes": [
                {
                    "name": "MODEL",
                    "distinct": 1,
                    "values": [{"value": "m\x1b]0;title\x07", "cases": 1}],
                }
            ],
        }
        lines = render.run_lines({"runId": "r", "status": "COMPLETED", "traceStats": evil})
        assert not any("\x1b" in line or "\x07" in line for line in lines)

    def test_get_shows_that_an_experiment_collects_trace_stats(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        assert run_cli("get", exp) == 0
        assert "trace stats on" not in capsys.readouterr().out
        assert run_cli("update", exp, "--collect-trace-stats") == 0
        capsys.readouterr()
        assert run_cli("get", exp) == 0
        assert "trace stats on" in capsys.readouterr().out


# ------------------------------------------------------------------ against the service model


@pytest.mark.skipif(importlib.util.find_spec("botocore") is None, reason="needs botocore")
class TestModel:
    def _model(self) -> Any:
        # Loaded at run time: botocore is optional, and the type check's environment doesn't have it.
        botocore_session: Any = pytest.importorskip("botocore.session")
        return botocore_session.get_session().get_service_model("cloudwatchomni")

    def test_create_and_update_accept_collect_trace_stats(self) -> None:
        param_validator: Any = pytest.importorskip("botocore.validate").ParamValidator

        model = self._model()
        config = dataset_experiment_config(
            execution_role_arn=ROLE,
            results_log_group="/aws/cloudwatch/r",
            trace_log_groups=None,
            collect_trace_stats=True,
        )
        create = {
            "name": "x",
            "clientToken": "t",
            "target": {
                "serviceName": "s",
                "environment": "e",
                "definition": {
                    "agentCoreRuntime": {
                        "runtimeArn": "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/a-1"
                    }
                },
            },
            **config,
        }
        report = param_validator().validate(
            create, model.operation_model("CreateExperiment").input_shape
        )
        assert not report.has_errors(), report.generate_report()
        update = {"experimentId": "exp-" + "0" * 26, "experimentConfig": config["experimentConfig"]}
        report = param_validator().validate(
            update, model.operation_model("UpdateExperiment").input_shape
        )
        assert not report.has_errors(), report.generate_report()

    def test_runs_carry_the_trace_stats_as_the_service_sends_it(self) -> None:
        model = self._model()
        details = model.operation_model("GetExperimentRun").output_shape.members["run"]
        stats = details.members["traceStats"]
        assert set(stats.members) >= {
            "status",
            "statusReason",
            "casesRead",
            "casesWithSpans",
            "sampled",
            "attributes",
            "metrics",
            "computedAt",
        }
        assert set(stats.members["status"].enum) == {"PENDING", "AVAILABLE", "UNAVAILABLE"}
        listed = model.operation_model("ListExperimentRuns").output_shape
        row = next(iter(listed.members.values())).member
        assert "traceStats" in row.members
        assert "collectTraceStats" in model.shape_for("DatasetExperimentConfig").members


# ------------------------------------------------------------------ after the run ends (SS-B27)


class TestTraceStatsComeAfterTheRun:
    """A run's trace stats start after it ends, so the run printed at its end has none yet."""

    HINT = "trace stats: collected after the run ends, usually within a few minutes"
    PENDING = "trace stats PENDING: collected after the run ends, usually within a few minutes"

    def _start_wait(self, exp: str, *extra: str) -> int:
        return run_cli("start", "--dataset", "agentcore:ds-1@1", "--experiment", exp,
                       "--agent-endpoint", ARN, "--rule", RULE_JSON, "--wait",
                       "--poll-seconds", "0.001", *extra)  # fmt: skip

    def _ops(self, api: FakeExperimentsApi) -> list[str]:
        return [op for op, _ in api.calls]

    def test_start_wait_says_they_are_coming_and_how_to_read_them(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        assert run_cli("update", exp, "--collect-trace-stats") == 0
        capsys.readouterr()
        api.calls.clear()
        assert self._start_wait(exp) == 0
        lines = capsys.readouterr().out.splitlines()
        (run_id,) = (r["runId"] for r in api.list_experiment_runs(experimentId=exp)["items"])
        hints = [ln for ln in lines if ln.startswith("trace stats")]
        assert hints == [f"{self.HINT}; see them with: experiments get {exp} {run_id}"]
        assert lines[-1] == hints[0]

    def test_it_makes_no_call_a_run_without_them_does_not(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # No extra call, so no permission a caller didn't need before.
        plain = make(api, name="plain")
        api.calls.clear()
        assert self._start_wait(plain) == 0
        without = self._ops(api)
        on = make(api, name="on")
        assert run_cli("update", on, "--collect-trace-stats") == 0
        api.calls.clear()
        assert self._start_wait(on) == 0
        assert self._ops(api) == without
        # The calls mainline's start --wait makes (measured on mainline ba38cb6).
        assert without == [
            "GetExperiment", "StartExperimentRun", "GetExperiment", "GetExperimentRun", "GetExperimentRun",
        ]  # fmt: skip

    def test_without_them_nothing_is_said(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        assert self._start_wait(exp) == 0
        assert "trace stats" not in capsys.readouterr().out

    def test_json_output_is_unchanged(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        assert run_cli("update", exp, "--collect-trace-stats") == 0
        capsys.readouterr()
        assert self._start_wait(exp, "--output", "json") == 0
        out = capsys.readouterr().out
        assert "collected after the run ends" not in out
        assert "traceStats" not in json.loads(out)["run"]

    def test_a_run_that_already_has_them_shows_only_its_own(
        self,
        api: FakeExperimentsApi,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        exp = make(api)
        assert run_cli("update", exp, "--collect-trace-stats") == 0
        capsys.readouterr()
        real = api.get_experiment_run

        def with_stats(**kwargs: Any) -> Any:
            got = real(**kwargs)
            got["run"]["traceStats"] = {"status": "PENDING"}
            return got

        monkeypatch.setattr(api, "get_experiment_run", with_stats)
        assert self._start_wait(exp) == 0
        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("trace stats")]
        assert lines == [self.PENDING]

    def test_wait_alone_reads_nothing_more(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # `wait` is as before: the one GetExperiment it always made, and no hint (it isn't told).
        exp = make(api)
        assert run_cli("update", exp, "--collect-trace-stats") == 0
        assert run_cli("start", "--dataset", "agentcore:ds-1@1", "--experiment", exp,
                       "--agent-endpoint", ARN, "--rule", RULE_JSON) == 0  # fmt: skip
        (run_id,) = (r["runId"] for r in api.list_experiment_runs(experimentId=exp)["items"])
        capsys.readouterr()
        api.calls.clear()
        assert run_cli("wait", exp, run_id, "--poll-seconds", "0.001") == 0
        assert self._ops(api).count("GetExperiment") == 1, self._ops(api)
        assert "collected after the run ends" not in capsys.readouterr().out
