# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``experiments run``: flags, output and exit codes.

Nothing here reaches AWS. The Experiments API is the fake, and the cases are scored in-process;
the tests that look at how the command builds its client or its engine patch those seams.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import TYPE_CHECKING, Any

import pytest

from omni_experiments import (
    AgentCoreDatasetSource,
    ApiError,
    BotoExperimentsApi,
    InProcessEngine,
    __version__,
    cli,
)
from omni_experiments.rules import load_rule

from .fake_api import FakeExperimentsApi
from .helpers import ROLE, config_of
from .stubs import StubEvaluator

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

RULE_JSON = json.dumps(
    {"minPassRate": 0.9, "evaluators": [{"evaluatorId": "Builtin.Helpfulness", "minScore": 0.7}]}
)


class _Echo(BaseHTTPRequestHandler):
    reply = "answer"

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        body = json.dumps({"output": self.reply}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def agent_url() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), _Echo)
    threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/invoke"
    server.shutdown()
    server.server_close()


def argv(dataset: Path, url: str, *extra: str, role: bool = True) -> list[str]:
    """``experiments run`` that creates ``pr-gate``, with the execution role unless ``role=False``."""
    return [
        "run", "--dataset", str(dataset), "--agent-endpoint", url, "--service-name", "svc",
        "--environment", "beta", "--rule", RULE_JSON, "--experiment", "pr-gate",
        *(["--execution-role-arn", ROLE] if role else []), *extra,
    ]  # fmt: skip


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> FakeExperimentsApi:
    """No AWS: the Experiments API is the fake, and the cases are scored in-process."""
    fake = FakeExperimentsApi()

    def in_process(args: Any) -> InProcessEngine:
        ids = load_rule(args.rule).evaluator_ids if args.rule else []
        ids += [e for e in (args.evaluators or "").split(",") if e]
        return InProcessEngine(
            StubEvaluator(list(dict.fromkeys(ids))), concurrency=args.concurrency
        )

    monkeypatch.setattr(cli, "_build_api", lambda _args: fake)
    monkeypatch.setattr(cli, "_agentcore_engine", in_process)
    return fake


def test_a_real_run_scores_with_agentcore_by_default(
    dataset_file: Path,
    agent_url: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake_run_experiment(**kwargs: Any) -> Any:
        seen.update(kwargs)
        kwargs["on_start"]()  # the run's checks passed; the cases would run now
        raise cli.UsageError("stop here")

    monkeypatch.setattr(cli, "create_client", lambda _s: FakeExperimentsApi())
    monkeypatch.setattr(cli, "run_experiment", fake_run_experiment)
    args = argv(dataset_file, agent_url, "--evaluation-delay", "5", "--region", "us-east-1")
    assert cli.main(args) == 3
    assert isinstance(seen["engine"], cli.AgentCoreEngine)
    assert "evaluator" not in seen  # there is no other way to score from the CLI
    assert "AgentCore Evaluate 5s after" in capsys.readouterr().err


def test_a_run_refused_before_its_cases_says_nothing_about_running_them(
    dataset_file: Path,
    agent_url: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(**_kwargs: Any) -> Any:
        raise cli.UsageError("CONTROL_RUN_NOT_FOUND: stop here")

    monkeypatch.setattr(cli, "create_client", lambda _s: FakeExperimentsApi())
    monkeypatch.setattr(cli, "run_experiment", refuse)
    assert cli.main(argv(dataset_file, agent_url, "--region", "us-east-1")) == 3
    assert "running the cases" not in capsys.readouterr().err


def test_the_engine_gets_the_delay_and_concurrency_the_flags_set(
    dataset_file: Path, agent_url: str
) -> None:
    # Both reach AgentCore's runner; a flag that silently did nothing would not fail any run.
    args = cli.build_parser().parse_args(
        argv(
            dataset_file,
            agent_url,
            "--region",
            "us-east-1",
            "--evaluation-delay",
            "7",
            "--concurrency",
            "3",
        )
    )
    engine = cli._agentcore_engine(args)
    assert engine._delay == 7
    assert engine._concurrency == 3


def test_the_engine_defaults_are_agentcores_when_the_flags_are_left_out(
    dataset_file: Path, agent_url: str
) -> None:
    args = cli.build_parser().parse_args(argv(dataset_file, agent_url, "--region", "us-east-1"))
    engine = cli._agentcore_engine(args)
    # Left out, the delay is CloudWatch's (local mode has its own, shorter, default).
    assert args.evaluation_delay is None
    assert engine._delay == cli.DEFAULT_EVALUATION_DELAY_SECONDS == 180
    assert engine._concurrency == args.concurrency == 4


def _return(value: Any) -> Callable[[Any], Any]:
    """A stand-in that ignores its argument and returns ``value``."""

    def stand_in(_args: Any) -> Any:
        return value

    return stand_in


def test_the_engine_gets_the_span_timeout_the_flag_sets(dataset_file: Path, agent_url: str) -> None:
    args = cli.build_parser().parse_args(
        argv(dataset_file, agent_url, "--region", "us-east-1", "--span-timeout-seconds", "45.5")
    )
    assert cli._agentcore_engine(args)._span_timeout == 45.5


def test_the_span_timeout_defaults_to_agentcores_own_wait_for_one_session(
    dataset_file: Path, agent_url: str
) -> None:
    args = cli.build_parser().parse_args(argv(dataset_file, agent_url, "--region", "us-east-1"))
    assert cli._agentcore_engine(args)._span_timeout == 300.0


@pytest.mark.parametrize("bad", ["-1", "nan", "inf", "-inf"])
def test_a_span_timeout_that_is_not_a_finite_number_of_seconds_is_refused_before_any_call(
    dataset_file: Path,
    agent_url: str,
    bad: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The real engine factory (the `offline` fixture replaces it); only the API client is a fake.
    fake = FakeExperimentsApi()
    monkeypatch.setattr(cli, "_build_api", _return(fake))
    # "=" so that argparse does not read a leading "-" as the start of another flag.
    args = argv(dataset_file, agent_url, "--region", "us-east-1", f"--span-timeout-seconds={bad}")
    assert cli.main(args) == 3
    assert "span timeout" in capsys.readouterr().err
    assert fake.calls == []


def test_a_span_timeout_of_zero_is_accepted(dataset_file: Path, agent_url: str) -> None:
    args = cli.build_parser().parse_args(
        argv(dataset_file, agent_url, "--region", "us-east-1", "--span-timeout-seconds", "0")
    )
    assert cli._agentcore_engine(args)._span_timeout == 0.0


def test_agentcore_region_defaults_to_the_runtime_arns(
    dataset_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def fake_run_experiment(**kwargs: Any) -> Any:
        seen.update(kwargs)
        raise cli.UsageError("stop here")

    monkeypatch.setattr(cli, "create_client", lambda _s: FakeExperimentsApi())
    monkeypatch.setattr(cli, "run_experiment", fake_run_experiment)
    arn = "arn:aws:bedrock-agentcore:eu-west-1:123456789012:runtime/agent-AbC123"
    args = argv(dataset_file, arn)
    assert cli.main(args) == 3
    assert seen["engine"].region == "eu-west-1"
    assert seen["engine"].event_log_group == "/aws/bedrock-agentcore/runtimes/agent-AbC123-DEFAULT"


def test_an_http_agent_scores_in_the_api_region_or_needs_one(
    dataset_file: Path,
    agent_url: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake_run_experiment(**kwargs: Any) -> Any:
        seen.update(kwargs)
        raise cli.UsageError("stop here")

    monkeypatch.setattr(cli, "create_client", lambda _s: FakeExperimentsApi())
    monkeypatch.setattr(cli, "run_experiment", fake_run_experiment)
    real = argv(dataset_file, agent_url)

    # No ARN to derive from: --region (the API's) is the AgentCore region.
    assert cli.main([*real, "--region", "us-east-2"]) == 3
    assert seen["engine"].region == "us-east-2"
    # --agentcore-region wins over both.
    assert cli.main([*real, "--region", "us-east-2", "--agentcore-region", "eu-west-1"]) == 3
    assert seen["engine"].region == "eu-west-1"
    # No region and no endpoint: the default region.
    assert cli.main(real) == 3
    assert seen["engine"].region == "us-east-1"
    # The CLI's engine reports progress while AgentCore's runner blocks.
    assert seen["engine"]._progress is cli._print_progress
    # An explicit endpoint and no region at all: refuse rather than let AgentCore fall back to
    # us-west-2.
    seen.clear()
    assert cli.main([*real, "--endpoint-url", "https://x.example.com"]) == 3
    assert "needs a region" in capsys.readouterr().err
    assert seen == {}


def test_agentcore_region_must_match_the_runtime_arns(
    dataset_file: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "create_client", lambda _s: FakeExperimentsApi())
    arn = "arn:aws:bedrock-agentcore:eu-west-1:123456789012:runtime/agent-AbC123"
    args = argv(dataset_file, arn, "--agentcore-region", "us-east-1")
    assert cli.main(args) == 3
    assert "differs from the agent ARN's region" in capsys.readouterr().err


def test_runtime_flags_need_an_agentcore_arn(
    dataset_file: Path,
    agent_url: str,
    capsys: pytest.CaptureFixture[str],
    offline: FakeExperimentsApi,
) -> None:
    assert cli.main(argv(dataset_file, agent_url, "--agent-qualifier", "prod")) == 3
    assert "AgentCore Runtime ARN" in capsys.readouterr().err


def test_run_refuses_a_results_log_group_the_experiment_does_not_have(
    dataset_file: Path,
    agent_url: str,
    capsys: pytest.CaptureFixture[str],
    offline: FakeExperimentsApi,
) -> None:
    # The flag was silently ignored for an existing experiment, so the whole run (agent turns,
    # the wait for spans, scoring) happened before the service refused the stored group.
    mine = "/aws/cloudwatch/experiments/mine"
    assert cli.main(argv(dataset_file, agent_url, "--results-log-group", mine)) == 0
    capsys.readouterr()
    calls = len(offline.calls)
    other = "/aws/cloudwatch/experiments/other"
    assert cli.main(argv(dataset_file, agent_url, "--results-log-group", other)) == 3
    err = capsys.readouterr().err
    assert f"writes its results to {mine}, not {other}" in err
    # Only the lookup of the experiment ran: no run was reported.
    assert not any(op == "PutExperimentRunResults" for op, _ in offline.calls[calls:])


def test_run_without_the_flag_keeps_an_experiments_own_group(
    dataset_file: Path, agent_url: str, offline: FakeExperimentsApi
) -> None:
    mine = "/aws/cloudwatch/experiments/mine"
    assert cli.main(argv(dataset_file, agent_url, "--results-log-group", mine)) == 0
    assert cli.main(argv(dataset_file, agent_url, "--run-id", "again")) == 0
    creates = [req for op, req in offline.calls if op == "CreateExperiment"]
    assert len(creates) == 1
    assert config_of(creates[0])["resultsLogGroup"] == mine


def test_run_creates_with_the_default_group_when_the_flag_is_left_out(
    dataset_file: Path, agent_url: str, offline: FakeExperimentsApi
) -> None:
    assert cli.main(argv(dataset_file, agent_url)) == 0
    (made,) = (req for op, req in offline.calls if op == "CreateExperiment")
    assert config_of(made)["resultsLogGroup"] == "/aws/cloudwatch/experiments/results"


def test_run_creates_with_trace_stats_when_the_flag_is_given(
    dataset_file: Path, agent_url: str, offline: FakeExperimentsApi
) -> None:
    assert cli.main(argv(dataset_file, agent_url, "--collect-trace-stats")) == 0
    (made,) = (req for op, req in offline.calls if op == "CreateExperiment")
    assert config_of(made)["collectTraceStats"] is True


def test_run_with_the_flag_says_trace_stats_come_after_it(
    dataset_file: Path,
    agent_url: str,
    offline: FakeExperimentsApi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # SS-B27: the run is reported, so its trace stats start now; say so, and how to read them.
    assert cli.main(argv(dataset_file, agent_url, "--collect-trace-stats")) == 0
    lines = capsys.readouterr().out.splitlines()
    (run,) = (req for op, req in offline.calls if op == "CompleteExperimentRun")
    assert lines[-1] == (
        "trace stats: collected after the run ends, usually within a few minutes; "
        f"see them with: experiments get {run['experimentId']} {run['runId']}"
    )
    assert cli.main(argv(dataset_file, agent_url, "--run-id", "plain")) == 0
    assert "trace stats" not in capsys.readouterr().out  # without the flag: nothing said
    assert (
        cli.main(
            argv(
                dataset_file,
                agent_url,
                "--run-id",
                "j",
                "--collect-trace-stats",
                "--output",
                "json",
            )
        )
        == 0
    )
    assert "collected after the run ends" not in capsys.readouterr().out  # JSON is unchanged


def test_run_with_the_flag_refuses_an_experiment_without_trace_stats(
    dataset_file: Path,
    agent_url: str,
    offline: FakeExperimentsApi,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(argv(dataset_file, agent_url)) == 0
    capsys.readouterr()
    assert (
        cli.main(argv(dataset_file, agent_url, "--run-id", "again", "--collect-trace-stats")) == 3
    )
    assert "--collect-trace-stats" in capsys.readouterr().err
    assert sum(op == "CompleteExperimentRun" for op, _ in offline.calls) == 1  # only the first ran


def test_an_agentcore_dataset_that_cannot_be_read_is_exit_3_not_a_traceback(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    offline: FakeExperimentsApi,
) -> None:
    # A record with neither `turns` nor `input`: AgentCore's own parser refuses it, and its
    # ValueError used to leave the process with a traceback and exit 1.
    flat = tmp_path / "flat.jsonl"
    flat.write_text(json.dumps({"scenario_id": "s-1", "expected_output": "yo"}) + "\n")
    evaluation: Any = importlib.import_module("bedrock_agentcore.evaluation")
    provider = evaluation.FileDatasetProvider(str(flat))

    def from_reference(_reference: str, region: str | None = None) -> AgentCoreDatasetSource:
        return AgentCoreDatasetSource("ds-1", "1", provider=provider)

    monkeypatch.setattr(AgentCoreDatasetSource, "from_reference", staticmethod(from_reference))
    arn = "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/agent-AbC123"
    args = argv(flat, arn)
    args[args.index("--dataset") + 1] = "agentcore:ds-1@1"
    assert cli.main(args) == 3
    err = capsys.readouterr().err
    assert "Traceback" not in err
    # The CLI's usual notice comes first; the failure is the one `error:` line after it.
    errors = [line for line in err.splitlines() if line.startswith("error:")]
    assert len(errors) == 1
    assert errors[0].startswith(
        "error: AgentCore dataset 'ds-1@1' couldn't be loaded: ValueError: "
    )
    assert "Scenario 's-1'" in errors[0]
    assert err.splitlines()[-1] == errors[0]
    assert offline.calls == []  # nothing was created, started or reported


def test_a_run_builds_the_client_from_the_flags(
    dataset_file: Path, agent_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[cli.ClientSettings] = []

    def fake_create_client(settings: cli.ClientSettings) -> BotoExperimentsApi:
        seen.append(settings)
        # The fake API stands behind the adapter's protocol; no network is involved.
        return FakeExperimentsApi()  # type: ignore[return-value]

    def stop_here(**_kwargs: Any) -> Any:
        raise cli.UsageError("stop here")

    monkeypatch.setattr(cli, "create_client", fake_create_client)
    monkeypatch.setattr(cli, "run_experiment", stop_here)
    args = argv(dataset_file, agent_url)
    args += [
        "--endpoint-url", "https://x.example.com", "--region", "us-east-1",
        "--profile", "gamma", "--api-service", "svc", "--api-model-dir", "/models",
    ]  # fmt: skip

    assert cli.main(args) == 3
    assert seen == [
        cli.ClientSettings(
            endpoint_url="https://x.example.com",
            region="us-east-1",
            profile="gamma",
            service="svc",
            model_dir="/models",
        )
    ]


def test_a_failure_that_leaves_a_run_prints_what_became_of_it(
    dataset_file: Path,
    agent_url: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    offline: FakeExperimentsApi,
) -> None:
    class RefusesComplete(FakeExperimentsApi):
        def complete_experiment_run(self, **kwargs: Any) -> dict[str, Any]:
            raise ApiError("ValidationException", "refused")

    monkeypatch.setattr(cli, "_build_api", lambda _args: RefusesComplete())
    assert cli.main(argv(dataset_file, agent_url)) == 3
    err = capsys.readouterr().err
    assert "error: ValidationException: refused" in err
    assert "note: run " in err and "was stopped (DID_NOT_FINISH)" in err


def test_a_passing_run_prints_the_verdict_first_and_exits_zero(
    dataset_file: Path,
    agent_url: str,
    capsys: pytest.CaptureFixture[str],
    offline: FakeExperimentsApi,
) -> None:
    assert cli.main(argv(dataset_file, agent_url)) == 0
    out, err = capsys.readouterr()
    assert out.splitlines()[0].startswith("PASSED")
    assert "scored with AgentCore Evaluate" in err


def test_a_failing_run_exits_one_and_lists_the_cases(
    dataset_file: Path,
    agent_url: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    offline: FakeExperimentsApi,
) -> None:
    monkeypatch.setattr(_Echo, "reply", "no match here")
    assert cli.main(argv(dataset_file, agent_url)) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("FAILED: pass rate 0% (required 90%)")
    assert any("refund-01: FAILED" in line for line in lines)


def test_json_output_has_the_run_result(
    dataset_file: Path,
    agent_url: str,
    capsys: pytest.CaptureFixture[str],
    offline: FakeExperimentsApi,
) -> None:
    assert cli.main(argv(dataset_file, agent_url, "--output", "json", "--run-id", "build-7")) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["run_id"], result["verdict"], result["exit_code"]) == ("build-7", "PASSED", 0)


def test_bad_input_is_exit_three_with_a_message_on_stderr(
    tmp_path: Path,
    agent_url: str,
    capsys: pytest.CaptureFixture[str],
    offline: FakeExperimentsApi,
) -> None:
    missing = tmp_path / "missing.jsonl"
    assert cli.main(argv(missing, agent_url)) == 3
    assert "does not exist" in capsys.readouterr().err


def test_key_value_flags_must_have_an_equals_sign(
    dataset_file: Path,
    agent_url: str,
    capsys: pytest.CaptureFixture[str],
    offline: FakeExperimentsApi,
) -> None:
    assert cli.main(argv(dataset_file, agent_url, "--metadata", "no-equals")) == 3
    assert "key=value" in capsys.readouterr().err


def test_control_flag_reaches_the_run(
    dataset_file: Path, agent_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def fake_run_experiment(**kwargs: Any) -> Any:
        seen.update(kwargs)
        raise cli.UsageError("stop here")

    monkeypatch.setattr(cli, "create_client", lambda _s: FakeExperimentsApi())
    monkeypatch.setattr(cli, "run_experiment", fake_run_experiment)
    assert cli.main(argv(dataset_file, agent_url, "--control", "latest-passed")) == 3
    assert seen["control"] == "latest-passed"


def test_a_run_needs_a_rule_or_evaluators(
    dataset_file: Path,
    agent_url: str,
    capsys: pytest.CaptureFixture[str],
    offline: FakeExperimentsApi,
) -> None:
    args = [
        "run", "--dataset", str(dataset_file), "--agent-endpoint", agent_url, "--service-name", "s",
        "--environment", "e",
    ]  # fmt: skip
    assert cli.main(args) == 3
    assert "--rule or --evaluators" in capsys.readouterr().err


class TestProfile:
    """``--profile`` is the caller's AWS profile for everything, not only the Experiments API.

    AgentCore's library builds its own boto3 clients (dataset, runner, span query, Evaluate)
    from the default credential chain, so the profile has to be the process's for the run.
    Before this, a named profile reached only the Experiments client and the AgentCore calls
    failed with NoCredentialsError unless AWS_PROFILE happened to be set too.
    """

    @staticmethod
    def _watch(
        monkeypatch: pytest.MonkeyPatch, outcome: Exception | None = None
    ) -> list[str | None]:
        seen: list[str | None] = []

        def fake_run_experiment(**_kwargs: Any) -> Any:
            seen.append(os.environ.get("AWS_PROFILE"))
            if outcome is not None:
                raise outcome
            raise cli.UsageError("stop here")

        monkeypatch.setattr(cli, "create_client", lambda _s: FakeExperimentsApi())
        monkeypatch.setattr(cli, "run_experiment", fake_run_experiment)
        return seen

    def test_the_profile_is_the_processs_while_the_run_goes(
        self, dataset_file: Path, agent_url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("AWS_PROFILE", raising=False)
        seen = self._watch(monkeypatch)
        args = argv(dataset_file, agent_url)
        assert cli.main([*args, "--region", "us-east-1", "--profile", "gamma"]) == 3
        assert seen == ["gamma"]

    def test_the_previous_profile_comes_back_afterwards(
        self, dataset_file: Path, agent_url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AWS_PROFILE", "mine")
        seen = self._watch(monkeypatch)
        args = argv(dataset_file, agent_url)
        cli.main([*args, "--region", "us-east-1", "--profile", "gamma"])
        assert seen == ["gamma"]
        assert os.environ["AWS_PROFILE"] == "mine"

    def test_an_empty_profile_is_not_set_and_leaves_the_environment_alone(
        self, dataset_file: Path, agent_url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AWS_PROFILE", "mine")
        seen = self._watch(monkeypatch)
        args = argv(dataset_file, agent_url)
        cli.main([*args, "--region", "us-east-1", "--profile", ""])
        assert seen == ["mine"]  # not blanked: an empty AWS_PROFILE would hide the real one
        assert os.environ["AWS_PROFILE"] == "mine"

    def test_no_profile_is_set_when_none_was_given_and_none_leaks_after_an_error(
        self, dataset_file: Path, agent_url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("AWS_PROFILE", raising=False)
        seen = self._watch(monkeypatch, RuntimeError("boom"))
        args = argv(dataset_file, agent_url)
        with pytest.raises(RuntimeError):
            cli.main([*args, "--region", "us-east-1", "--profile", "gamma"])
        assert seen == ["gamma"]
        assert "AWS_PROFILE" not in os.environ  # restored even though the run raised
        with pytest.raises(RuntimeError):
            cli.main([*args, "--region", "us-east-1"])
        assert seen == ["gamma", None]  # a run without --profile does not inherit the old one


class TestExecutionRoleFlag:
    def test_run_sends_the_role_when_given_and_shows_it(
        self,
        dataset_file: Path,
        agent_url: str,
        capsys: pytest.CaptureFixture[str],
        offline: FakeExperimentsApi,
    ) -> None:
        assert (
            cli.main(argv(dataset_file, agent_url, "--execution-role-arn", ROLE, role=False)) == 0
        )
        (made,) = (req for op, req in offline.calls if op == "CreateExperiment")
        assert made["experimentType"] == "DATASET"
        assert config_of(made)["executionRoleArn"] == ROLE
        capsys.readouterr()
        assert cli.main(["get", "pr-gate"]) == 0
        assert f"execution role {ROLE}" in capsys.readouterr().out

    def test_creating_without_the_flag_is_exit_three_and_creates_nothing(
        self,
        dataset_file: Path,
        agent_url: str,
        capsys: pytest.CaptureFixture[str],
        offline: FakeExperimentsApi,
    ) -> None:
        assert cli.main(argv(dataset_file, agent_url, role=False)) == 3
        err = capsys.readouterr().err
        assert "needs an execution role: pass --execution-role-arn" in err
        assert not any(op == "CreateExperiment" for op, _ in offline.calls)

    def test_a_later_run_of_an_existing_experiment_needs_no_flag(
        self, dataset_file: Path, agent_url: str, offline: FakeExperimentsApi
    ) -> None:
        assert cli.main(argv(dataset_file, agent_url, "--run-id", "a")) == 0
        assert cli.main(argv(dataset_file, agent_url, "--run-id", "b", role=False)) == 0
        assert len([1 for op, _ in offline.calls if op == "CreateExperiment"]) == 1

    def test_run_refuses_a_value_that_is_not_a_role_arn_before_any_call(
        self,
        dataset_file: Path,
        agent_url: str,
        capsys: pytest.CaptureFixture[str],
        offline: FakeExperimentsApi,
    ) -> None:
        assert cli.main(argv(dataset_file, agent_url, "--execution-role-arn", "my-role")) == 3
        assert "not an IAM role ARN" in capsys.readouterr().err
        assert offline.calls == []


class TestTurnTimeoutFlag:
    """``--turn-timeout-seconds``: how long one turn may take, for either kind of agent."""

    ARN = "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/agent-AbC123"

    @staticmethod
    def _capture(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        seen: dict[str, Any] = {}

        def stop_here(**kwargs: Any) -> Any:
            seen.update(kwargs)
            raise cli.UsageError("stop here")

        monkeypatch.setattr(cli, "create_client", lambda _s: FakeExperimentsApi())
        monkeypatch.setattr(cli, "run_experiment", stop_here)
        return seen

    def test_a_runtime_agent_gets_it_on_the_invoker_the_cli_builds(
        self, dataset_file: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen = self._capture(monkeypatch)
        args = argv(dataset_file, self.ARN, "--turn-timeout-seconds", "42")
        assert cli.main(args) == 3  # the stand-in run_experiment stops it
        invoker = seen["agent_invoker"]
        assert invoker._client.meta.config.read_timeout == 42
        # The invoker already has it, so run_experiment is not asked to apply it a second time
        # (it would refuse an invoker it did not build).
        assert seen["turn_timeout_seconds"] is None

    def test_a_runtime_agent_keeps_300_seconds_without_the_flag(
        self, dataset_file: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen = self._capture(monkeypatch)
        assert cli.main(argv(dataset_file, self.ARN)) == 3
        assert seen["agent_invoker"]._client.meta.config.read_timeout == 300

    def test_an_http_agent_gets_it_through_run_experiment(
        self, dataset_file: Path, agent_url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen = self._capture(monkeypatch)
        # An HTTP URL has no ARN to take a region from, so AgentCore scoring is given one.
        args = argv(
            dataset_file, agent_url, "--region", "us-east-1", "--turn-timeout-seconds", "8.5"
        )
        assert cli.main(args) == 3
        assert seen["agent_invoker"] is None  # run_experiment builds the HTTP invoker
        assert seen["turn_timeout_seconds"] == 8.5

    def test_an_http_agent_gets_nothing_without_the_flag(
        self, dataset_file: Path, agent_url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen = self._capture(monkeypatch)
        assert cli.main(argv(dataset_file, agent_url, "--region", "us-east-1")) == 3
        assert seen["turn_timeout_seconds"] is None

    @pytest.mark.parametrize("bad", ["0", "-5", "nan", "inf", "-inf"])
    def test_a_value_that_is_not_a_positive_finite_number_is_refused_before_any_call(
        self,
        dataset_file: Path,
        agent_url: str,
        bad: str,
        capsys: pytest.CaptureFixture[str],
        offline: FakeExperimentsApi,
    ) -> None:
        # "=" so that argparse does not read a leading "-" as the start of another flag.
        args = argv(
            dataset_file, agent_url, "--region", "us-east-1", f"--turn-timeout-seconds={bad}"
        )
        assert cli.main(args) == 3
        assert "turn timeout" in capsys.readouterr().err
        assert offline.calls == []

    def test_text_is_an_argument_error_with_the_same_exit_code(
        self, dataset_file: Path, agent_url: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit) as stopped:
            cli.main(argv(dataset_file, agent_url, "--turn-timeout-seconds", "fast"))
        assert stopped.value.code == 3
        assert "invalid float value" in capsys.readouterr().err

    def test_a_runtime_flag_error_still_comes_before_the_progress_line(
        self,
        dataset_file: Path,
        agent_url: str,
        capsys: pytest.CaptureFixture[str],
        offline: FakeExperimentsApi,
    ) -> None:
        # --agent-qualifier needs a Runtime ARN. That is checked before anything is printed.
        assert cli.main(argv(dataset_file, agent_url, "--agent-qualifier", "prod")) == 3
        err = capsys.readouterr().err
        assert "AgentCore Runtime ARN" in err and "scoring with AgentCore" not in err


class TestApiEnvironment:
    """OMNI_EXPERIMENTS_* stand in for the API flags; a flag on the command line wins."""

    @staticmethod
    def _settings(monkeypatch: pytest.MonkeyPatch, *argv: str) -> cli.ClientSettings:
        seen: list[cli.ClientSettings] = []

        def fake_create_client(settings: cli.ClientSettings) -> Any:
            seen.append(settings)
            raise cli.UsageError("stop here")

        monkeypatch.setattr(cli, "create_client", fake_create_client)
        assert cli.main(["list", *argv]) == 3
        return seen[0]

    def test_nothing_set_calls_the_default_region(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = self._settings(monkeypatch)
        assert settings.region == "us-east-1"
        assert settings.endpoint_url is None
        assert settings.model_dir is None

    def test_the_environment_fills_what_the_flags_leave_out(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OMNI_EXPERIMENTS_ENDPOINT_URL", "https://x.example.com")
        monkeypatch.setenv("OMNI_EXPERIMENTS_REGION", "us-west-2")
        monkeypatch.setenv("OMNI_EXPERIMENTS_MODEL_DIR", "/models")
        settings = self._settings(monkeypatch)
        assert settings.endpoint_url == "https://x.example.com"
        assert settings.region == "us-west-2"
        assert settings.model_dir == "/models"

    def test_flags_win_over_the_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OMNI_EXPERIMENTS_REGION", "us-west-2")
        settings = self._settings(monkeypatch, "--region", "eu-west-1")
        assert settings.region == "eu-west-1"

    def test_aws_region_does_not_move_the_default_region(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # AWS_REGION is often set for another service; the API's region needs saying explicitly.
        monkeypatch.setenv("AWS_REGION", "us-west-2")
        assert self._settings(monkeypatch).region == "us-east-1"

    def test_an_endpoint_alone_is_called_without_a_region(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = self._settings(monkeypatch, "--endpoint-url", "https://x.example.com")
        assert (settings.region, settings.endpoint_url) == (None, "https://x.example.com")


def test_agentcore_log_lines_are_one_line_without_a_traceback() -> None:
    import logging

    try:
        raise RuntimeError("ThrottlingException: Request rate exceeded\nmore detail")
    except RuntimeError:
        record = logging.LogRecord(
            "bedrock_agentcore.evaluation", logging.ERROR, __file__, 1,
            "Scenario capital-fr collect+evaluate failed: %s", ("ThrottlingException",),
            sys.exc_info(),
        )  # fmt: skip
    assert cli._OneLine().format(record) == (
        "[agentcore] Scenario capital-fr collect+evaluate failed: ThrottlingException"
    )


def test_run_sends_its_description_on_the_run_block(
    dataset_file: Path, agent_url: str, offline: FakeExperimentsApi
) -> None:
    assert cli.main(argv(dataset_file, agent_url, "--description", "prompt A: shorter")) == 0
    first = next(req for op, req in offline.calls if op == "PutExperimentRunResults")
    assert first["run"]["description"] == "prompt A: shorter"


def test_run_with_an_invalid_description_is_exit_three_before_any_call(
    dataset_file: Path,
    agent_url: str,
    capsys: pytest.CaptureFixture[str],
    offline: FakeExperimentsApi,
) -> None:
    assert cli.main(argv(dataset_file, agent_url, "--description", "a\nb")) == 3
    assert "control character" in capsys.readouterr().err
    assert offline.calls == []


def test_version_prints_the_package_version_and_exits_0(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"experiments {__version__}"
