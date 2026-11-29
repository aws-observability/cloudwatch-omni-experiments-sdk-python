# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local mode: runs kept in the workspace's .omni folder, verdicts computed by the SDK."""

from __future__ import annotations

import json
import shutil
import threading
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import TYPE_CHECKING, Any, ClassVar

import pytest

from omni_experiments import cli, render
from omni_experiments.errors import UsageError
from omni_experiments.local import (
    LocalExperimentsApi,
    LocalModeUnsupportedError,
    inside_workspace,
    workspace_root,
)
from omni_experiments.runner import InProcessEngine, run_experiment
from omni_experiments.types import EvaluatorResult

from .helpers import ScriptedInvoker

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from omni_experiments.types import AgentOutput, Case

CASES = [
    {"case_id": "capital", "input": "capital of France?", "expected_response": "Paris"},
    {"case_id": "math", "input": "math: 2+2?", "expected_response": "4"},
    {"case_id": "planet", "input": "red planet?", "expected_response": "Mars"},
]
ANSWERS = {"capital": "Paris", "math": "4", "planet": "Mars"}
RULE: dict[str, Any] = {
    "caseCriteria": [{"evaluator": {"evaluatorId": "correctness", "threshold": {"minScore": 0.5}}}],
    "gates": [{"metric": {"passRate": {}}, "bound": {"min": 0.9}}],
}
EVALUATOR_FILE = """
from omni_experiments.types import EvaluatorResult

class Correctness:
    evaluator_id = "correctness"

    def score(self, case, outputs):
        want = case.turns[-1].expected_response
        ok = want is not None and want in outputs[-1].output_text
        return [EvaluatorResult("correctness", score=1.0 if ok else 0.0)]

class Broken:
    def score(self, case, outputs):
        raise RuntimeError("boom")
"""


class Correctness:
    def score(self, case: Case, outputs: list[AgentOutput]) -> list[EvaluatorResult]:
        want = case.turns[-1].expected_response
        ok = want is not None and want in outputs[-1].output_text
        return [EvaluatorResult("correctness", score=1.0 if ok else 0.0)]


def _answer(broken: set[str]) -> Any:
    def answer(text: str) -> str:
        key = next(k for k in ANSWERS if k in text)
        return "no idea" if key in broken else ANSWERS[key]

    return answer


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    (tmp_path / ".omni").mkdir()
    (tmp_path / "cases.jsonl").write_text("\n".join(json.dumps(c) for c in CASES) + "\n")
    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "exact.py").write_text(EVALUATOR_FILE)
    (tmp_path / "rule.json").write_text(json.dumps(RULE))
    return tmp_path


def _run(api: LocalExperimentsApi, root: Path, broken: set[str], **kwargs: Any) -> Any:
    return run_experiment(
        dataset=str(root / "cases.jsonl"),
        agent_endpoint="http://localhost:9/agent",
        service_name="local",
        environment="local",
        api=api,
        engine=InProcessEngine(Correctness()),
        agent_invoker=ScriptedInvoker(_answer(broken)),
        rule=kwargs.pop("rule", RULE),
        experiment="refund-agent",
        batch_size=1,
        **kwargs,
    )


# ----------------------------------------------------------------- the workspace


def test_the_workspace_root_is_the_current_directory_and_needs_omni(tmp_path: Path) -> None:
    with pytest.raises(UsageError, match=r"no \.omni folder"):
        workspace_root(tmp_path)
    (tmp_path / ".omni").mkdir()
    assert workspace_root(tmp_path) == tmp_path.resolve()
    # No search up the tree: a subfolder isn't the workspace root.
    (tmp_path / "sub").mkdir()
    with pytest.raises(UsageError):
        workspace_root(tmp_path / "sub")


def test_paths_outside_the_workspace_are_refused(workspace: Path) -> None:
    root = workspace.resolve()
    assert inside_workspace(root, "cases.jsonl") == root / "cases.jsonl"
    for outside in ("../x.jsonl", "/etc/passwd"):
        with pytest.raises(UsageError, match="outside the workspace root"):
            inside_workspace(root, outside)


# ------------------------------------------------------------------- the run


def test_a_local_run_writes_the_omni_contract_and_computes_the_verdict(workspace: Path) -> None:
    api = LocalExperimentsApi(workspace, context={"dataset": {"path": "x"}})
    result = _run(api, workspace, broken={"planet"}, run_id="r1")
    assert (result.verdict, result.verdict_reason_code) == ("FAILED", "PASS_RATE_BELOW_MIN")
    assert result.verdict_reason == "pass rate 67% (required 90%)"
    assert result.exit_code == 1
    assert [c.case_id for c in result.failed_cases] == ["planet"]

    exp_dir = workspace / ".omni" / "experiments" / result.experiment_id
    experiment = json.loads((exp_dir / "experiment.json").read_text())
    assert experiment["schemaVersion"] == 1
    assert experiment["name"] == "refund-agent"
    assert "executionRoleArn" not in experiment["experimentConfig"]["dataset"]
    run = json.loads((exp_dir / "runs" / "r1" / "run.json").read_text())
    assert run["schemaVersion"] == 1
    assert (run["source"], run["status"], run["verdict"]) == ("LOCAL", "COMPLETED", "FAILED")
    assert run["local"]["workspaceRoot"] == str(workspace.resolve())
    assert run["local"]["dataset"] == {"path": "x"}
    assert run["summary"]["passRate"] == pytest.approx(2 / 3)
    lines = [
        json.loads(line)
        for line in (exp_dir / "runs" / "r1" / "cases.jsonl").read_text().splitlines()
    ]
    assert sorted(c["caseId"] for c in lines) == ["capital", "math", "planet"]
    planet = next(c for c in lines if c["caseId"] == "planet")
    assert planet["status"] == "FAILED"
    assert planet["evaluators"][0]["passed"] is False
    assert len(planet["turns"][0]["traceId"]) == 32
    # The local file holds what the service keeps, stamped with its write time.
    assert "ordinal" not in planet and "expectedResponse" not in planet["turns"][0]
    assert "aggregation" not in planet["evaluators"][0]
    assert planet["completedAt"]


def test_the_control_is_the_latest_local_run_that_passed(workspace: Path) -> None:
    api = LocalExperimentsApi(workspace)
    paired: dict[str, Any] = {
        "caseCriteria": RULE["caseCriteria"],
        "gates": [
            {"metric": {"passRate": {}}, "bound": {"min": 0.5}},
            {"metric": {"regressedCases": {}}, "bound": {"max": 0}},
        ],
    }
    base = _run(
        api, workspace, broken=set(), run_id="base", rule=paired | {"gates": paired["gates"][:1]}
    )
    assert base.verdict == "PASSED"
    regressed = _run(
        api, workspace, broken={"math"}, run_id="pr", rule=paired, control="latest-passed"
    )
    assert (regressed.verdict, regressed.verdict_reason) == (
        "FAILED",
        "regressed cases 1 (maximum 0)",
    )
    stored = api.get_experiment_run(experimentId=regressed.experiment_id, runId="pr")["run"]
    assert stored["controlRunId"] == regressed.control_run_id == "base"
    assert stored["controlPassRate"] == 1.0  # the control's pass rate, under this run's rule
    rows = api.list_experiment_runs(experimentId=regressed.experiment_id)["items"]
    assert next(r for r in rows if r["runId"] == "pr")["controlPassRate"] == 1.0
    # Comparing with a control adds no gate: no implicit unpairedCaseRate check.
    assert [c["metric"] for c in stored["checks"]] == [
        {"notScoredRate": {}},
        {"passRate": {}},
        {"regressedCases": {}},
    ]


def test_no_earlier_passed_run_is_refused_before_any_case_runs(workspace: Path) -> None:
    from omni_experiments.errors import UsageError

    api = LocalExperimentsApi(workspace)
    gates: dict[str, Any] = {
        "caseCriteria": RULE["caseCriteria"],
        "gates": [{"metric": {"fixedCases": {}}, "bound": {"min": 0}}],
    }
    with pytest.raises(UsageError, match="CONTROL_RUN_NOT_FOUND"):
        _run(api, workspace, broken=set(), run_id="x", rule=gates, control="latest-passed")
    assert api.list_experiments()["items"] == []  # refused before the experiment was created


def test_a_run_stopped_after_its_first_case_did_not_finish(workspace: Path) -> None:
    api = LocalExperimentsApi(workspace)
    stop = threading.Event()

    def answer_then_stop(text: str) -> str:
        stop.set()
        return _answer(set())(text)

    result = run_experiment(
        dataset=str(workspace / "cases.jsonl"),
        agent_endpoint="http://localhost:9/agent",
        service_name="local",
        environment="local",
        api=api,
        engine=InProcessEngine(Correctness(), concurrency=1, grace_seconds=5),
        agent_invoker=ScriptedInvoker(answer_then_stop),
        rule=RULE,
        batch_size=1,
        run_id="stopped",
        stop_event=stop,
    )
    assert (result.status, result.exit_code) == ("DID_NOT_FINISH", 2)
    run = api.get_experiment_run(experimentId=result.experiment_id, runId="stopped")["run"]
    assert (run["statusReason"], run["verdict"]) == ("STOPPED", "DID_NOT_FINISH")
    assert run["summary"]["notRun"] == 2


def test_hosted_runs_need_the_service(workspace: Path) -> None:
    with pytest.raises(LocalModeUnsupportedError):
        LocalExperimentsApi(workspace).start_experiment_run(experimentId="exp-X")


def test_get_list_and_delete_read_the_files(workspace: Path) -> None:
    api = LocalExperimentsApi(workspace)
    result = _run(api, workspace, broken=set(), run_id="r1")
    listed = api.list_experiments()["items"]
    assert [e["experimentId"] for e in listed] == [result.experiment_id]
    assert listed[0]["latestRun"]["verdict"] == "PASSED"
    assert [
        r["runId"] for r in api.list_experiment_runs(experimentId=result.experiment_id)["items"]
    ] == ["r1"]
    api.delete_experiment_run(experimentId=result.experiment_id, runId="r1")
    assert api.list_experiment_runs(experimentId=result.experiment_id)["items"] == []


# --------------------------------------------------------------------- the CLI


class _Agent(BaseHTTPRequestHandler):
    broken: ClassVar[set[str]] = set()

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        out = json.dumps({"result": _answer(self.broken)(body["prompt"])}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def agent() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), _Agent)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/invoke"
    server.shutdown()
    _Agent.broken = set()


@pytest.fixture
def no_service(monkeypatch: pytest.MonkeyPatch) -> None:
    """Local mode never builds a client for the Experiments service."""

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("local mode called the Experiments service")

    monkeypatch.setattr(cli, "create_client", refuse)


def _cli(workspace: Path, monkeypatch: pytest.MonkeyPatch, *args: str) -> int:
    monkeypatch.chdir(workspace)
    return cli.main(list(args))


@pytest.mark.usefixtures("no_service")
def test_cli_local_run_end_to_end(
    workspace: Path, agent: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    common = (
        "run",
        "--local",
        "--dataset",
        "cases.jsonl",
        "--agent-endpoint",
        agent,
        "--evaluator",
        "evals/exact.py:Correctness",
        "--rule",
        "rule.json",
        "--experiment",
        "e",
    )
    assert _cli(workspace, monkeypatch, *common, "--run-id", "good") == 0
    assert "PASSED: all checks passed (local)" in capsys.readouterr().out

    _Agent.broken = {"planet"}
    code = _cli(workspace, monkeypatch, *common, "--run-id", "bad", "--junit", "out/junit.xml")
    out = capsys.readouterr()
    assert code == 1
    assert "FAILED: pass rate 67% (required 90%) (local)" in out.out
    assert "3/3 cases done" in out.err
    suite = ET.parse(workspace / "out" / "junit.xml").getroot()  # noqa: S314 - the test's own output
    assert (suite.get("tests"), suite.get("failures")) == ("3", "1")
    assert [t.get("name") for t in suite.iter("testcase") if t.find("failure") is not None] == [
        "planet"
    ]

    run = json.loads(next((workspace / ".omni").rglob("bad/run.json")).read_text())
    assert run["local"]["evaluators"][0]["path"] == str(
        (workspace / "evals" / "exact.py").resolve()
    )
    assert run["local"]["rule"]["contentHash"].startswith("sha256:")

    assert _cli(workspace, monkeypatch, "list", "--local") == 0
    assert "e " in capsys.readouterr().out


@pytest.mark.usefixtures("no_service")
def test_the_mode_can_come_from_the_environment(
    workspace: Path, agent: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OMNI_EXPERIMENTS_MODE", "local")
    assert (
        _cli(
            workspace,
            monkeypatch,
            "run",
            "--dataset",
            "cases.jsonl",
            "--agent-endpoint",
            agent,
            "--evaluator",
            "evals/exact.py:Correctness",
        )
        == 0
    )


@pytest.mark.usefixtures("no_service")
@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("--evaluator", "evals/exact.py:Nope"), "no Nope in"),
        (("--evaluator", "../x.py:A"), "outside the workspace root"),
        (("--evaluator", "evals/exact.py"), "a code evaluator is path/to/file.py:Class"),
        (
            (
                "--evaluator",
                "evals/exact.py:Correctness",
                "--execution-role-arn",
                "arn:aws:iam::111122223333:role/r",
            ),
            "need the Experiments service",
        ),
        (
            ("--evaluator", "evals/exact.py:Broken", "--rule", "rule.json"),
            "which no --evaluator provides",
        ),
    ],
)
def test_cli_local_refuses_before_the_run(
    workspace: Path,
    agent: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: tuple[str, ...],
    message: str,
) -> None:
    code = _cli(
        workspace,
        monkeypatch,
        "run",
        "--local",
        "--dataset",
        "cases.jsonl",
        "--agent-endpoint",
        agent,
        *args,
    )
    assert code == 3
    assert message in capsys.readouterr().err
    assert not (workspace / ".omni" / "experiments").exists()


@pytest.mark.usefixtures("no_service")
def test_cli_local_refuses_an_agent_that_is_not_running(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _cli(
        workspace,
        monkeypatch,
        "run",
        "--local",
        "--dataset",
        "cases.jsonl",
        "--agent-endpoint",
        "http://127.0.0.1:1/x",
        "--evaluator",
        "evals/exact.py:Correctness",
    )
    assert code == 3
    assert "isn't reachable" in capsys.readouterr().err


@pytest.mark.usefixtures("no_service")
def test_a_failing_code_evaluator_is_a_scoring_error_not_a_crash(
    workspace: Path, agent: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rule: dict[str, Any] = {
        "caseCriteria": [{"evaluator": {"evaluatorId": "Broken", "threshold": {"minScore": 0.5}}}],
        "gates": [{"metric": {"passRate": {}}, "bound": {"min": 0.5}}],
    }
    (workspace / "broken.json").write_text(json.dumps(rule))
    code = _cli(
        workspace,
        monkeypatch,
        "run",
        "--local",
        "--dataset",
        "cases.jsonl",
        "--agent-endpoint",
        agent,
        "--evaluator",
        "evals/exact.py:Broken",
        "--rule",
        "broken.json",
    )
    assert code == 1
    assert "NOT_SCORED (SCORING_ERROR)" in capsys.readouterr().out


def test_local_only_flags_need_local(capsys: pytest.CaptureFixture[str]) -> None:
    args = [
        "run",
        "--dataset",
        "x",
        "--agent-endpoint",
        "y",
        "--service-name",
        "s",
        "--environment",
        "e",
    ]
    assert cli.main([*args, "--evaluator", "a.py:B"]) == 3
    assert "go with --local" in capsys.readouterr().err
    # Without --local the service's run still needs its service name and environment.
    assert cli.main(["run", "--dataset", "x", "--agent-endpoint", "y"]) == 3
    assert "--service-name and --environment are required" in capsys.readouterr().err


# --------------------------------------------------------------------- render


def test_checks_show_counts_and_control_deltas() -> None:
    assert (
        render.check_line(
            {
                "metric": {"regressedCases": {}},
                "bound": {"max": 0},
                "observed": 1.0,
                "passed": False,
                "decisive": True,
            }
        )
        == "FAIL regressedCases 1 (max 0), decisive"
    )
    assert (
        render.check_line(
            {
                "metric": {"passRate": {}},
                "bound": {"vsControl": {"minDelta": -0.02, "mode": "ABSOLUTE"}},
                "observed": 0.81,
                "controlObserved": 0.84,
                "delta": -0.03,
                "passed": False,
                "decisive": False,
            }
        )
        == "FAIL passRate 81% (vsControl -2.0 pp; control 84%, change -3.0 pp)"
    )


# ------------------------------------------------------------- storage safety


def test_a_run_id_that_names_a_parent_folder_is_refused(workspace: Path) -> None:
    from omni_experiments.errors import ApiError

    api = LocalExperimentsApi(workspace)
    keep = _run(api, workspace, broken=set(), run_id="keep")
    for bad in (".", "..", "-x"):
        with pytest.raises(ApiError, match="ids must start with a letter or digit"):
            api.delete_experiment_run(experimentId=keep.experiment_id, runId=bad)
    assert [
        r["runId"] for r in api.list_experiment_runs(experimentId=keep.experiment_id)["items"]
    ] == ["keep"]


@pytest.mark.usefixtures("no_service")
def test_cli_local_refuses_a_run_id_that_is_not_a_folder_name(
    workspace: Path, agent: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _cli(
        workspace,
        monkeypatch,
        "run",
        "--local",
        "--dataset",
        "cases.jsonl",
        "--agent-endpoint",
        agent,
        "--evaluator",
        "evals/exact.py:Correctness",
        "--run-id",
        "..",
    )
    assert code == 3
    assert "a run id names a folder" in capsys.readouterr().err


def test_a_half_written_last_case_is_ignored_and_an_abandoned_run_can_be_stopped_and_deleted(
    workspace: Path,
) -> None:
    dead = 2**22 + 12345  # no such process
    crashed = LocalExperimentsApi(workspace, pid=dead)
    experiment = crashed.create_experiment(
        name="e",
        target={"serviceName": "local", "environment": "local", "definition": {"custom": {}}},
    )["experiment"]
    crashed.put_experiment_run_results(
        experimentId=experiment["experimentId"],
        runId="r",
        run={
            "evaluators": [{"evaluatorId": "correctness"}],
            "rule": RULE,
            "dataset": {"caseCount": 2},
        },
        results=[
            {
                "caseId": "a",
                "executionStatus": "COMPLETED",
                "evaluators": [{"evaluatorId": "correctness", "score": 1.0}],
            }
        ],
    )
    cases = crashed.run_dir(experiment["experimentId"], "r") / "cases.jsonl"
    with cases.open("a") as out:
        out.write('{"caseId": "b", "executionSta')  # killed mid-append
    api = LocalExperimentsApi(workspace)
    assert list(api.cases(experiment["experimentId"], "r")) == ["a"]
    api.delete_experiment_run(
        experimentId=experiment["experimentId"], runId="r"
    )  # its process is gone
    assert api.list_experiment_runs(experimentId=experiment["experimentId"])["items"] == []


def test_another_process_waits_for_the_lock(workspace: Path) -> None:
    api = LocalExperimentsApi(workspace)
    result = _run(api, workspace, broken=set(), run_id="r")
    other = LocalExperimentsApi(workspace)
    order: list[str] = []
    with api._exclusive(result.experiment_id):
        waiter = threading.Thread(
            target=lambda: (
                other.get_experiment_run(experimentId=result.experiment_id, runId="r"),
                other.stop_experiment_run(experimentId=result.experiment_id, runId="r"),
                order.append("stopped"),
            ),
        )
        waiter.start()
        waiter.join(0.3)
        order.append("released")
    waiter.join(5)
    assert order == ["released", "stopped"]


def test_a_control_without_the_runs_evaluators_is_refused(workspace: Path) -> None:
    from omni_experiments.errors import UsageError

    api = LocalExperimentsApi(workspace)
    base = _run(api, workspace, broken=set(), run_id="base")
    rule = {
        "caseCriteria": RULE["caseCriteria"],
        "gates": [
            {
                "metric": {"evaluatorAverage": {"evaluatorId": "other"}},
                "bound": {"vsControl": {"minDelta": 0, "mode": "ABSOLUTE"}},
            }
        ],
    }
    with pytest.raises(
        UsageError, match=r"CONTROL_RUN_INVALID: .* \(missing: other; extra: none\)"
    ):
        _run(
            api,
            workspace,
            broken=set(),
            run_id="pr",
            rule=rule,
            control="base",
            evaluators=["other"],
        )
    runs = api.list_experiment_runs(experimentId=base.experiment_id)["items"]
    assert [r["runId"] for r in runs] == ["base"]


def test_a_run_is_never_abandoned_to_the_process_that_wrote_it(workspace: Path) -> None:
    from omni_experiments.errors import ApiError

    dead = 2**22 + 54321
    api = LocalExperimentsApi(workspace, pid=dead)  # its own pid is one that isn't alive
    experiment = api.create_experiment(
        name="e",
        target={"serviceName": "local", "environment": "local", "definition": {"custom": {}}},
    )["experiment"]
    api.put_experiment_run_results(
        experimentId=experiment["experimentId"],
        runId="r",
        run={"evaluators": [{"evaluatorId": "correctness"}]},
        results=[],
    )
    with pytest.raises(ApiError, match="has not ended"):
        api.delete_experiment_run(experimentId=experiment["experimentId"], runId="r")


def test_a_corrupt_file_in_omni_is_named_not_a_crash_and_list_skips_it(workspace: Path) -> None:
    from omni_experiments.errors import ApiError

    api = LocalExperimentsApi(workspace)
    good = _run(api, workspace, broken=set(), run_id="good")
    bad = workspace / ".omni" / "experiments" / "exp-BROKEN"
    bad.mkdir()
    (bad / "experiment.json").write_text("{not json")
    (api.run_dir(good.experiment_id, "half") / "run.json").parent.mkdir(parents=True)
    (api.run_dir(good.experiment_id, "half") / "run.json").write_text('{"runId": "half"')
    assert [e["experimentId"] for e in api.list_experiments()["items"]] == [good.experiment_id]
    assert [
        r["runId"] for r in api.list_experiment_runs(experimentId=good.experiment_id)["items"]
    ] == ["good"]
    with pytest.raises(ApiError, match="isn't valid JSON"):
        api.get_experiment(experimentId="exp-BROKEN")


def test_agentcore_region_comes_from_the_aws_session_not_the_api_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from omni_experiments import local_run

    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-1")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    pytest.importorskip("boto3")
    assert local_run.session_region() == "eu-west-1"


def test_an_agentcore_evaluator_arn_is_an_agentcore_evaluator() -> None:
    from omni_experiments import local_run

    arn = "arn:aws:bedrock-agentcore:us-east-1:111122223333:evaluator/Helpfulness"
    assert local_run.is_agentcore_evaluator(arn)
    assert local_run.is_agentcore_evaluator("Builtin.Helpfulness")
    assert not local_run.is_agentcore_evaluator("evals/x.py")
    assert not local_run.is_agentcore_evaluator("evals/x.py:Correctness")


def test_a_run_whose_control_was_deleted_still_completes(workspace: Path) -> None:
    from omni_experiments.errors import ApiError

    api = LocalExperimentsApi(workspace)
    gates: dict[str, Any] = {
        "caseCriteria": RULE["caseCriteria"],
        "gates": [{"metric": {"regressedCases": {}}, "bound": {"max": 0}}],
    }
    base = _run(api, workspace, broken=set(), run_id="base")
    real_complete = api.complete_experiment_run

    def delete_control_then_complete(**kwargs: Any) -> Any:
        # Removed by hand: delete-run refuses the control of a run that is still going.
        with pytest.raises(ApiError, match="RUN_REFERENCED"):
            api.delete_experiment_run(experimentId=base.experiment_id, runId="base")
        shutil.rmtree(api.run_dir(base.experiment_id, "base"))
        return real_complete(**kwargs)

    api.complete_experiment_run = delete_control_then_complete  # type: ignore[method-assign]
    result = _run(api, workspace, broken=set(), run_id="pr", rule=gates, control="base")
    assert (result.verdict, result.verdict_reason_code) == (
        "DID_NOT_FINISH",
        "CONTROL_DID_NOT_FINISH",
    )


def test_a_regressed_scores_check_shows_its_count_per_evaluator() -> None:
    assert (
        render.check_line(
            {
                "metric": {"regressedScores": {}},
                "observed": 3.0,
                "observedByEvaluator": [
                    {"evaluatorId": "correctness", "count": 2},
                    {"evaluatorId": "tone", "count": 1},
                ],
                "passed": False,
                "decisive": True,
            }
        )
        == "FAIL regressedScores 3 (must be 0; correctness 2, tone 1), decisive"
    )
    assert (
        render.check_line(
            {"metric": {"regressedScores": {}}, "observed": 0.0, "passed": True, "decisive": False}
        )
        == "pass regressedScores 0 (must be 0)"
    )


def test_an_evaluator_list_names_a_lower_is_better_one_and_its_average_max() -> None:
    assert (
        render.evaluators_text(
            [
                {
                    "evaluatorId": "Latency",
                    "ratingScale": "NUMERIC",
                    "scoreDirection": "LOWER_IS_BETTER",
                },
                {
                    "evaluatorId": "Quality",
                    "ratingScale": "NUMERIC",
                    "scoreDirection": "HIGHER_IS_BETTER",
                },
                {"evaluatorId": "Tone"},
            ]
        )
        == "Latency (NUMERIC, lower is better), Quality (NUMERIC), Tone"
    )
    assert (
        render.check_line(
            {
                "metric": {"evaluatorAverage": {"evaluatorId": "Latency"}},
                "bound": {"max": 1.5},
                "observed": 1.75,
                "passed": False,
                "decisive": True,
            }
        )
        == "FAIL evaluatorAverage(Latency) 1.750 (max 1.500), decisive"
    )


def test_local_mode_judges_regressed_scores_by_each_evaluators_direction(tmp_path: Path) -> None:
    from omni_experiments.local import LocalExperimentsApi

    (tmp_path / ".omni").mkdir()
    api = LocalExperimentsApi(tmp_path)
    experiment_id = api.create_experiment(
        name="g", target={"serviceName": "s", "environment": "e", "definition": {"custom": {}}}
    )["experiment"]["experimentId"]
    evaluators = [
        {"evaluatorId": "quality", "ratingScale": "NUMERIC"},
        {"evaluatorId": "latency", "ratingScale": "NUMERIC", "scoreDirection": "LOWER_IS_BETTER"},
    ]

    def report(run_id: str, quality: float, latency: float, **extra: Any) -> dict[str, Any]:
        api.put_experiment_run_results(
            experimentId=experiment_id,
            runId=run_id,
            run={"evaluators": evaluators, **extra},
            results=[
                {
                    "caseId": "c1",
                    "executionStatus": "COMPLETED",
                    "evaluators": [
                        {"evaluatorId": "quality", "score": quality},
                        {"evaluatorId": "latency", "score": latency},
                    ],
                }
            ],
        )
        return api.complete_experiment_run(experimentId=experiment_id, runId=run_id)["run"]

    report(
        "base",
        0.8,
        1.0,
        rule={"caseCriteria": [], "gates": [{"metric": {"passRate": {}}, "bound": {"min": 0}}]},
    )
    gate: dict[str, Any] = {"caseCriteria": [], "gates": [{"metric": {"regressedScores": {}}}]}
    # Quality rose and latency fell: both better.
    better = report("better", 0.9, 0.5, rule=gate, control={"runId": "base"})
    assert better["verdict"] == "PASSED"
    # Latency rose: worse for a lower-is-better evaluator, though its score is higher.
    worse = report("worse", 0.9, 1.5, rule=gate, control={"runId": "base"})
    assert worse["verdictReasonCode"] == "SCORE_REGRESSED"
    assert worse["verdictReason"] == "1 scores were worse than the control's"
    (check,) = [c for c in worse["checks"] if "regressedScores" in c["metric"]]
    assert "bound" not in check
    # As the service sends it: only evaluators with a regression.
    assert check["observedByEvaluator"] == [{"evaluatorId": "latency", "count": 1}]


def test_check_values_round_half_up_like_the_verdict_reason() -> None:
    # 0.125 is 12.5%: the service's reason says 13%, and so does the check line.
    line = render.check_line(
        {
            "metric": {"passRate": {}},
            "bound": {"min": 0.9},
            "observed": 0.125,
            "passed": False,
            "decisive": True,
        }
    )
    assert line == "FAIL passRate 13% (min 90%), decisive"


def test_an_experiment_with_an_unreadable_run_is_not_deleted(workspace: Path) -> None:
    from omni_experiments.errors import ApiError

    api = LocalExperimentsApi(workspace)
    result = _run(api, workspace, broken=set(), run_id="done")
    running = api.run_dir(result.experiment_id, "live") / "run.json"
    running.parent.mkdir(parents=True)
    running.write_text(json.dumps({"runId": "live", "status": "RUNNING", "createdAt": 7}))
    assert [
        r["runId"] for r in api.list_experiment_runs(experimentId=result.experiment_id)["items"]
    ] == ["done"]
    with pytest.raises(ApiError, match="RUN_ACTIVE"):
        api.delete_experiment(
            experimentId=result.experiment_id
        )  # still running, though list skips it
    running.write_text("{")
    with pytest.raises(ApiError, match="can't be read"):
        api.delete_experiment(experimentId=result.experiment_id)
    assert running.exists()
