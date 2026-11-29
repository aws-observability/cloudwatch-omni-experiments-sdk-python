# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local mode with a live control agent: ``experiments run --local --control-endpoint``."""

from __future__ import annotations

import json
import threading
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import TYPE_CHECKING, Any, cast

import pytest

from omni_experiments import cli
from omni_experiments.errors import ApiError, UsageError
from omni_experiments.local import LocalExperimentsApi
from omni_experiments.runner import InProcessEngine, LiveControl, run_experiment

from .helpers import ScriptedInvoker
from .test_local import CASES, RULE, Correctness, _answer, _run

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from omni_experiments.providers import AgentInvoker
    from omni_experiments.types import Case, CaseResult

# The run may be at most as good as its control: a pass rate no lower than the control's.
VS_CONTROL: dict[str, Any] = {
    "caseCriteria": RULE["caseCriteria"],
    "gates": [
        {"metric": {"passRate": {}}, "bound": {"vsControl": {"minDelta": 0, "mode": "ABSOLUTE"}}}
    ],
}


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    from .test_local import EVALUATOR_FILE

    (tmp_path / ".omni").mkdir()
    (tmp_path / "cases.jsonl").write_text("\n".join(json.dumps(c) for c in CASES) + "\n")
    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "exact.py").write_text(EVALUATOR_FILE)
    (tmp_path / "rule.json").write_text(json.dumps(VS_CONTROL))
    return tmp_path


def _serve(broken: set[str]) -> tuple[HTTPServer, str]:
    """A loopback HTTP agent that gets the ``broken`` cases wrong."""

    class Agent(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            out = json.dumps({"result": _answer(broken)(body["prompt"])}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Agent)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/invoke"


@pytest.fixture
def agents() -> Iterator[Callable[[set[str]], str]]:
    """Starts loopback agents, each wrong on the cases it is given."""
    servers: list[HTTPServer] = []

    def start(broken: set[str]) -> str:
        server, url = _serve(broken)
        servers.append(server)
        return url

    yield start
    for server in servers:
        server.shutdown()


@pytest.fixture(autouse=True)
def no_service(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("local mode called the Experiments service")

    monkeypatch.setattr(cli, "create_client", refuse)


def _cli(workspace: Path, monkeypatch: pytest.MonkeyPatch, *args: str) -> int:
    monkeypatch.chdir(workspace)
    return cli.main(list(args))


def _local_run(agent: str, control: str, *extra: str) -> tuple[str, ...]:
    return (
        "run",
        "--local",
        "--dataset",
        "cases.jsonl",
        "--agent-endpoint",
        agent,
        "--control-endpoint",
        control,
        "--evaluator",
        "evals/exact.py:Correctness",
        "--rule",
        "rule.json",
        "--experiment",
        "e",
        *extra,
    )


def _run_file(workspace: Path, run_id: str) -> dict[str, Any]:
    found: dict[str, Any] = json.loads(
        next((workspace / ".omni").rglob(f"runs/{run_id}/run.json")).read_text()
    )
    return found


# ------------------------------------------------------------------ refused


def test_a_control_agent_needs_local_mode(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(
        [
            "run",
            "--dataset",
            "x.jsonl",
            "--agent-endpoint",
            "https://agent.example.com",
            "--control-endpoint",
            "https://control.example.com",
            "--service-name",
            "s",
            "--environment",
            "e",
        ]
    )
    assert code == 3
    err = capsys.readouterr().err
    assert "CONTROL_TARGET_UNSUPPORTED" in err
    assert "--control" in err


def test_a_control_agent_and_an_earlier_run_are_two_controls(
    workspace: Path,
    agents: Callable[[set[str]], str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url = agents(set())
    code = _cli(workspace, monkeypatch, *_local_run(url, url, "--control", "latest-passed"))
    assert code == 3
    assert "two controls" in capsys.readouterr().err
    assert not (workspace / ".omni" / "experiments").exists()


@pytest.mark.parametrize(
    ("control", "message"),
    [
        ("http://127.0.0.1:1/x", "the control agent at 127.0.0.1:1 isn't reachable"),
        ("../spec.json", "outside the workspace root"),
        ("missing.json", "--control-endpoint"),
        ("bad-spec.json", "--control-endpoint"),
        ("arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/r", "not an AgentCore"),
    ],
)
def test_the_control_agent_is_checked_before_anything_is_written(
    workspace: Path,
    agents: Callable[[set[str]], str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    control: str,
    message: str,
) -> None:
    (workspace / "bad-spec.json").write_text("[]")
    code = _cli(workspace, monkeypatch, *_local_run(agents(set()), control))
    assert code == 3
    assert message in capsys.readouterr().err
    assert not (workspace / ".omni" / "experiments").exists()


def test_a_control_agent_of_another_kind_is_refused_before_anything_is_written(
    workspace: Path,
) -> None:
    api = LocalExperimentsApi(workspace)
    control = LiveControl("https://control.example.com/invoke", InProcessEngine(Correctness()))
    with pytest.raises(UsageError, match="same kind"):
        _run(api, workspace, broken=set(), run_id="pr", rule=VS_CONTROL, live_control=control)
    assert not (workspace / ".omni" / "experiments").exists()


def test_the_service_api_refuses_a_live_control(workspace: Path) -> None:
    from .fake_api import FakeExperimentsApi

    control = LiveControl("http://localhost:9/control", InProcessEngine(Correctness()))
    with pytest.raises(UsageError, match="CONTROL_TARGET_UNSUPPORTED"):
        _run(
            cast("Any", FakeExperimentsApi()),
            workspace,
            broken=set(),
            rule=VS_CONTROL,
            live_control=control,
        )


# ------------------------------------------------------------------ the run


@pytest.mark.parametrize(
    ("target_broken", "control_broken", "code", "verdict"),
    [
        ({"planet"}, set(), 1, "FAILED: pass rate 67% vs control 100%"),
        (set(), {"planet"}, 0, "PASSED: all checks passed (local)"),
    ],
)
def test_the_run_is_judged_against_its_control_agent(
    workspace: Path,
    agents: Callable[[set[str]], str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    target_broken: set[str],
    control_broken: set[str],
    code: int,
    verdict: str,
) -> None:
    target_url, control_url = agents(target_broken), agents(control_broken)
    args = _local_run(target_url, control_url, "--run-id", "pr", "--junit", "out/junit.xml")
    assert _cli(workspace, monkeypatch, *args) == code
    out = capsys.readouterr()
    assert verdict in out.out
    assert out.out.splitlines()[0].endswith("(local)")
    # Which agent is running is said, the control first.
    err = out.err
    assert f"[local] control: running {control_url} as run pr-control" in err
    assert f"[local] target: running {target_url} as run pr" in err
    assert err.index("[local] control: 3/3 cases done") < err.index("[local] target: running")
    assert "[local] control: run pr-control COMPLETED" in err

    target = _run_file(workspace, "pr")
    control = _run_file(workspace, "pr-control")
    assert target["role"] == "TARGET"
    assert target["control"] == {"target": {"custom": {"endpoint": control_url}}}
    assert target["controlRunId"] == "pr-control"
    assert "targetRunId" not in target
    assert target["verdict"] == ("FAILED" if code else "PASSED")
    assert target["controlPassRate"] == pytest.approx(1.0 if code else 2 / 3)
    assert (control["role"], control["targetRunId"], control["status"]) == (
        "CONTROL",
        "pr",
        "COMPLETED",
    )
    assert "control" not in control
    assert "controlRunId" not in control
    # Never judged, but scored as any run is, with the target's rule.
    for absent in ("verdict", "verdictReason", "verdictReasonCode", "checks"):
        assert absent not in control
    assert control["rule"] == target["rule"]
    assert control["evaluators"] == target["evaluators"]
    assert control["target"] == {"custom": {"endpoint": control_url}}
    assert control["summary"]["casesTotal"] == 3
    assert control["metrics"][0]["evaluatorId"] == "correctness"
    assert control["createdAt"] >= target["createdAt"]
    lines = (workspace / ".omni").rglob("runs/pr-control/cases.jsonl")
    assert len(next(lines).read_text().splitlines()) == 3

    # --junit is the target's run only.
    suite = ET.parse(workspace / "out" / "junit.xml").getroot()  # noqa: S314 - the test's own output
    assert (suite.get("tests"), suite.get("failures")) == ("3", "1" if code else "0")
    props = {p.get("name"): p.get("value") for p in suite.iter("property")}
    assert props["runId"] == "pr"

    # get and list show the pair; the experiment's latest run is the target's.
    experiment_id = target["experimentId"]
    assert _cli(workspace, monkeypatch, "get", "--local", experiment_id, "pr-control") == 0
    shown = capsys.readouterr().out
    assert "live control of run pr (no verdict)" in shown
    assert "never judged" in shown
    assert _cli(workspace, monkeypatch, "get", "--local", experiment_id, "pr") == 0
    assert "control run pr-control (live control)" in capsys.readouterr().out
    api = LocalExperimentsApi(workspace)
    rows = {r["runId"]: r for r in api.list_experiment_runs(experimentId=experiment_id)["items"]}
    assert (rows["pr"]["role"], rows["pr"]["controlRunId"]) == ("TARGET", "pr-control")
    assert rows["pr-control"]["role"] == "CONTROL"
    assert "verdict" not in rows["pr-control"]
    latest = api.get_experiment(experimentId=experiment_id)["experiment"]["latestRun"]
    assert latest["runId"] == "pr"


def test_json_output_names_the_control_run(
    workspace: Path,
    agents: Callable[[set[str]], str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url = agents(set())
    assert (
        _cli(workspace, monkeypatch, *_local_run(url, url, "--run-id", "r", "--output", "json"))
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert (result["run_id"], result["control_run_id"], result["role"]) == (
        "r",
        "r-control",
        "TARGET",
    )


class _SkipsOne:
    """An engine that runs every case but the last and hands that one back unreported, as an
    engine does for a case it couldn't finish."""

    def __init__(self, engine: InProcessEngine) -> None:
        self._engine = engine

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
        self._engine.execute(
            cases[:-1],
            run_id=run_id,
            invoker=invoker,
            evaluator_ids=evaluator_ids,
            report=report,
            stop=stop,
        )
        return cases[-1:]


def test_a_control_that_did_not_finish_leaves_the_run_without_a_verdict(workspace: Path) -> None:
    api = LocalExperimentsApi(workspace)
    control = LiveControl(
        "http://localhost:9/control",
        _SkipsOne(InProcessEngine(Correctness())),
        ScriptedInvoker(_answer(set())),
    )
    result = _run(api, workspace, broken=set(), run_id="pr", rule=VS_CONTROL, live_control=control)
    assert (result.status, result.verdict, result.verdict_reason_code) == (
        "COMPLETED",
        "DID_NOT_FINISH",
        "CONTROL_DID_NOT_FINISH",
    )
    assert result.exit_code == 2  # its verdict is DID_NOT_FINISH, not a pass
    stored = api.get_experiment_run(experimentId=result.experiment_id, runId="pr-control")["run"]
    assert (stored["status"], stored["statusReason"]) == ("DID_NOT_FINISH", "STOPPED")
    assert stored["summary"]["notRun"] == 1
    assert "verdict" not in stored


def test_ctrl_c_during_the_control_stops_both_runs_before_the_agent_is_called(
    workspace: Path,
) -> None:
    api = LocalExperimentsApi(workspace)
    stop = threading.Event()
    target = ScriptedInvoker(_answer(set()))

    def answer_then_stop(text: str) -> str:
        stop.set()
        return _answer(set())(text)

    control = LiveControl(
        "http://localhost:9/control",
        InProcessEngine(Correctness(), concurrency=1, grace_seconds=5),
        ScriptedInvoker(answer_then_stop),
    )
    result = run_experiment(
        dataset=str(workspace / "cases.jsonl"),
        agent_endpoint="http://localhost:9/agent",
        service_name="local",
        environment="local",
        api=api,
        engine=InProcessEngine(Correctness()),
        agent_invoker=target,
        rule=VS_CONTROL,
        live_control=control,
        batch_size=1,
        run_id="pr",
        stop_event=stop,
    )
    assert (result.status, result.exit_code) == ("DID_NOT_FINISH", 2)
    assert target.calls == []
    runs = {
        r["runId"]: r for r in api.list_experiment_runs(experimentId=result.experiment_id)["items"]
    }
    assert {k: (r["status"], r.get("statusReason")) for k, r in runs.items()} == {
        "pr": ("DID_NOT_FINISH", "STOPPED"),
        "pr-control": ("DID_NOT_FINISH", "STOPPED"),
    }
    stored = api.get_experiment_run(experimentId=result.experiment_id, runId="pr")["run"]
    assert stored["summary"]["notRun"] == 3


# ------------------------------------------------- control runs elsewhere


def _pair(api: LocalExperimentsApi, workspace: Path, run_id: str, broken: set[str]) -> Any:
    control = LiveControl(
        "http://localhost:9/control",
        InProcessEngine(Correctness()),
        ScriptedInvoker(_answer(set())),
    )
    return _run(api, workspace, broken=broken, run_id=run_id, rule=VS_CONTROL, live_control=control)


def test_latest_passed_never_picks_a_control_run(workspace: Path) -> None:
    api = LocalExperimentsApi(workspace)
    base = _run(api, workspace, broken=set(), run_id="base")
    assert base.verdict == "PASSED"
    # A run.json from before roles reads as a TARGET run.
    path = api.run_dir(base.experiment_id, "base") / "run.json"
    old = json.loads(path.read_text())
    del old["role"]
    path.write_text(json.dumps(old))
    assert api.get_experiment_run(experimentId=base.experiment_id, runId="base")["run"]["role"] == (
        "TARGET"
    )
    # Its control passes every case and the run doesn't; the newest run that PASSED is still base.
    assert _pair(api, workspace, "pr", broken={"planet"}).verdict == "FAILED"
    later = _run(api, workspace, broken=set(), run_id="later", control="latest-passed")
    stored = api.get_experiment_run(experimentId=later.experiment_id, runId="later")["run"]
    assert stored["controlRunId"] == "base"


def test_a_control_run_cant_be_named_as_a_control(workspace: Path) -> None:
    api = LocalExperimentsApi(workspace)
    pair = _pair(api, workspace, "pr", broken=set())
    # Refused before any case runs (exit 3), with the service's reason.
    with pytest.raises(UsageError, match=r"CONTROL_RUN_INVALID: .* a control run itself"):
        _run(api, workspace, broken=set(), run_id="next", control="pr-control")
    # The run itself can be.
    named = _run(api, workspace, broken=set(), run_id="next", control="pr")
    stored = api.get_experiment_run(experimentId=pair.experiment_id, runId="next")["run"]
    assert (named.verdict, stored["controlRunId"]) == ("PASSED", "pr")


def test_deleting_a_run_deletes_its_live_control_which_cant_be_deleted_alone(
    workspace: Path,
) -> None:
    api = LocalExperimentsApi(workspace)
    pair = _pair(api, workspace, "pr", broken=set())
    with pytest.raises(ApiError, match="RUN_REFERENCED"):
        api.delete_experiment_run(experimentId=pair.experiment_id, runId="pr-control")
    api.delete_experiment_run(experimentId=pair.experiment_id, runId="pr")
    assert api.list_experiment_runs(experimentId=pair.experiment_id)["items"] == []


def test_a_running_target_keeps_its_control(workspace: Path) -> None:
    api = LocalExperimentsApi(workspace)
    experiment = api.create_experiment(
        name="e",
        target={"serviceName": "local", "environment": "local", "definition": {"custom": {}}},
    )["experiment"]
    experiment_id = experiment["experimentId"]
    block: dict[str, Any] = {"evaluators": [{"evaluatorId": "correctness"}], "rule": VS_CONTROL}
    api.put_experiment_run_results(
        experimentId=experiment_id,
        runId="pr",
        run=block | {"control": {"target": {"custom": {}}}},
        results=[],
    )
    api.put_experiment_run_results(
        experimentId=experiment_id,
        runId="pr-control",
        run=block | {"role": "CONTROL", "targetRunId": "pr"},
        results=[],
    )
    api.complete_experiment_run(experimentId=experiment_id, runId="pr-control")
    with pytest.raises(ApiError, match="RUN_ACTIVE"):
        api.delete_experiment_run(experimentId=experiment_id, runId="pr")
    assert len(api.list_experiment_runs(experimentId=experiment_id)["items"]) == 2
    # A CONTROL run is only created for a run that names it as its live control.
    with pytest.raises(ApiError, match="targetRunId"):
        api.put_experiment_run_results(
            experimentId=experiment_id,
            runId="other",
            run=block | {"role": "CONTROL", "targetRunId": "pr"},
            results=[],
        )


def test_a_run_id_too_long_for_its_control_is_refused_before_anything_is_written(
    workspace: Path,
) -> None:
    api = LocalExperimentsApi(workspace)
    control = LiveControl("http://localhost:9/control", InProcessEngine(Correctness()))
    with pytest.raises(UsageError, match="too long for a live control"):
        _run(api, workspace, broken=set(), run_id="r" * 121, rule=VS_CONTROL, live_control=control)
    assert not (workspace / ".omni" / "experiments").exists()


def test_a_control_stopped_from_outside_leaves_the_run_without_a_verdict(workspace: Path) -> None:
    api = LocalExperimentsApi(workspace)
    calls: list[str] = []

    def answer_and_stop_the_control(text: str) -> str:
        if not calls:
            # `experiments stop --local <experiment> pr-control` from another terminal.
            experiment_id = next(iter(api.list_experiments()["items"]))["experimentId"]
            api.stop_experiment_run(experimentId=experiment_id, runId="pr-control")
        calls.append(text)
        return _answer(set())(text)

    control = LiveControl(
        "http://localhost:9/control",
        InProcessEngine(Correctness(), concurrency=1),
        ScriptedInvoker(answer_and_stop_the_control),
    )
    result = _run(api, workspace, broken=set(), run_id="pr", rule=VS_CONTROL, live_control=control)
    assert (result.status, result.verdict_reason_code) == ("COMPLETED", "CONTROL_DID_NOT_FINISH")
    stored = api.get_experiment_run(experimentId=result.experiment_id, runId="pr-control")["run"]
    assert (stored["status"], stored["statusReason"]) == ("DID_NOT_FINISH", "STOPPED")
