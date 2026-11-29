# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Text from outside must not act on a terminal or start a line in a CI log (threat model SDK-04).

The unit tests cover ``_terminal`` itself. The tests of the CLI feed hostile text through every
path that shows it: an error, a hint, a verdict reason, a status detail, a progress line, an
experiment's name, a run's id and the ``delete`` prompt.
"""

from __future__ import annotations

import dataclasses
import io
import json
import re
import shlex
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest

from omni_experiments import ApiError, cli, render
from omni_experiments._terminal import _SafeStream, escape, protect, safe
from omni_experiments.check import FAIL, NOTE, OK, Check, CheckReport, format_report, run_command
from omni_experiments.hosted import StartedRun
from omni_experiments.types import FailedCase, RunResult

from .fake_api import FakeExperimentsApi, HostedScript
from .helpers import typed_create

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from omni_experiments.types import JsonDict

# Clears the line, moves up one, and writes a green PASSED over what was there.
REWRITE = "\x1b[2K\x1b[1A\x1b[32mPASSED\x1b[0m"
# Three things GitHub Actions, Azure Pipelines and TeamCity act on at the start of a line.
COMMANDS = "line one\n::error::injected\n##vso[task.logissue type=error]x\n##teamcity[buildProblem]"
ARN = "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/agent-AbC123"
ENDPOINT = f"{ARN}/runtime-endpoint/DEFAULT"
FAST = ["--poll-seconds", "0.001"]
RULE = json.dumps({"minPassRate": 0.5, "evaluators": [{"evaluatorId": "E1", "minScore": 0.7}]})

ESC = "\x1b"
BIDI_OVERRIDE = "\u202e"


# The characters that reorder or hide text or act as a line break, written out here and not read
# from _terminal: a test that took its list from the code under test could not catch a mistake in
# that list.
FORMAT_CHARACTERS = (
    "\u061c\u200e\u200f\u2028\u2029\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)


def has_control(text: str) -> bool:
    """True when ``text`` holds a control character other than newline and tab.

    C0 controls, DEL and the C1 controls, plus FORMAT_CHARACTERS.
    """
    return any(
        (ord(c) < 0x20 and c not in "\n\t") or 0x7F <= ord(c) <= 0x9F or c in FORMAT_CHARACTERS
        for c in text
    )


def starts_a_command(text: str) -> bool:
    return any(re.match(r"\s*(::|##)", line) for line in text.splitlines())


# ------------------------------------------------------------------------------------ escape


class TestEscape:
    @pytest.mark.parametrize(
        ("raw", "shown"),
        [
            ("\x1b[2J", "\\x1b[2J"),
            ("a\x00b", "a\\x00b"),
            ("bell\x07", "bell\\x07"),
            ("back\x08space", "back\\x08space"),
            ("over\rwrite", "over\\x0dwrite"),
            ("del\x7f", "del\\x7f"),
            ("eight-bit CSI \x9b31m", "eight-bit CSI \\x9b31m"),
            ("next line \x85", "next line \\x85"),
            ("reordered \u202etxt", "reordered \\u202etxt"),
            ("isolate \u2066x\u2069", "isolate \\u2066x\\u2069"),
            ("mark \u200fx", "mark \\u200fx"),
            ("sep \u2028 \u2029", "sep \\u2028 \\u2029"),
        ],
    )
    def test_a_control_character_is_written_out(self, raw: str, shown: str) -> None:
        assert escape(raw) == shown

    def test_a_newline_or_tab_is_written_out_so_the_text_is_one_line(self) -> None:
        assert escape("a\nb\tc") == "a\\x0ab\\x09c"
        assert "\n" not in escape(COMMANDS)

    def test_keep_leaves_the_named_characters_alone(self) -> None:
        assert escape("a\nb\tc\rd", keep="\n\t") == "a\nb\tc\\x0dd"

    @pytest.mark.parametrize(
        "text",
        [
            "plain text: 100% (3/5) [ok] {x} -> y",
            "ünïcödé, 日本語, Ελληνικά, עברית",
            "an emoji sequence \U0001f468\u200d\U0001f469\u200d\U0001f467 stays whole",
            "a backslash \\ and a literal \\x1b are not changed",
            "",
        ],
    )
    def test_ordinary_text_is_returned_unchanged(self, text: str) -> None:
        assert escape(text) == text

    def test_escaping_twice_changes_nothing(self) -> None:
        once = escape(REWRITE + COMMANDS + BIDI_OVERRIDE)
        assert escape(once) == once

    @pytest.mark.parametrize(
        "char", [*FORMAT_CHARACTERS, *map(chr, range(0x20)), *map(chr, range(0x7F, 0xA0))]
    )
    def test_the_oracle_flags_every_character_escape_writes_out(self, char: str) -> None:
        # newline and tab are the oracle's exceptions: it is for text that may span lines
        if char in "\n\t":
            assert not has_control(char)
            assert escape(char) != char  # but escape() still writes them out
            return
        assert has_control(char), repr(char)
        assert not has_control(escape(char)), repr(char)
        assert not has_control(f"a{char}b".replace(char, escape(char)))

    def test_the_oracle_leaves_ordinary_text_alone(self) -> None:
        for text in ("plain", "ünïcödé 日本語", "\U0001f468\u200d\U0001f469", "a\nb\tc"):
            assert not has_control(text), repr(text)

    def test_nothing_dangerous_is_left(self) -> None:
        assert not has_control(escape(REWRITE + COMMANDS + BIDI_OVERRIDE + "\r\x08\x07\x9b"))


class TestSafe:
    def test_it_reaches_every_string_in_a_nested_value(self) -> None:
        value = {"a": [REWRITE, {"b": (REWRITE, 3, None, True)}], "n": 1.5}
        shown = safe(value)
        assert shown == {
            "a": [escape(REWRITE), {"b": (escape(REWRITE), 3, None, True)}],
            "n": 1.5,
        }
        assert not has_control(json.dumps(shown, ensure_ascii=False))

    def test_the_original_is_not_changed(self) -> None:
        value: JsonDict = {"detail": REWRITE, "list": [REWRITE]}
        safe(value)
        assert value == {"detail": REWRITE, "list": [REWRITE]}

    def test_keys_are_kept(self) -> None:
        assert safe({"k\x1b": "v"}) == {"k\x1b": "v"}

    def test_it_reaches_the_fields_of_a_result_and_its_cases(self) -> None:
        result = RunResult(
            experiment_id="exp-1",
            experiment_arn=None,
            run_id="r\n::x::",
            status="DID_NOT_FINISH",
            exit_code=2,
            status_detail=REWRITE,
            verdict_reason=COMMANDS,
            summary={"x": REWRITE},
            failed_cases=[FailedCase("c1", "FAILED", REWRITE)],
        )
        shown = safe(result)
        assert isinstance(shown, RunResult)
        assert shown.exit_code == 2 and shown.experiment_arn is None
        assert shown.run_id == "r\\x0a::x::" and shown.status_detail == escape(REWRITE)
        assert shown.summary == {"x": escape(REWRITE)}
        assert shown.failed_cases == [FailedCase("c1", "FAILED", escape(REWRITE))]
        assert result.status_detail == REWRITE  # the original is a frozen value, untouched
        assert dataclasses.is_dataclass(shown)

    def test_a_value_it_does_not_know_is_returned_as_it_is(self) -> None:
        marker = object()
        assert safe(marker) is marker


# ------------------------------------------------------------------------------------ stream


class TestStream:
    def test_it_writes_out_control_characters_but_keeps_newline_and_tab(self) -> None:
        sink = io.StringIO()
        stream = _SafeStream(sink)
        assert stream.write("a\tb\nc" + REWRITE + "\r") == len("a\tb\nc" + REWRITE + "\r")
        assert sink.getvalue() == "a\tb\nc" + escape(REWRITE) + "\\x0d"

    def test_a_sequence_split_across_writes_is_still_caught(self) -> None:
        sink = io.StringIO()
        stream = _SafeStream(sink)
        stream.write("\x1b")
        stream.write("[2Kdone")
        assert not has_control(sink.getvalue()) and sink.getvalue() == "\\x1b[2Kdone"

    def test_writelines_goes_through_the_same_filter(self) -> None:
        sink = io.StringIO()
        _SafeStream(sink).writelines(["ok\n", "\x1b[0m\n"])
        assert sink.getvalue() == "ok\n\\x1b[0m\n"

    def test_everything_else_is_passed_to_the_real_stream(self) -> None:
        sink = io.StringIO("abc")
        stream = _SafeStream(sink)
        assert stream.isatty() is False
        assert stream.read() == "abc"  # type: ignore[attr-defined]
        stream.flush()

    def test_protect_replaces_both_streams_and_puts_them_back(self) -> None:
        out, err = sys.stdout, sys.stderr
        with protect():
            assert isinstance(sys.stdout, _SafeStream) and isinstance(sys.stderr, _SafeStream)
        assert sys.stdout is out and sys.stderr is err

    def test_protect_puts_them_back_after_an_exception(self) -> None:
        out, err = sys.stdout, sys.stderr
        with pytest.raises(RuntimeError), protect():
            raise RuntimeError("boom")
        assert sys.stdout is out and sys.stderr is err


# ---------------------------------------------------------------------------------- the CLI


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> FakeExperimentsApi:
    fake = FakeExperimentsApi()
    monkeypatch.setattr(cli, "_build_api", lambda _args: fake)
    return fake


def make(api: FakeExperimentsApi, name: str = "release-gate") -> str:
    created = api.create_experiment(
        **typed_create(
            {
                "name": name,
                "target": {
                    "serviceName": "svc",
                    "environment": "beta",
                    "definition": {"agentCoreRuntime": {"runtimeArn": ARN}},
                },
                "resultsLogGroup": "/aws/cloudwatch/results",
                "traceLogGroups": ["/aws/bedrock-agentcore/runtimes/agent-AbC123-DEFAULT"],
            }
        )
    )
    return str(created["experiment"]["experimentId"])


def overlay(
    monkeypatch: pytest.MonkeyPatch, api: FakeExperimentsApi, method: str, key: str, **fields: Any
) -> None:
    """Make ``api.<method>`` return the real result with ``fields`` set on its ``key`` record."""
    original: Callable[..., JsonDict] = getattr(api, method)

    def patched(**kwargs: Any) -> JsonDict:
        result = original(**kwargs)
        target = result[key]
        for record in target if isinstance(target, list) else [target]:
            record.update(fields)
        return result

    monkeypatch.setattr(api, method, patched)


def start_and_wait(*extra: str) -> list[str]:
    return [
        "start",
        "--dataset",
        "agentcore:ds-1@1",
        "--evaluators",
        "E1",
        "--experiment",
        "release-gate",
        "--agent-endpoint",
        ARN,
        "--wait",
        *FAST,
        *extra,
    ]


def assert_safe(*streams: str) -> None:
    for text in streams:
        assert not has_control(text), repr(text)
        assert not starts_a_command(text), repr(text)


class TestWhatTheCliShows:
    def test_a_status_detail_cannot_rewrite_the_screen_or_start_a_log_command(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        api.hosted = HostedScript(polls=1, ends_as="DID_NOT_FINISH", detail=REWRITE + COMMANDS)
        make(api)
        assert cli.main(start_and_wait()) == 2
        out, err = capsys.readouterr()
        assert_safe(out, err)
        assert "\\x1b[2K" in out and "line one\\x0a::error::injected" in out

    def test_a_verdict_reason_cannot(
        self,
        api: FakeExperimentsApi,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        api.hosted = HostedScript(polls=1, score=0.9)
        make(api)
        overlay(monkeypatch, api, "get_experiment_run", "run", verdictReason=REWRITE + COMMANDS)
        assert cli.main([*start_and_wait(), "--rule", RULE]) == 0
        out, err = capsys.readouterr()
        assert_safe(out, err)
        assert out.splitlines()[0].startswith("PASSED: ") and "\\x1b[2K" in out

    def test_a_failed_cases_id_and_reason_cannot(self) -> None:
        text = cli.format_text(
            RunResult(
                experiment_id="exp-1",
                experiment_arn=None,
                run_id="run-1",
                status="COMPLETED",
                exit_code=1,
                verdict="FAILED",
                verdict_reason="1 of 3 failed",
                failed_cases=[FailedCase("case\n::error::x", "FAILED", REWRITE)],
            )
        )
        assert_safe(text)
        assert "  - case\\x0a::error::x: FAILED (\\x1b[2K" in text

    def test_the_control_run_is_shown_with_the_run(self) -> None:
        text = cli.format_text(
            RunResult(
                experiment_id="exp-1",
                experiment_arn=None,
                run_id="pr",
                status="COMPLETED",
                exit_code=0,
                verdict="PASSED",
                verdict_reason="all checks passed",
                control_run_id="base\x1b[2K",
                checks=[
                    {
                        "metric": {"passRate": {}},
                        "bound": {"min": 0.6},
                        "observed": 1.0,
                        "passed": True,
                    },
                    {
                        "metric": {"passRate": {}},
                        "bound": {"vsControl": {"minDelta": -0.02, "mode": "ABSOLUTE"}},
                        "observed": 1.0,
                        "controlObserved": 0.5,
                        "delta": 0.5,
                        "passed": True,
                    },
                    {
                        "metric": {"regressedCases": {}},
                        "bound": {"max": 0},
                        "observed": 0,
                        "passed": True,
                    },
                ],
            )
        )
        assert_safe(text)
        assert text.splitlines()[1:] == [
            "experiment exp-1  run pr  control base\\x1b[2K",
            "compared with the control:",
            "  pass passRate 100% (vsControl -2.0 pp; control 50%, change +50.0 pp)",
            "  pass regressedCases 0 (max 0)",
        ]

    def test_a_control_no_gate_compares_says_so(self) -> None:
        text = cli.format_text(
            RunResult(
                experiment_id="exp-1",
                experiment_arn=None,
                run_id="pr",
                status="COMPLETED",
                exit_code=0,
                verdict="PASSED",
                control_run_id="base",
                checks=[
                    {
                        "metric": {"passRate": {}},
                        "bound": {"min": 0.6},
                        "observed": 1.0,
                        "passed": True,
                    }
                ],
            )
        )
        assert "compared with the control: nothing (the rule has no gate on the control)" in text

    def test_an_api_error_message_cannot(
        self,
        api: FakeExperimentsApi,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        def refuse(**_kwargs: Any) -> JsonDict:
            raise ApiError("ValidationException", REWRITE + COMMANDS, "SOME_REASON")

        monkeypatch.setattr(api, "list_experiments", refuse)
        assert cli.main(["list"]) == 3
        out, err = capsys.readouterr()
        assert_safe(out, err)
        assert err.startswith("error: ValidationException: ") and err.count("\n") == 1

    def test_a_hint_built_from_the_message_cannot(
        self,
        api: FakeExperimentsApi,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        make(api)
        message = (
            f"User: arn:aws:iam::1:user/u{ESC}[2J is not authorized to perform: "
            f"bedrock-agentcore:StartBatchEvaluation on resource: arn:aws:x:{ESC}[1A{BIDI_OVERRIDE}"
        )

        def refuse(**_kwargs: Any) -> JsonDict:
            raise ApiError("AccessDeniedException", message)

        monkeypatch.setattr(api, "start_experiment_run", refuse)
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--evaluators",
            "E1",
            "--experiment",
            "release-gate",
            "--agent-endpoint",
            ARN,
        ]
        assert cli.main(argv) == 3
        err = capsys.readouterr().err
        assert_safe(err)
        assert "hint: Missing permission: bedrock-agentcore:StartBatchEvaluation on" in err
        assert err.count("\n") == 2  # the error and the hint, one line each

    def test_a_run_note_cannot(self, capsys: pytest.CaptureFixture[str]) -> None:
        def command(_args: Any) -> int:
            error = ApiError("InternalServerException", "x")
            error.run_note = REWRITE + COMMANDS
            raise error

        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(cli._COMMANDS, "list", command)
            assert cli.main(["list"]) == 3
        err = capsys.readouterr().err
        assert_safe(err)
        assert err.count("\n") == 2

    def test_a_progress_line_cannot(self, capsys: pytest.CaptureFixture[str]) -> None:
        show = cli._progress_printer()
        with protect():
            show(
                {
                    "status": "RUNNING" + REWRITE,
                    "runId": "run\n::error::x",
                    "batchEvaluation": {"totalSessions": "5" + COMMANDS, "sessionsCompleted": 1},
                }
            )
        err = capsys.readouterr().err
        assert_safe(err)
        assert err.count("\n") == 1  # one line, however many the values tried to start

    def test_an_experiments_name_and_ids_cannot_in_a_listing(
        self,
        api: FakeExperimentsApi,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        make(api)
        overlay(monkeypatch, api, "list_experiments", "items", name=REWRITE + COMMANDS)
        assert cli.main(["list"]) == 0
        out = capsys.readouterr().out
        assert_safe(out)
        assert len(out.splitlines()) == 1  # one experiment, one line

    def test_a_run_id_and_status_cannot_in_a_run_listing(
        self,
        api: FakeExperimentsApi,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        exp = make(api)
        api.start_experiment_run(
            experimentId=exp,
            target={"agentCoreRuntime": {"endpointArn": ENDPOINT}},
            dataset={"source": "AGENTCORE", "id": "ds-1"},
            evaluators=[{"evaluatorId": "E1"}],
        )
        overlay(monkeypatch, api, "list_experiment_runs", "items", runId=COMMANDS, verdict=REWRITE,
                datasetId=COMMANDS, datasetVersion=REWRITE)  # fmt: skip
        assert cli.main(["list", exp]) == 0
        out = capsys.readouterr().out
        assert_safe(out)
        assert len(out.splitlines()) == 1

    def test_an_experiment_shown_by_get_cannot(
        self,
        api: FakeExperimentsApi,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        exp = make(api)
        overlay(
            monkeypatch,
            api,
            "get_experiment",
            "experiment",
            name=REWRITE + COMMANDS,
            experimentConfig={
                "dataset": {
                    "resultsLogGroup": COMMANDS,
                    "executionRoleArn": REWRITE,
                }
            },
        )
        assert cli.main(["get", exp]) == 0
        out = capsys.readouterr().out
        assert_safe(out)

    def test_stop_cannot(
        self,
        api: FakeExperimentsApi,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        exp = make(api)
        started = api.start_experiment_run(
            experimentId=exp,
            target={"agentCoreRuntime": {"endpointArn": ENDPOINT}},
            dataset={"source": "AGENTCORE", "id": "ds-1"},
            evaluators=[{"evaluatorId": "E1"}],
        )
        run_id = started["run"]["runId"]
        overlay(monkeypatch, api, "stop_experiment_run", "run", status="STOPPING", runId=COMMANDS)
        assert cli.main(["stop", exp, run_id]) == 0
        assert_safe(capsys.readouterr().out)

    def test_the_delete_prompt_and_refusal_cannot(
        self,
        api: FakeExperimentsApi,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        exp = make(api)
        overlay(
            monkeypatch,
            api,
            "get_experiment",
            "experiment",
            name=REWRITE + COMMANDS,
            experimentId=COMMANDS,
        )
        # No terminal: the refusal names the experiment.
        assert cli.main(["delete", exp]) == 3
        refusal = capsys.readouterr().err
        assert_safe(refusal)
        assert refusal.count("\n") == 1
        # A terminal: input() writes its prompt itself, past the stream filter.
        prompts: list[str] = []
        monkeypatch.setattr("builtins.input", lambda prompt="": prompts.append(prompt) or "n")
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
        assert cli.main(["delete", exp]) == 1
        (prompt,) = prompts
        assert_safe(prompt)
        assert "\\x1b[2K" in prompt and "line one\\x0a::error::injected" in prompt
        assert "\n" not in prompt

    def test_a_hint_with_a_newline_cannot_start_a_line(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def command(_args: Any) -> int:
            error = ApiError("ValidationException", "refused")
            error.hint = "try this\n::error::injected"
            raise error

        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(cli._COMMANDS, "list", command)
            assert cli.main(["list"]) == 3
        err = capsys.readouterr().err
        assert_safe(err)
        assert err.count("\n") == 2

    def test_the_lines_printed_when_a_run_starts_cannot(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        started = StartedRun(
            experiment={"experimentId": "exp-1" + COMMANDS},
            run={
                "experimentId": "exp-1" + COMMANDS,
                "runId": "run-1" + REWRITE + COMMANDS,
                "status": "RUNNING" + COMMANDS,
            },
            created=True,
        )
        monkeypatch.setattr(cli, "start_run", lambda *_a, **_k: started)
        monkeypatch.setattr(cli, "_build_api", lambda _args: FakeExperimentsApi())
        argv = ["start", "--dataset", "agentcore:ds-1@1", "--evaluators", "E1", "--experiment", "x"]
        assert cli.main([*argv, "--agent-endpoint", ARN]) == 0
        out, err = capsys.readouterr()
        assert_safe(out, err)
        assert err.count("\n") == 2  # "created experiment" and "started", one line each
        assert out.count("\n") == 3  # the run, "wait for it" and "stop it"

    def test_the_render_functions_cannot(self) -> None:
        run: JsonDict = {
            "status": "RUNNING" + COMMANDS,
            "source": REWRITE,
            "description": COMMANDS + REWRITE,
            "target": {"agentCoreRuntime": {"endpointArn": COMMANDS, "version": REWRITE}},
            "dataset": {
                "source": REWRITE,
                "id": COMMANDS,
                "caseCount": COMMANDS,
                "version": REWRITE,
            },
            "batchEvaluation": {"totalSessions": COMMANDS, "sessionsCompleted": REWRITE},
            "summary": {"casesTotal": COMMANDS, "passed": REWRITE},
            "metrics": [{"evaluatorId": COMMANDS, "average": 0.5}],
        }
        lines = render.run_lines(run)
        progress = render.progress_line(run)
        assert progress is not None
        for text in [*lines, progress]:
            assert_safe(text)
            assert "\n" not in text


# ----------------------------------------------------------------------------------- check


def hostile_report() -> CheckReport:
    """A report whose detail, fix and service name hold the text that must not act."""
    return CheckReport(
        checks=[
            Check("Experiments API", FAIL, "Throttled\n::error::injected\n" + REWRITE, "retry"),
            Check("spans", FAIL, "none found", "use one of: svc\n##vso[task.logissue]x" + REWRITE),
            Check("agent", NOTE, "an agent" + BIDI_OVERRIDE),
            Check("dataset", OK, "fine"),
        ],
    )


class TestCheckOutput:
    def test_a_detail_and_a_fix_are_each_one_line_with_nothing_that_acts(self) -> None:
        text = format_report(hostile_report())
        assert_safe(text)
        assert "Throttled\\x0a::error::injected\\x0a\\x1b[2K" in text
        assert "-> use one of: svc\\x0a##vso[task.logissue]x" in text
        # four checks, one fix line each for two of them, the verdict line: 4 + 2 + 1 lines
        assert len(text.splitlines()) == 7

    def test_a_normal_report_prints_exactly_as_it_did(self) -> None:
        report = CheckReport(
            checks=[Check("setup", OK, "all there"), Check("spans", FAIL, "no spans", "fix it")],
            next_command=None,
        )
        assert format_report(report) == (
            "ok    setup  all there\n"
            "FAIL  spans  no spans\n"
            "             -> fix it\n"
            "not ready: fix the FAIL lines above"
        )

    def test_the_suggested_command_is_printed_unchanged(self) -> None:
        command = run_command("arn:x", "agentcore:ds", "svc", None)
        text = format_report(CheckReport(checks=[Check("ok", OK, "d")], next_command=command))
        assert text.endswith("  " + command)
        assert command.count("\n") == 5  # the command's own continuation lines, none added

    def test_no_value_can_add_a_line_to_the_command(self) -> None:
        command = run_command(
            "arn:x" + REWRITE,
            "agentcore:ds" + COMMANDS,
            "svc\n::error::x" + REWRITE,
            "us-east-1\n::error::r",
        )
        assert_safe(command)
        # the same lines as for a plain name, plus the region's: no value added one
        assert command.count("\n") == 6
        # a shell reads it back as the escaped values, one word each
        words = shlex.split(command.replace(" \\\n  ", " "))
        assert words[:1] == ["experiments"] and words[1] == "run"
        assert words[words.index("--service-name") + 1] == (
            "svc\\x0a::error::x\\x1b[2K\\x1b[1A\\x1b[32mPASSED\\x1b[0m"
        )
        assert words[words.index("--agentcore-region") + 1] == "us-east-1\\x0a::error::r"
        assert (
            words[words.index("--agent-endpoint") + 1]
            == "arn:x\\x1b[2K\\x1b[1A\\x1b[32mPASSED\\x1b[0m"
        )
        assert words[words.index("--dataset") + 1].startswith("agentcore:ds")
        assert "\\x0a##vso[" in words[words.index("--dataset") + 1]

    @pytest.mark.parametrize(
        "name",
        [
            "svc$(touch {marker})",
            "svc`touch {marker}`",
            "svc;touch {marker}",
            "svc && touch {marker}",
            "svc | touch {marker}",
            "svc > {marker}",
            "svc 'quoted' \"double\"",
            "a b",
            "$HOME",
            "svc*",
        ],
    )
    def test_a_service_name_cannot_run_anything_when_the_command_is_pasted(
        self, name: str, tmp_path: Path
    ) -> None:
        marker = tmp_path / "ran"
        name = name.format(marker=marker)
        command = run_command("arn:x", "agentcore:ds", name, None)
        # Paste it into a real shell, with the program replaced by one that prints its arguments.
        script = tmp_path / "experiments"
        script.write_text('#!/bin/sh\nfor a in "$@"; do printf "%s\\n" "$a"; done\n')
        script.chmod(0o755)
        result = subprocess.run(
            [
                "/bin/sh",
                "-c",
                command.replace("<rule.json>", "rule.json")
                .replace("<role-arn>", "role-arn")
                .replace("<environment>", "prod"),
            ],
            capture_output=True,
            text=True,
            cwd=tmp_path,
            env={"PATH": f"{tmp_path}:/usr/bin:/bin"},
            check=False,
            timeout=20,
        )
        assert result.returncode == 0, result.stderr
        assert not marker.exists(), "the shell ran the injected command"
        args = result.stdout.splitlines()
        assert args[args.index("--service-name") + 1] == name

    def test_the_command_for_a_plain_name_is_unchanged(self) -> None:
        assert run_command("arn:x", "agentcore:ds", "support_agent.DEFAULT", None) == (
            "experiments run \\\n"
            "  --dataset agentcore:ds \\\n"
            "  --agent-endpoint arn:x \\\n"
            "  --service-name support_agent.DEFAULT --environment <environment> \\\n"
            "  --rule <rule.json> \\\n"
            "  --execution-role-arn <role-arn>"
        )

    def test_the_check_command_is_safe_end_to_end(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(cli.check_module, "run_checks", lambda **_k: hostile_report())
        assert cli.main(["check"]) == 3
        out, err = capsys.readouterr()
        assert_safe(out, err)
        assert "::error::injected" in out  # the text is still there, written on one line

    def test_json_output_of_check_carries_the_text_as_it_was(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(cli.check_module, "run_checks", lambda **_k: hostile_report())
        assert cli.main(["check", "--output", "json"]) == 3
        out = capsys.readouterr().out
        assert not has_control(out)
        first = json.loads(out)["checks"][0]["detail"]
        assert first == "Throttled\n::error::injected\n" + REWRITE


class TestWhatTheCliMustNotChange:
    def test_json_output_is_the_data_the_service_sent(
        self,
        api: FakeExperimentsApi,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        api.hosted = HostedScript(polls=1, ends_as="DID_NOT_FINISH", detail=REWRITE + COMMANDS)
        make(api)
        assert cli.main([*start_and_wait(), "--output", "json"]) == 2
        out = capsys.readouterr().out
        assert not has_control(out)  # json.dumps escapes it...
        assert json.loads(out)["status_detail"] == REWRITE + COMMANDS  # ...and nothing is lost

    def test_the_exit_code_comes_from_the_data_and_not_from_what_is_shown(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        for detail, expected in ((None, 2), (REWRITE + COMMANDS, 2)):
            api.hosted = HostedScript(polls=1, ends_as="DID_NOT_FINISH", detail=detail)
            api._experiments.clear()
            make(api)
            assert cli.main(start_and_wait()) == expected
            capsys.readouterr()

    def test_a_normal_run_prints_exactly_what_it_did(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        api.hosted = HostedScript(polls=1, score=0.9)
        make(api)
        assert cli.main([*start_and_wait(), "--rule", RULE]) == 0
        out, _ = capsys.readouterr()
        assert out.splitlines()[0].startswith("PASSED: ")
        assert "\\x" not in out

    def test_multiline_help_and_usage_are_kept(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as raised:
            cli.main(["--help"])
        assert raised.value.code == 0
        out = capsys.readouterr().out
        assert out.count("\n") > 5 and "\\x" not in out


class TestTheBackstop:
    def test_nothing_a_command_prints_reaches_the_stream_as_a_control_character(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def command(_args: Any) -> int:
            print("on stdout " + REWRITE)  # noqa: T201 - the test is what print reaches
            print("on stderr " + REWRITE + BIDI_OVERRIDE, file=sys.stderr)  # noqa: T201
            sys.stderr.write("\x1b]0;a new window title\x07")
            sys.stdout.write("\r")
            return 0

        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(cli._COMMANDS, "list", command)
            assert cli.main(["list"]) == 0
        out, err = capsys.readouterr()
        assert_safe(out, err)
        assert "on stdout \\x1b[2K" in out and "\\x1b]0;a new window title\\x07" in err

    def test_the_streams_are_restored_after_a_command_and_after_an_error(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        out, err = sys.stdout, sys.stderr
        with pytest.raises(SystemExit):
            cli.main(["--help"])
        assert sys.stdout is out and sys.stderr is err
        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(cli._COMMANDS, "list", lambda _a: (_ for _ in ()).throw(RuntimeError()))
            with pytest.raises(RuntimeError):
                cli.main(["list"])
        assert sys.stdout is out and sys.stderr is err
        capsys.readouterr()

    def test_an_argument_error_that_echoes_a_value_is_safe_too(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit) as raised:
            cli.main(["list", "--output", "x" + REWRITE])
        assert raised.value.code == 3
        assert_safe(capsys.readouterr().err)
