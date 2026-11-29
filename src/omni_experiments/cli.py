# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``experiments`` command line.

``run`` runs a dataset from this process and reports it. ``start`` and ``wait`` run it on the
service (a hosted run); ``get``, ``list``, ``stop``, ``delete``, ``delete-run`` and ``update``
manage what exists. Every command talks to the real Experiments API (``--endpoint-url`` and
friends, see :mod:`omni_experiments.client`).

``run`` scores with AgentCore: the cases run through AgentCore's on-demand dataset runner and are
scored with AgentCore Evaluate (see :mod:`omni_experiments.agentcore`).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import logging
import os
import signal
import sys
import threading
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from omni_experiments import agentcore_resources as resources
from omni_experiments import check as check_module
from omni_experiments import local_run, manage, render
from omni_experiments._terminal import escape, protect, safe
from omni_experiments._version import __version__
from omni_experiments.agentcore import (
    DEFAULT_EVALUATION_DELAY_SECONDS,
    DEFAULT_SPAN_TIMEOUT_SECONDS,
    SPANS_LOG_GROUP,
    AgentCoreEngine,
    AgentCoreRuntimeInvoker,
    arn_region,
    check_span_timeout,
    check_turn_timeout,
    runtime_event_log_group,
)
from omni_experiments.client import (
    DEFAULT_REGION,
    ClientSettings,
    create_client,
    default_endpoint,
)
from omni_experiments.datasets import load_local_dataset
from omni_experiments.errors import EXIT_USAGE, ApiError, ExperimentsError, UsageError
from omni_experiments.hosted import (
    DEFAULT_POLL_SECONDS,
    HostedCreate,
    StartedRun,
    check_wait_settings,
    live_control_run_id,
    start_run,
    wait_for_run,
)
from omni_experiments.http_invoker import HttpInvoker, load_http_agent_spec, sanitize_endpoint
from omni_experiments.local import (
    LocalExperimentsApi,
    inside_workspace,
    is_safe_id,
    workspace_root,
)
from omni_experiments.lookup import is_experiment_id
from omni_experiments.omni_spans import (
    DEFAULT_SPAN_WAIT_SECONDS,
    OmniSpanCollector,
    SessionTraces,
    TraceRecordingInvoker,
)
from omni_experiments.permissions import late_failure_hint, role_error_hint
from omni_experiments.rules import PAIRED_METRICS, load_rule
from omni_experiments.runner import (
    CONTROL_TARGET_UNSUPPORTED,
    InProcessEngine,
    LiveControl,
    _to_result,
    run_experiment,
)
from omni_experiments.wire import DEFAULT_RESULTS_LOG_GROUP, dataset_config

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from types import FrameType

    from omni_experiments.api import ExperimentsApi
    from omni_experiments.http_invoker import HttpAgentSpec
    from omni_experiments.providers import AgentInvoker
    from omni_experiments.types import JsonDict, RunResult


def _key_values(items: Sequence[str] | None, flag: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or ():
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise UsageError(f"{flag} expects key=value, got {item!r}")
        out[key] = value
    return out


# Environment variables that stand in for the API flags, so they needn't be repeated.
ENV_ENDPOINT_URL = "OMNI_EXPERIMENTS_ENDPOINT_URL"
ENV_REGION = "OMNI_EXPERIMENTS_REGION"
ENV_MODEL_DIR = "OMNI_EXPERIMENTS_MODEL_DIR"
ENV_MODE = "OMNI_EXPERIMENTS_MODE"
_MODES = ("local", "hosted")


def _add_api_flags(target: argparse.ArgumentParser | argparse._ArgumentGroup) -> None:
    """The flags that say which Experiments API to call and as whom."""
    target.add_argument(
        "--local",
        action="store_true",
        default=None,
        help=f"keep experiments in the .omni folder of the current directory (your workspace root) "
        f"instead of calling the Experiments service (or {ENV_MODE}=local)",
    )
    target.add_argument(
        "--endpoint-url",
        help=f"Experiments API endpoint (or set {ENV_ENDPOINT_URL}); default "
        "https://cloudwatch-omni.<region>.api.aws",
    )
    target.add_argument(
        "--region",
        help=f"the API's region (or {ENV_REGION}; default {DEFAULT_REGION} unless --endpoint-url)",
    )
    target.add_argument("--profile", help="AWS profile for the caller's own credentials")
    target.add_argument("--api-service", help="botocore service name (default: cloudwatchomni)")
    target.add_argument(
        "--api-model-dir",
        help=f"directory holding <service>/<version>/service-2.json, read before botocore's "
        f"own models (or {ENV_MODEL_DIR})",
    )


def _apply_env_defaults(args: argparse.Namespace, env: Mapping[str, str]) -> None:
    """Fill the API flags the command line left out from the environment."""
    if not hasattr(args, "endpoint_url"):
        return
    if args.local is None:
        mode = env.get(ENV_MODE) or None
        if mode is not None and mode not in _MODES:
            raise UsageError(f"{ENV_MODE}={mode!r} is not one of {', '.join(_MODES)}")
        args.local = mode == "local"
    if args.endpoint_url is None and env.get(ENV_ENDPOINT_URL):
        args.endpoint_url = env[ENV_ENDPOINT_URL]
    if args.region is None:
        args.region = env.get(ENV_REGION) or None
    if args.region is None and not args.endpoint_url:
        # Not AWS_REGION: it is often set for other services (Bedrock), and the API is in
        # DEFAULT_REGION.
        args.region = DEFAULT_REGION
    if args.api_model_dir is None and env.get(ENV_MODEL_DIR):
        args.api_model_dir = env[ENV_MODEL_DIR]


class _Parser(argparse.ArgumentParser):
    """An argument error is a usage error: exit 3, as every other bad input is.

    argparse exits 2, which the CLI's exit-code table gives to "the run did not finish", so a
    mistyped flag in a CI job read as an unfinished run. Subcommand parsers are built from the
    root parser's class, so this covers all of them. ``--help`` still exits 0.
    """

    # typing.override needs Python 3.12 and the package supports 3.10 (as in http_invoker.py).
    def error(  # pyrefly: ignore[missing-override-decorator]
        self, message: str
    ) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="experiments", description="Experiments SDK for Amazon CloudWatch Omni")
    parser.add_argument("--version", action="version", version=f"experiments {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser(
        "run",
        help="run a dataset against an agent and report the results",
        description="Runs each case of the dataset against the agent from this process, scores "
        "the sessions, and records the run (with --local, in the .omni folder). Exit 0 passed "
        "(or no rule), 1 failed, 2 did not finish, 3 usage or setup error.",
    )
    run.add_argument(
        "--dataset",
        required=True,
        help="a local .jsonl or .csv file, or an AgentCore dataset: agentcore:<datasetId>[@<version>]",
    )
    run.add_argument(
        "--agent-endpoint",
        required=True,
        help="an AgentCore Runtime ARN, an https URL, or an HTTP-agent spec file",
    )
    run.add_argument(
        "--service-name", help="the agent's service.name (required; 'local' with --local)"
    )
    run.add_argument(
        "--environment", help="the agent's environment (required; 'local' with --local)"
    )
    run.add_argument(
        "--evaluator",
        action="append",
        dest="code_evaluators",
        metavar="EVALUATOR",
        help="with --local: an evaluator to score with (repeat for more). Either a code "
        "evaluator, path/to/file.py:Class or module:Class, whose evaluator_id attribute, else its "
        "class name, is the id the rule uses; or an AgentCore evaluator id or ARN "
        "(Builtin.Helpfulness), which scores the agent's spans with AgentCore and needs AWS "
        "credentials",
    )
    run.add_argument(
        "--junit",
        metavar="PATH",
        help="with --local: also write the cases as a JUnit XML report to PATH, for CI",
    )
    run.add_argument("--experiment", help="reuse or create this experiment")
    run.add_argument("--rule", help="rule file path or inline JSON")
    run.add_argument(
        "--control",
        help="compare with an earlier run of the experiment: 'latest-passed' or a run id",
    )
    run.add_argument(
        "--control-endpoint",
        metavar="URL_OR_SPEC",
        help="with --local, instead of --control: run this agent too (an http://localhost URL, an "
        "https URL, or an HTTP-agent spec file), over the same dataset as a control run, and "
        "compare the run with it. For a deployed AgentCore Runtime, see `experiments start "
        "--control-endpoint`",
    )
    run.add_argument(
        "--evaluators",
        help="comma-separated evaluator ids to score beside --rule's; the run declares both",
    )
    run.add_argument("--tag", action="append", metavar="K=V")
    run.add_argument("--run-id")
    run.add_argument("--agent-version")
    run.add_argument("--metadata", action="append", metavar="K=V")
    run.add_argument(
        "--description",
        help="what the run is for, stored on the run (up to 1024 characters, one line)",
    )
    run.add_argument(
        "--results-log-group",
        help="log group for the results; the service requires a name under /aws/cloudwatch/. "
        f"A new experiment uses {DEFAULT_RESULTS_LOG_GROUP} when this is left out. An existing "
        "experiment keeps its own, and one that stores another group is refused",
    )
    run.add_argument("--trace-log-group", action="append")
    run.add_argument(
        "--collect-trace-stats",
        action="store_true",
        help="collect statistics from the agent's spans after each run ends (models, tools, calls, "
        "tokens, latency, failures); `experiments get` shows them. Used when the experiment is "
        "created; the execution role then needs the two Trace stats statements (docs/permissions.md). "
        "An existing experiment must already have it on: see `experiments update "
        "--collect-trace-stats`",
    )
    run.add_argument(
        "--execution-role-arn",
        help="an IAM role in your account that the service assumes for this experiment. Required "
        "to create the experiment; change it with `experiments update`. An existing experiment "
        "must match it when given",
    )
    run.add_argument("--concurrency", type=int, default=4)
    run.add_argument(
        "--turn-timeout-seconds",
        type=float,
        metavar="SECONDS",
        help="how long one turn of the agent may take before it counts as timed out "
        "(default: 300 for an AgentCore Runtime agent, the spec's timeoutSeconds or 60 for an "
        "HTTP agent)",
    )
    run.add_argument("--output", choices=("text", "json"), default="text")
    _add_api_flags(run)
    agentcore = run.add_argument_group("AgentCore")
    agentcore.add_argument("--agentcore-region", help="region for AgentCore (default: the ARN's)")
    agentcore.add_argument("--agent-qualifier", help="AgentCore Runtime endpoint qualifier")
    agentcore.add_argument(
        "--request-template",
        help='JSON payload for each turn, with {{input}} and {{sessionId}} (default {"prompt": "{{input}}"})',
    )
    agentcore.add_argument(
        "--event-log-group",
        help=f"the agent's event log group, read beside {SPANS_LOG_GROUP} for its spans "
        "(default for a Runtime ARN: /aws/bedrock-agentcore/runtimes/<runtimeId>-<qualifier>)",
    )
    agentcore.add_argument(
        "--evaluation-delay",
        type=int,
        help="seconds to wait for spans to reach CloudWatch before scoring "
        f"(default {DEFAULT_EVALUATION_DELAY_SECONDS}; with --local, {LOCAL_EVALUATION_DELAY_SECONDS})",
    )
    agentcore.add_argument(
        "--span-timeout-seconds",
        type=float,
        metavar="SECONDS",
        help="after that wait, the most time in total to keep looking for the spans of sessions "
        "that have none yet, however many there are; 0 looks once "
        f"(default {DEFAULT_SPAN_TIMEOUT_SECONDS:g}). With --local: how long to wait for each "
        f"session's spans in .omni/traces.jsonl (default {DEFAULT_SPAN_WAIT_SECONDS:g})",
    )
    _add_hosted_parsers(sub)
    _add_management_parsers(sub)
    _add_agentcore_parsers(sub)
    return parser


def _output_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", choices=("text", "json"), default="text")


def _wait_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--poll-seconds",
        type=float,
        default=DEFAULT_POLL_SECONDS,
        help=f"how often to ask the service how the run is going (default {DEFAULT_POLL_SECONDS:g})",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        help="give up waiting after this long (the run carries on); default: wait for it to end",
    )


def _add_hosted_parsers(sub: argparse._SubParsersAction[_Parser]) -> None:
    start = sub.add_parser(
        "start",
        help="start a hosted run: the service runs an AgentCore dataset against the agent",
        description="Starts a hosted run. The service, not this process, runs the cases on "
        "AgentCore BatchEvaluate; nothing here calls the agent. A hosted run scores every "
        "session of the agent's service.name in the experiment's trace log groups, including "
        "traffic from outside the run, not only the dataset's.",
    )
    start.add_argument(
        "--experiment", required=True, help="the experiment's id (exp-...) or its name"
    )
    start.add_argument(
        "--agent-endpoint",
        required=True,
        help="the AgentCore Runtime endpoint ARN to run; a runtime ARN runs its DEFAULT endpoint",
    )
    start.add_argument(
        "--dataset",
        required=True,
        help="the AgentCore dataset this run tests, at a published version: "
        "agentcore:<datasetId>@<version>",
    )
    start.add_argument(
        "--dataset-name",
        help="the dataset's name, stored on the run (the service doesn't look it up; without it "
        "the run's dataset has only its id)",
    )
    start.add_argument(
        "--service-name",
        help="narrows --experiment NAME to this agent service (with --environment: the agent "
        "service of the experiment to create)",
    )
    create = start.add_argument_group(
        "create the experiment if it does not exist",
        "Give all of --service-name, --environment and --trace-log-group and --experiment is a "
        "name: it is found, or created, as `experiments run` does. Creating it also needs "
        "--execution-role-arn. An experiment that exists must match them. Without them, "
        "--experiment must already exist.",
    )
    create.add_argument("--environment")
    create.add_argument(
        "--trace-log-group",
        action="append",
        help="a log group the agent's spans reach (aws/spans, and its event log group); 1 to 5",
    )
    create.add_argument(
        "--execution-role-arn",
        help="an IAM role in your account that the service assumes for the experiment's runs. "
        "Required to create the experiment; change it with `experiments update`. An existing "
        "experiment must match it when given",
    )
    create.add_argument(
        "--collect-trace-stats",
        action="store_true",
        help="collect statistics from the agent's spans after each run ends (models, tools, calls, "
        "tokens, latency, failures); `experiments get` shows them. Used when the experiment is "
        "created; the execution role then needs the two Trace stats statements (docs/permissions.md). "
        "An existing experiment must already have it on: see `experiments update "
        "--collect-trace-stats`",
    )
    create.add_argument(
        "--results-log-group",
        help="where the service writes the run's records. A new experiment uses "
        f"{DEFAULT_RESULTS_LOG_GROUP} when this is left out. An existing experiment keeps its "
        "own, and one that stores another group is refused",
    )
    start.add_argument("--rule", help="rule file path or inline JSON; gives the run a verdict")
    controls = start.add_mutually_exclusive_group()
    controls.add_argument(
        "--control",
        metavar="latest-passed|RUN_ID",
        help="compare with an earlier run of the experiment: 'latest-passed' (the newest PASSED "
        "run on the same dataset) or a run id (a COMPLETED run on the same dataset)",
    )
    controls.add_argument(
        "--control-endpoint",
        metavar="ENDPOINT_ARN",
        help="instead of --control: the service also runs this endpoint of the agent's AgentCore "
        "Runtime (such as the one in production) over the same dataset, as a live control run "
        "with the same evaluators, rule and --request-template, and judges the run against it. "
        "A second batch evaluation, and a second run toward the experiment's quota",
    )
    start.add_argument(
        "--evaluators",
        help="comma-separated evaluator ids to score beside --rule's; the run declares both, "
        "at most 10",
    )
    start.add_argument("--metadata", action="append", metavar="K=V")
    start.add_argument(
        "--description",
        help="what the run is for, stored on the run (up to 1024 characters, one line)",
    )
    start.add_argument(
        "--request-template",
        help="JSON sent to the agent for each turn, with exactly one {{turn.input}} as a whole "
        'string value (AgentCore default: {"prompt":"{{turn.input}}"}). Not the {{input}} '
        "that `run --request-template` uses: this one is checked by AgentCore, not by the SDK",
    )
    start.add_argument(
        "--wait", action="store_true", help="wait for the run to end and exit on its verdict"
    )
    _wait_flags(start)
    _output_flag(start)
    _add_api_flags(start)

    wait = sub.add_parser(
        "wait",
        help="wait for a hosted run to end and exit on its verdict",
        description="Polls the run until it ends. Exit 0 passed (or no rule), 1 failed, 2 did "
        "not finish or still running, 3 usage or API error. Stopping the wait (Ctrl-C, "
        "--timeout-seconds) does not stop the run.",
    )
    wait.add_argument("experiment_id")
    wait.add_argument("run_id")
    _wait_flags(wait)
    _output_flag(wait)
    _add_api_flags(wait)


def _add_management_parsers(sub: argparse._SubParsersAction[_Parser]) -> None:
    get = sub.add_parser("get", help="show an experiment, or one of its runs")
    get.add_argument(
        "experiment_id", metavar="experiment", help="an experiment id (exp-...) or name"
    )
    get.add_argument("run_id", nargs="?")
    get.add_argument("--service-name", help="narrows an experiment NAME to this agent service")
    _output_flag(get)
    _add_api_flags(get)

    ls = sub.add_parser(
        "list",
        help="list experiments, or the runs of one experiment",
        description="With an experiment id, lists its runs (newest first). Without one, lists "
        "your experiments (newest first).",
    )
    ls.add_argument("experiment_id", nargs="?")
    ls.add_argument("--service-name", help="only experiments for this agent service")
    ls.add_argument("--limit", type=int, help="at most this many rows")
    _output_flag(ls)
    _add_api_flags(ls)

    stop = sub.add_parser(
        "stop",
        help="stop a run (a hosted run goes through STOPPING first)",
        description="Stop a run: `stop <experimentId> <runId>`, or `stop --experiment NAME "
        "--run-id ID`.",
    )
    stop.add_argument("experiment_id", nargs="?")
    stop.add_argument("run_id", nargs="?")
    stop.add_argument("--experiment", help="the experiment's name instead of its id")
    stop.add_argument("--run-id", dest="run_id_flag", help="the run id, with --experiment")
    stop.add_argument("--service-name", help="narrows --experiment NAME to this agent service")
    stop.add_argument("--detail", help="why, stored on the run (up to 1024 characters)")
    _output_flag(stop)
    _add_api_flags(stop)

    delete = sub.add_parser(
        "delete",
        help="delete an experiment and its runs",
        description="Deletes the experiment and its runs; the records they wrote to your log "
        "group are kept. Fails while a run is RUNNING or STOPPING. Deleting an experiment that "
        "is not there succeeds.",
    )
    delete.add_argument(
        "experiment_id", help="the experiment's id (exp-...); a name is not accepted"
    )
    delete.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    _output_flag(delete)
    _add_api_flags(delete)

    delete_run = sub.add_parser(
        "delete-run",
        help="delete an ended run and its results",
        description="Deletes an ended run with its stored results and cases; the records it wrote "
        "to your log group are kept. Fails while the run is RUNNING or STOPPING. Deleting a run "
        "that is not there succeeds. A very large run may need the command repeated.",
    )
    delete_run.add_argument(
        "experiment_id", help="the experiment's id (exp-...); a name is not accepted"
    )
    delete_run.add_argument("run_id", help="the run's id")
    delete_run.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    _output_flag(delete_run)
    _add_api_flags(delete_run)

    update = sub.add_parser(
        "update",
        help="change an experiment's name, description or configuration",
        description="Changes what you pass and leaves the rest. The configuration is replaced in "
        "full: --execution-role-arn and --results-log-group go together, and leaving out "
        "--trace-log-group clears the trace log groups. The configuration can't change while a "
        "run is RUNNING or STOPPING. You need iam:PassRole on a new execution role.",
    )
    update.add_argument("experiment", help="the experiment's id or name")
    update.add_argument("--service-name", help="narrows a name to this agent service")
    update.add_argument("--name", help="the new name")
    update.add_argument("--description", help='the new description; "" clears it')
    update.add_argument("--execution-role-arn", help="the new execution role (a full config)")
    update.add_argument("--results-log-group", help="the new results log group (a full config)")
    update.add_argument(
        "--trace-log-group",
        action="append",
        help="a trace log group; repeat for several. Left out, the trace log groups are cleared",
    )
    update.add_argument(
        "--collect-trace-stats",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="turn trace stats on (or off with --no-collect-trace-stats) for the experiment's next "
        "runs. Alone, it keeps the rest of the configuration. Left out, a configuration change "
        "keeps the experiment's setting. On needs the two Trace stats statements on the execution "
        "role (docs/permissions.md); runs that already ended don't get them",
    )
    _output_flag(update)
    _add_api_flags(update)

    check = sub.add_parser(
        "check",
        help="check that a run has what it needs (read-only)",
        description="Checks credentials, the Experiments API, and, when given, the agent, the "
        "dataset and the service.name on the agent's spans. Read-only: nothing is created and "
        "the agent is not called. With --local, it checks a local run instead: the agent "
        "listening, the dataset file, and the agent's spans in .omni/traces.jsonl (CloudWatch "
        "isn't called). Exit 0 when ready, 3 when something needs fixing.",
    )
    check.add_argument("--agent-endpoint", help="an AgentCore Runtime ARN, an https URL or a spec")
    check.add_argument("--service-name", help="the service.name to look for on the agent's spans")
    check.add_argument("--dataset", help="agentcore:<datasetId>[@<version>], or a local file")
    check.add_argument(
        "--evaluators",
        help="comma-separated evaluator ids to check you can score with (client-side runs score "
        "with your credentials); left out, a built-in is checked when --agent-endpoint is given",
    )
    _output_flag(check)
    _add_api_flags(check)


def _add_agentcore_parsers(sub: argparse._SubParsersAction[_Parser]) -> None:
    """``agentcore-runtimes``, ``agentcore-datasets``, ``agentcore-evaluators``: list and get."""
    groups = (
        ("agentcore-runtimes", "AgentCore agent runtimes: the agents a run can call", "runtime"),
        ("agentcore-datasets", "AgentCore datasets: the cases a run uses", "dataset"),
        ("agentcore-evaluators", "AgentCore evaluators, built-in and your own", "evaluator"),
    )
    for command, about, noun in groups:
        group = sub.add_parser(
            command,
            help=f"{about} (read-only)",
            description=f"{about}. Read-only: calls AgentCore's control plane with your "
            "credentials and changes nothing.",
        )
        actions = group.add_subparsers(dest="action", required=True)
        ls = actions.add_parser("list", help=f"list the {noun}s in the region")
        ls.add_argument("--limit", type=int, help=f"show at most this many {noun}s")
        if noun == "evaluator":
            ls.add_argument("--type", dest="evaluator_type", metavar="TYPE",
                            help="only this evaluatorType, e.g. Builtin or Custom")  # fmt: skip
        get = actions.add_parser("get", help=f"show one {noun}")
        get.add_argument(noun, help=f"the {noun}'s id, ARN, or name when unique")
        if noun == "dataset":
            get.add_argument("--version", help="a published version (default: the draft)")
            get.add_argument("--examples", type=int, nargs="?", const=10, metavar="N",
                             help="also show the first N examples (default 10)")  # fmt: skip
        for parser in (ls, get):
            _output_flag(parser)
            parser.add_argument(
                "--region",
                help=f"the AgentCore region (or {ENV_REGION}, else your AWS profile's region, "
                f"else {DEFAULT_REGION})",
            )
            parser.add_argument("--profile", help="AWS profile for the caller's own credentials")


def _agentcore_resources(args: argparse.Namespace) -> resources.AgentCoreResources:
    region = args.region or os.environ.get(ENV_REGION) or _profile_region(args.profile)
    return resources.AgentCoreResources(
        resources.control_client(region or DEFAULT_REGION, args.profile)
    )


def _profile_region(profile: str | None) -> str | None:
    try:
        boto3: Any = importlib.import_module("boto3")
        return boto3.Session(profile_name=profile).region_name
    except Exception:  # noqa: BLE001 - no boto3 or no such profile: control_client says which
        return None


def _cmd_agentcore_runtimes(args: argparse.Namespace) -> int:
    reader = _agentcore_resources(args)
    if args.action == "list":
        if args.limit is not None and args.limit < 1:
            raise UsageError("--limit must be at least 1")
        found = reader.list_runtimes(args.limit)
        print(_json(found) if args.output == "json" else render.table(
            [resources.runtime_row(r) for r in found], "no runtimes"))  # fmt: skip
        return 0
    runtime = reader.get_runtime(args.runtime)
    print(_json(runtime) if args.output == "json" else "\n".join(resources.runtime_lines(runtime)))
    return 0


def _cmd_agentcore_datasets(args: argparse.Namespace) -> int:
    reader = _agentcore_resources(args)
    if args.action == "list":
        if args.limit is not None and args.limit < 1:
            raise UsageError("--limit must be at least 1")
        found = reader.list_datasets(args.limit)
        print(_json(found) if args.output == "json" else render.table(
            [resources.dataset_row(d) for d in found], "no datasets"))  # fmt: skip
        return 0
    if args.examples is not None and args.examples < 1:
        raise UsageError("--examples must be at least 1")
    dataset = reader.get_dataset(args.dataset, args.version)
    examples = (
        reader.dataset_examples(dataset["datasetId"], args.version, args.examples)
        if args.examples
        else None
    )
    if args.output == "json":
        print(_json(dataset if examples is None else {**dataset, "examples": examples}))
    else:
        print("\n".join(resources.dataset_lines(dataset, examples)))
    return 0


def _cmd_agentcore_evaluators(args: argparse.Namespace) -> int:
    reader = _agentcore_resources(args)
    if args.action == "list":
        if args.limit is not None and args.limit < 1:
            raise UsageError("--limit must be at least 1")
        found = reader.list_evaluators(args.limit, args.evaluator_type)
        print(_json(found) if args.output == "json" else render.table(
            [resources.evaluator_row(e) for e in found], "no evaluators"))  # fmt: skip
        return 0
    evaluator = reader.get_evaluator(args.evaluator)
    print(
        _json(evaluator)
        if args.output == "json"
        else "\n".join(resources.evaluator_lines(evaluator))
    )
    return 0


def _build_api(args: argparse.Namespace) -> ExperimentsApi:
    """The Experiments API client the flags describe: the .omni folder with --local."""
    if getattr(args, "local", False):
        return LocalExperimentsApi(workspace_root())
    return create_client(
        ClientSettings(
            endpoint_url=args.endpoint_url,
            region=args.region,
            profile=args.profile,
            service=args.api_service,
            model_dir=args.api_model_dir,
        )
    )


def _agentcore_region(args: argparse.Namespace) -> str | None:
    """One region for every AgentCore call: --agentcore-region, else the AgentCore Runtime ARN's
    region, else the Experiments API's --region. With a Runtime ARN, --agentcore-region must match
    its region: the agent and its spans are only there.

    Without one, AgentCore's clients fall back to the session's region or us-west-2, so a run
    would look for its dataset, spans and evaluators in the wrong place.
    """
    runtime_region = (
        arn_region(args.agent_endpoint) if args.agent_endpoint.startswith("arn:") else None
    )
    if args.agentcore_region:
        if runtime_region and args.agentcore_region != runtime_region:
            raise UsageError(
                f"--agentcore-region {args.agentcore_region} differs from the agent ARN's region "
                f"{runtime_region}; a Runtime agent is invoked, and its spans are, in its own region"
            )
        return str(args.agentcore_region)
    if runtime_region:
        return runtime_region
    return str(args.region) if args.region else None


def _agentcore_invoker(args: argparse.Namespace) -> AgentInvoker | None:
    """The AgentCore Runtime invoker when the CLI flags configure one, else None (the default)."""
    if not args.agent_endpoint.startswith("arn:"):
        if args.agent_qualifier or args.request_template:
            raise UsageError(
                "--agent-qualifier and --request-template apply to an AgentCore Runtime ARN"
            )
        return None
    template: Any = None
    if args.request_template:
        try:
            template = json.loads(args.request_template)
        except ValueError as exc:
            raise UsageError(f"--request-template is not JSON: {exc}") from exc
        if not isinstance(template, dict):
            raise UsageError("--request-template must be a JSON object")
    return AgentCoreRuntimeInvoker(
        args.agent_endpoint,
        qualifier=args.agent_qualifier,
        region=_agentcore_region(args),
        request_template=template,
        turn_timeout_seconds=args.turn_timeout_seconds,
    )


def format_text(result: RunResult) -> str:
    """Verdict first, then the failing cases.

    The text in ``result`` came from the service, so it is made safe to show first.
    """
    result = safe(result)
    if result.status == "STOPPING":
        head = "STOPPING: the run is being stopped and has not ended yet"
    elif result.status == "RUNNING":
        head = "RUNNING: the run has not ended yet"
    elif result.status != "COMPLETED":
        head = f"DID NOT FINISH ({result.status_reason or result.status})"
        if result.status_detail:
            head += f": {result.status_detail}"
        hint = late_failure_hint(result.status_reason, result.status_detail)
        if hint:
            head += f"\n{hint}"
    elif result.role == "CONTROL":
        head = "COMPLETED (a live control's run: compared with, never judged)"
    elif result.verdict is None:
        head = "COMPLETED (no rule: scores only, no verdict)"
    else:
        head = f"{result.verdict}: {result.verdict_reason or result.verdict_reason_code}"
    lines = [head, f"experiment {result.experiment_id}  run {result.run_id}"]
    if result.control_run_id:
        lines[-1] += f"  control {result.control_run_id}"
        lines += _control_comparison(result.checks)
    if result.failed_cases:
        lines.append("cases to look at:")
        lines += [
            f"  - {c.case_id}: {c.status}" + (f" ({c.status_reason})" if c.status_reason else "")
            for c in result.failed_cases
        ]
    return "\n".join(lines)


def _control_comparison(checks: list[JsonDict]) -> list[str]:
    """The checks that compare the run with its control: each vsControl gate and paired metric."""
    compared = [
        c
        for c in checks
        if "vsControl" in (c.get("bound") or {})
        or next(iter(c.get("metric") or {}), None) in PAIRED_METRICS
    ]
    if not compared:
        return ["compared with the control: nothing (the rule has no gate on the control)"]
    return ["compared with the control:"] + [f"  {render.check_line(c)}" for c in compared]


def _install_signal_handlers(stop: threading.Event) -> None:
    def handle(_signum: int, _frame: FrameType | None) -> None:
        if stop.is_set():
            raise KeyboardInterrupt  # second signal: exit now, without Stop
        stop.set()

    signal.signal(signal.SIGINT, handle)
    signal.signal(signal.SIGTERM, handle)


@contextlib.contextmanager
def _profile_env(profile: str | None) -> Iterator[None]:
    """Make ``--profile`` the AWS profile for the whole process, then put the old one back.

    The Experiments client takes the profile explicitly, but AgentCore's library builds its own
    boto3 clients (the dataset, the runner, the span query, ``Evaluate``) and reads the default
    credential chain. Without this, ``--profile`` reached only the Experiments API and the
    AgentCore calls failed with ``NoCredentialsError``.
    """
    if not profile:
        yield
        return
    previous = os.environ.get("AWS_PROFILE")
    os.environ["AWS_PROFILE"] = profile
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("AWS_PROFILE", None)
        else:
            os.environ["AWS_PROFILE"] = previous


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI. Nothing it prints, whatever its source, can carry a control character."""
    with protect():
        return _main(argv)


def _main(argv: Sequence[str] | None) -> int:
    args = build_parser().parse_args(argv)
    try:
        _apply_env_defaults(args, os.environ)
        _quiet_agentcore_logging()
        with _profile_env(getattr(args, "profile", None)):
            return _COMMANDS[args.command](args)
    except ExperimentsError as exc:
        # Text from the service or a library is shown on one line (see _terminal.py).
        print(f"error: {escape(str(exc))}", file=sys.stderr)
        if isinstance(exc, ApiError) and exc.run_note:
            print(f"note: {escape(exc.run_note)}", file=sys.stderr)
        if isinstance(exc, ApiError):
            # A role refusal can come from any call (a create as well as a start), so it is read
            # here when the call that failed set no hint of its own.
            hint = exc.hint or role_error_hint(exc.message)
            if hint:
                print(f"hint: {escape(hint)}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


def _agentcore_engine(args: argparse.Namespace) -> AgentCoreEngine:
    """The engine that runs the cases through AgentCore and scores them with Evaluate."""
    event_log_group: str = args.event_log_group or (
        runtime_event_log_group(args.agent_endpoint, args.agent_qualifier)
        if args.agent_endpoint.startswith("arn:")
        else SPANS_LOG_GROUP
    )
    region = _agentcore_region(args)
    if region is None:
        raise UsageError(
            "AgentCore scoring needs a region: pass --agentcore-region (or --region), or an "
            "AgentCore Runtime ARN as --agent-endpoint"
        )
    return AgentCoreEngine(
        region=region,
        event_log_group=event_log_group,
        evaluation_delay_seconds=_evaluation_delay(args),
        max_concurrent_scenarios=args.concurrency,
        span_timeout_seconds=DEFAULT_SPAN_TIMEOUT_SECONDS
        if args.span_timeout_seconds is None
        else args.span_timeout_seconds,
        progress=_print_progress,
    )


# Local spans land in .omni as the agent exports them (an OTel batch exporter's delay is 5 s), not
# after CloudWatch's ingestion, so local mode waits less before it scores.
LOCAL_EVALUATION_DELAY_SECONDS = 5


def _evaluation_delay(args: argparse.Namespace) -> int:
    if args.evaluation_delay is not None:
        return int(args.evaluation_delay)
    return LOCAL_EVALUATION_DELAY_SECONDS if args.local else DEFAULT_EVALUATION_DELAY_SECONDS


def _print_progress(message: str) -> None:
    print(f"[agentcore] {message}", file=sys.stderr, flush=True)


class _OneLine(logging.Formatter):
    """AgentCore's library logs a failed case with its whole traceback. The case's status says
    what happened, so the CLI shows the message alone."""

    # typing.override needs Python 3.12 and the package supports 3.10 (as in http_invoker.py).
    def format(  # pyrefly: ignore[missing-override-decorator]
        self, record: logging.LogRecord
    ) -> str:
        return f"[agentcore] {record.getMessage().splitlines()[0]}"


def _quiet_agentcore_logging() -> None:
    """Show AgentCore's warnings as one line each, without tracebacks (the CLI only)."""
    agentcore_logger = logging.getLogger("bedrock_agentcore")
    if any(isinstance(h.formatter, _OneLine) for h in agentcore_logger.handlers):
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_OneLine())
    handler.setLevel(logging.WARNING)
    agentcore_logger.addHandler(handler)
    agentcore_logger.propagate = False


def _cmd_run(args: argparse.Namespace) -> int:
    """``experiments run``: run a dataset against an agent and report it."""
    if getattr(args, "control_endpoint", None) is not None:
        if args.control is not None:
            raise UsageError(
                "--control and --control-endpoint are two controls (an earlier run, or another "
                "agent run now); pass one"
            )
        if not args.local:
            raise UsageError(CONTROL_TARGET_UNSUPPORTED)
    if args.local:
        return _cmd_run_local(args)
    missing = [
        f
        for f, v in (("--service-name", args.service_name), ("--environment", args.environment))
        if not v
    ]
    if missing:
        raise UsageError(f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} required")
    if args.code_evaluators or args.junit:
        raise UsageError("--evaluator and --junit go with --local")
    stop = threading.Event()
    api = _build_api(args)
    _install_signal_handlers(stop)
    rule: Any = args.rule
    extra = [e for e in (args.evaluators or "").split(",") if e]
    rule_ids = load_rule(rule).evaluator_ids if rule else []
    evaluator_ids = list(dict.fromkeys(rule_ids + extra))
    if not evaluator_ids:
        raise UsageError("pass --rule or --evaluators")
    engine = _agentcore_engine(args)
    agent_invoker = _agentcore_invoker(args)  # checks the flags that belong to a Runtime ARN
    start_note = (
        f"[agentcore] running the cases through AgentCore; their spans are scored with AgentCore "
        f"Evaluate {_evaluation_delay(args)}s after the last turn"
    )
    result = run_experiment(
        on_start=lambda: print(start_note, file=sys.stderr),
        dataset=args.dataset,
        agent_endpoint=args.agent_endpoint,
        service_name=args.service_name,
        environment=args.environment,
        api=api,
        engine=engine,
        agent_invoker=agent_invoker,
        turn_timeout_seconds=None if agent_invoker else args.turn_timeout_seconds,
        rule=rule,
        control=args.control,
        experiment=args.experiment,
        run_id=args.run_id,
        evaluators=extra or None,
        tags=_key_values(args.tag, "--tag"),
        metadata=_key_values(args.metadata, "--metadata"),
        description=args.description,
        concurrency=args.concurrency,
        results_log_group=args.results_log_group,
        trace_log_groups=args.trace_log_group,
        execution_role_arn=args.execution_role_arn,
        collect_trace_stats=args.collect_trace_stats,
        agent_version=args.agent_version,
        stop_event=stop,
    )
    if args.output == "json":
        print(json.dumps(asdict(result), default=str, indent=2))
    else:
        print(format_text(result))
        if args.collect_trace_stats and result.run_id:
            # The run was just reported, so its trace stats start now (SS-B27): say they're coming.
            print(render.trace_stats_pending_hint(result.experiment_id, result.run_id))
    return result.exit_code


def _cmd_run_local(args: argparse.Namespace) -> int:
    """``experiments run --local``: run against a local agent, score it, and keep the run in the
    workspace's .omni folder. The verdict is computed here; the Experiments service isn't called.

    Code evaluators score in-process. AgentCore evaluators (``--evaluator Builtin.Helpfulness``, or
    ``--evaluators``) score the agent's spans from .omni/traces.jsonl with AgentCore Evaluate,
    which needs AWS credentials."""
    root = workspace_root()
    if args.dataset.startswith("agentcore:"):
        raise UsageError(
            "local mode reads a dataset file in the workspace (.jsonl or .csv), not an AgentCore dataset"
        )
    if args.agent_endpoint.startswith("arn:"):
        raise UsageError(
            "local mode calls an agent over HTTP (http://localhost:<port>, or an HTTP-agent spec "
            "file), not an AgentCore Runtime ARN"
        )
    hosted_only = [
        flag
        for flag, value in (
            ("--execution-role-arn", args.execution_role_arn),
            ("--results-log-group", args.results_log_group),
            ("--trace-log-group", args.trace_log_group),
            ("--collect-trace-stats", args.collect_trace_stats),
            ("--agent-qualifier", args.agent_qualifier),
        )
        if value
    ]
    if hosted_only:
        raise UsageError(
            f"{', '.join(hosted_only)} need the Experiments service; leave them out with --local"
        )
    if args.run_id is not None and not is_safe_id(args.run_id):
        raise UsageError(
            f"--run-id {args.run_id!r}: in local mode a run id names a folder, so it starts with a "
            "letter or digit, then up to 127 letters, digits and _ . -"
        )
    dataset_path = inside_workspace(root, args.dataset)
    refs = list(args.code_evaluators or []) + [e for e in (args.evaluators or "").split(",") if e]
    if not refs:
        raise UsageError(
            "pass --evaluator with --local: a code evaluator (path/to/file.py:Class) or an "
            "AgentCore evaluator id (Builtin.Helpfulness)"
        )
    agentcore_ids = list(dict.fromkeys(r for r in refs if local_run.is_agentcore_evaluator(r)))
    evaluators = [
        local_run.load_code_evaluator(root, r)
        for r in refs
        if not local_run.is_agentcore_evaluator(r)
    ]
    rule: Any = args.rule
    rule_path = None
    if rule and not rule.lstrip().startswith("{"):
        rule_path = inside_workspace(root, rule)
        rule = str(rule_path)
    loaded_rule = load_rule(rule) if rule else None
    local_run.check_rule_evaluators(
        loaded_rule.evaluator_ids if loaded_rule else [], evaluators, agentcore_ids
    )
    spec = _local_agent_spec(root, args.agent_endpoint, "--agent-endpoint")
    local_run.check_agent_reachable(local_run.agent_url(spec))
    control_spec = None
    if args.control_endpoint is not None:
        control_spec = _local_agent_spec(root, args.control_endpoint, "--control-endpoint")
        local_run.check_agent_reachable(
            local_run.agent_url(control_spec, "--control-endpoint"), what="control agent"
        )
    context: JsonDict = {
        "dataset": {"path": str(dataset_path), "contentHash": local_run.file_hash(dataset_path)},
        "evaluators": [e.describe() for e in evaluators]
        + [{"evaluatorId": i, "kind": "agentcore"} for i in agentcore_ids],
    }
    if rule_path is not None:
        context["rule"] = {"path": str(rule_path), "contentHash": local_run.file_hash(rule_path)}
    api = LocalExperimentsApi(root, context=context)
    print(f"[local] workspace {root}", file=sys.stderr)
    print(f"[local] dataset {dataset_path}", file=sys.stderr)
    for e in evaluators:
        print(f"[local] evaluator {e.evaluator_id}: {e.ref} (code) ready", file=sys.stderr)

    stop = threading.Event()
    _install_signal_handlers(stop)
    total = len(load_local_dataset(str(dataset_path)).cases)
    # Each agent's spec is read now, so a bad one stops the run before anything is written.
    invoker: AgentInvoker = HttpInvoker(_local_agent(args, spec))
    control_invoker: AgentInvoker | None = (
        HttpInvoker(_local_agent(args, control_spec)) if control_spec is not None else None
    )
    region = _local_agentcore_region(args, root, agentcore_ids) if agentcore_ids else None
    # With a control agent each agent's progress names it; each gets its own engine, so its
    # turns' traces and sessions are its own.
    label = "target" if control_spec is not None else None
    engine, invoker = _local_engine(
        args, root, evaluators, region, invoker, total, label, _shown_endpoint(spec)
    )
    live_control = None
    if control_spec is not None and control_invoker is not None:
        control_engine, control_invoker = _local_engine(
            args,
            root,
            evaluators,
            region,
            control_invoker,
            total,
            "control",
            _shown_endpoint(control_spec),
        )
        live_control = LiveControl(control_spec, control_engine, control_invoker)
    result = run_experiment(
        dataset=str(dataset_path),
        agent_endpoint=spec,
        service_name=args.service_name or "local",
        environment=args.environment or "local",
        api=api,
        engine=engine,
        agent_invoker=invoker,
        rule=rule,
        control=args.control,
        live_control=live_control,
        experiment=args.experiment,
        run_id=args.run_id,
        evaluators=[e.evaluator_id for e in evaluators] + agentcore_ids,
        tags=_key_values(args.tag, "--tag"),
        metadata=_key_values(args.metadata, "--metadata"),
        description=args.description,
        concurrency=args.concurrency,
        agent_version=args.agent_version,
        # One case per write, so a reader of the .omni folder sees each case as it ends.
        batch_size=1,
        stop_event=stop,
    )
    if live_control is not None and result.control_run_id is not None:
        _print_local_control(api, result.experiment_id, result.control_run_id)
    run_dir = api.run_dir(result.experiment_id, result.run_id)
    print(f"[local] run written to {run_dir}", file=sys.stderr)
    if args.junit:
        local_run.write_junit(
            Path(args.junit).resolve(),
            result,
            api.cases(result.experiment_id, result.run_id),
            args.experiment or result.experiment_id,
        )
    if args.output == "json":
        print(json.dumps(asdict(result), default=str, indent=2))
    else:
        text = format_text(result)
        if result.verdict is not None:
            # The verdict is this SDK's, from the service's rules: say so wherever it shows.
            first, _, rest = text.partition("\n")
            text = f"{first} (local)" + (f"\n{rest}" if rest else "")
        print(text)
    return result.exit_code


def _local_agent_spec(root: Path, value: str, flag: str) -> str:
    """An agent for local mode: a URL as it is, or a spec file's path in the workspace."""
    if value.startswith("arn:"):
        raise UsageError(
            f"{flag}: local mode calls an agent over HTTP (http://localhost:<port>, or an "
            "HTTP-agent spec file), not an AgentCore Runtime ARN"
        )
    return (
        value if value.startswith(("http://", "https://")) else str(inside_workspace(root, value))
    )


def _local_agent(args: argparse.Namespace, spec: str) -> HttpAgentSpec:
    """The agent's HTTP spec, with ``--turn-timeout-seconds`` when given."""
    agent_spec = load_http_agent_spec(spec)
    if args.turn_timeout_seconds is not None:
        agent_spec = replace(
            agent_spec, timeout_seconds=check_turn_timeout(args.turn_timeout_seconds)
        )
    return agent_spec


def _shown_endpoint(spec: str) -> str:
    """An agent as the progress lines name it: a URL without userinfo or query, or a spec's path."""
    return sanitize_endpoint(spec) if spec.startswith(("http://", "https://")) else spec


def _print_local_control(api: LocalExperimentsApi, experiment_id: str, control_run_id: str) -> None:
    """How the control agent's run ended, before the target's verdict."""
    try:
        control = api.get_experiment_run(experimentId=experiment_id, runId=control_run_id)["run"]
    except ExperimentsError:
        return
    pass_rate = (control.get("summary") or {}).get("passRate")
    line = f"[local] control: run {control_run_id} {control['status']}"
    if control.get("statusReason"):
        line += f" ({control['statusReason']})"
    if isinstance(pass_rate, (int, float)):
        line += f", pass rate {round(pass_rate * 100)}%"
    print(escape(line), file=sys.stderr)


def _local_engine(
    args: argparse.Namespace,
    root: Path,
    evaluators: list[local_run.CodeEvaluator],
    region: str | None,
    invoker: AgentInvoker,
    total: int,
    label: str | None,
    endpoint: str,
) -> tuple[local_run.ProgressEngine, AgentInvoker]:
    """One agent's engine, printing its progress, and the invoker to call it with. With AgentCore
    evaluators (``region`` set) the engine reads the agent's spans from .omni."""
    engine: Any
    if region is not None:
        engine, invoker = _local_agentcore_engine(args, root, evaluators, region, invoker)
    else:
        engine = InProcessEngine(
            local_run.CombinedEvaluator(evaluators), concurrency=args.concurrency
        )
    progress = local_run.ProgressEngine(
        engine,
        total,
        lambda line: print(escape(line), file=sys.stderr, flush=True),
        label=label,
        endpoint=endpoint,
    )
    return progress, invoker


def _local_agentcore_region(args: argparse.Namespace, root: Path, agentcore_ids: list[str]) -> str:
    """Check the AWS credentials AgentCore evaluators need, once for the run, and say where the
    agent's spans are read from. Returns AgentCore's region."""
    if not (root / ".omni" / "traces.jsonl").is_file():
        print(
            "[local] no .omni/traces.jsonl yet: AgentCore evaluators score the agent's spans, so the "
            "agent must send them to the CloudWatch Omni extension's collector (the OTEL settings in .env.omni)",
            file=sys.stderr,
        )
    # --agentcore-region, else the AWS session's region (as boto3 finds it: AWS_DEFAULT_REGION,
    # the profile), else us-east-1. Not --region: that is the Experiments API's, defaulted for it.
    region = args.agentcore_region or local_run.session_region(args.profile) or "us-east-1"
    caller = local_run.check_aws_credentials(region, args.profile)
    print(f"[local] AWS credentials: {caller}", file=sys.stderr)
    print(
        f"[local] AgentCore evaluators {', '.join(agentcore_ids)}: the agent's spans in "
        f".omni/traces.jsonl are scored with AgentCore Evaluate ({region}), "
        f"{_evaluation_delay(args)}s after the last turn",
        file=sys.stderr,
    )
    return str(region)


def _local_agentcore_engine(
    args: argparse.Namespace,
    root: Path,
    evaluators: list[local_run.CodeEvaluator],
    region: str,
    invoker: AgentInvoker,
) -> tuple[AgentCoreEngine, AgentInvoker]:
    """An AgentCore engine that reads the agent's spans from .omni instead of CloudWatch.

    The code evaluators score in-process beside it. Returns the invoker to use: it notes each
    turn's trace id, which is how the session's spans are found. Each agent gets its own: its
    sessions' traces are only its own turns'."""
    traces = SessionTraces()
    wait = (
        DEFAULT_SPAN_WAIT_SECONDS
        if args.span_timeout_seconds is None
        else args.span_timeout_seconds
    )
    collector = OmniSpanCollector(root / ".omni", traces, max_wait_seconds=check_span_timeout(wait))
    engine = AgentCoreEngine(
        region=region,
        evaluation_delay_seconds=_evaluation_delay(args),
        max_concurrent_scenarios=args.concurrency,
        local_evaluator=local_run.CombinedEvaluator(evaluators) if evaluators else None,
        local_evaluator_ids=[e.evaluator_id for e in evaluators],
        span_collector=collector,
        progress=_print_progress,
    )
    return engine, TraceRecordingInvoker(invoker, traces)


# ------------------------------------------------------------------ hosted runs


def _json(value: object) -> str:
    return json.dumps(value, default=str, indent=2)


def _request_template(raw: str | None) -> str | None:
    """The hosted run's per-turn request, checked to be a JSON object (AgentCore checks the rest)."""
    if raw is None:
        return None
    try:
        parsed: Any = json.loads(raw)
    except ValueError as exc:
        raise UsageError(f"--request-template is not JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise UsageError("--request-template must be a JSON object")
    return raw


def _progress_printer(label: str = "hosted run") -> Any:
    """Print a hosted run's status to stderr whenever it changes, not on every poll."""
    last: list[str] = []

    def show(run: JsonDict) -> None:
        run = safe(run)
        line = f"{run['status']}"
        progress = render.progress_line(run)
        if progress:
            line += f": {progress}"
        if not last or last[-1] != line:
            last.append(line)
            print(f"[{label} {run['runId']}] {line}", file=sys.stderr)

    return show


def _control_line(control: JsonDict, prefix: str = "[hosted run] ") -> str:
    """How a live control's run stands (or ended), beside the run's verdict."""
    control = safe(control)
    line = f"{prefix}live control: run {control['runId']} {control['status']}"
    if control.get("statusReason"):
        line += f" ({control['statusReason']})"
    pass_rate = (control.get("summary") or {}).get("passRate")
    if isinstance(pass_rate, (int, float)):
        line += f", pass rate {round(pass_rate * 100)}%"
    return line


def _print_result(
    args: argparse.Namespace,
    result: RunResult,
    run: JsonDict | None,
    *,
    trace_stats: bool = False,
) -> None:
    if args.output == "json":
        print(_json({**asdict(result), "run": run} if run is not None else asdict(result)))
        return
    if run is not None and run.get("role") == "CONTROL" and run.get("targetRunId"):
        print(
            escape(
                f"[hosted run] {result.run_id} is the live control of run {run['targetRunId']}; "
                f"the verdict is that run's: experiments wait {result.experiment_id} "
                f"{run['targetRunId']}"
            ),
            file=sys.stderr,
        )
    print(format_text(result))
    if run is not None:
        print("\n".join(render.run_lines(run)))
        if trace_stats and not run.get("traceStats"):
            # The run ended before its trace stats were started (SS-B27): say they're coming.
            print(render.trace_stats_pending_hint(result.experiment_id, result.run_id))


def _wait_and_print(
    args: argparse.Namespace,
    api: ExperimentsApi,
    experiment_id: str,
    run_id: str,
    *,
    trace_stats: bool = False,
) -> int:
    stop = threading.Event()
    _install_signal_handlers(stop)
    seen: list[JsonDict] = []
    seen_control: list[JsonDict] = []
    show = _progress_printer()
    show_control = _progress_printer("live control")

    def on_poll(run: JsonDict) -> None:
        seen[:] = [run]
        show(run)

    def on_control_poll(control: JsonDict) -> None:
        seen_control[:] = [control]
        show_control(control)

    result = wait_for_run(
        api,
        experiment_id,
        run_id,
        poll_seconds=args.poll_seconds,
        timeout_seconds=args.timeout_seconds,
        stop=stop,
        on_poll=on_poll,
        on_control_poll=on_control_poll,
    )
    control = seen_control[0] if seen_control else None
    if control is not None and args.output == "json":
        # The live control's run beside the run, as `run --local --control-endpoint` keeps both.
        print(_json({**asdict(result), "run": seen[0] if seen else None, "control_run": control}))
        return result.exit_code
    if control is not None:
        print(_control_line(control), file=sys.stderr)
    _print_result(args, result, seen[0] if seen else None, trace_stats=trace_stats)
    return result.exit_code


def _hosted_create(args: argparse.Namespace) -> HostedCreate | None:
    """The create arguments of ``start``, or None when none were given (the experiment must exist)."""
    given = {
        "--environment": args.environment,
        "--trace-log-group": args.trace_log_group,
        "--execution-role-arn": args.execution_role_arn,
    }
    if not any(given.values()):
        return None
    needed = {
        "--service-name": args.service_name,
        "--environment": args.environment,
        "--trace-log-group": args.trace_log_group,
    }
    missing = [flag for flag, value in needed.items() if not value]
    if missing:
        raise UsageError("to create the experiment, start also needs " + ", ".join(missing))
    return HostedCreate(
        service_name=args.service_name,
        environment=args.environment,
        trace_log_groups=list(args.trace_log_group),
        evaluators=[],  # the run's, given to start_run
        results_log_group=args.results_log_group,
        execution_role_arn=args.execution_role_arn,
        collect_trace_stats=args.collect_trace_stats,
    )


def _cmd_start(args: argparse.Namespace) -> int:
    """``experiments start``: ask the service to run a dataset against the experiment's agent."""
    # Before the call that starts anything: a bad --poll-seconds must not leave a run behind.
    check_wait_settings(args.poll_seconds, args.timeout_seconds)
    extra = [e for e in (args.evaluators or "").split(",") if e]
    if not args.rule and not extra:
        raise UsageError(
            "pass --rule or --evaluators: the run declares the evaluators it is scored with"
        )
    create = _hosted_create(args)
    api = _build_api(args)
    started: StartedRun = start_run(
        api,
        experiment=args.experiment,
        agent_endpoint=args.agent_endpoint,
        dataset=args.dataset,
        dataset_name=args.dataset_name,
        service_name=args.service_name,
        rule=args.rule,
        evaluators=extra or None,
        metadata=_key_values(args.metadata, "--metadata"),
        description=args.description,
        request_template=_request_template(args.request_template),
        create=create,
        collect_trace_stats=args.collect_trace_stats,
        control=args.control,
        control_endpoint=args.control_endpoint,
    )
    if started.created:
        print(
            f"[hosted run] created experiment {escape(started.experiment_id)} ({args.experiment})",
            file=sys.stderr,
        )
    print(
        f"[hosted run] started {escape(started.run_id)} in experiment "
        f"{escape(started.experiment_id)}",
        file=sys.stderr,
    )
    live_control = live_control_run_id(started.run)
    if live_control is not None:
        print(
            f"[hosted run] its live control runs as {escape(live_control)}",
            file=sys.stderr,
        )
    if args.wait:
        # The experiment as start_run found or created it: no extra call, so no extra permission.
        collects = bool(dataset_config(started.experiment).get("collectTraceStats"))
        return _wait_and_print(
            args, api, started.experiment_id, started.run_id, trace_stats=collects
        )
    if args.output == "json":
        print(_json({"experiment_id": started.experiment_id, "run_id": started.run_id,
                     "status": started.run["status"],
                     "control_run_id": started.run.get("controlRunId")}))  # fmt: skip
    else:
        experiment_id, run_id = escape(started.experiment_id), escape(started.run_id)
        compared = ""
        if started.run.get("controlRunId"):
            compared = f"compared with run {escape(str(started.run['controlRunId']))}"
            compared += " (its live control)\n" if live_control else "\n"
        print(
            f"started run {run_id} in experiment {experiment_id} "
            f"({escape(str(started.run['status']))})\n"
            f"{compared}"
            f"wait for it:  experiments wait {experiment_id} {run_id}\n"
            f"stop it:      experiments stop {experiment_id} {run_id}"
        )
    return 0


def _cmd_wait(args: argparse.Namespace) -> int:
    """``experiments wait``: wait for a hosted run and exit on its verdict."""
    return _wait_and_print(args, _build_api(args), args.experiment_id, args.run_id)


# ---------------------------------------------------------------- management


def _cmd_get(args: argparse.Namespace) -> int:
    api = _build_api(args)
    experiment = manage.find_experiment(api, args.experiment_id, args.service_name)
    experiment_id = str(experiment["experimentId"])
    if args.run_id:
        run = manage.get_run(api, experiment_id, args.run_id)
        result = _to_result(run, experiment, [])
        if args.output == "json":
            print(_json(run))
        else:
            print(format_text(result))
            print("\n".join(render.run_lines(run)))
            live_control = live_control_run_id(run)
            if live_control is not None:
                # How the live control's run stands: the run's verdict is against it.
                try:
                    control = manage.get_run(api, experiment_id, live_control)
                except ApiError:
                    pass  # deleted, or not readable: the run's own details are already shown
                else:
                    print(_control_line(control, prefix=""))
        return 0
    print(
        _json(experiment)
        if args.output == "json"
        else "\n".join(render.experiment_lines(experiment))
    )
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    if args.limit is not None and args.limit < 1:
        raise UsageError("--limit must be at least 1")
    if args.experiment_id and not is_experiment_id(args.experiment_id):
        # `experiments list agentcore-runtimes` reads as "list runtimes"; the verb goes last.
        hint = (
            f"; did you mean `experiments {args.experiment_id} list`?"
            if args.experiment_id in _COMMANDS
            else "; `experiments list` shows the ids"
        )
        raise UsageError(
            f"list takes an experiment id (exp-...) to list its runs, not {args.experiment_id!r}"
            + hint
        )
    api = _build_api(args)
    if args.experiment_id:
        if args.service_name:
            raise UsageError(
                "--service-name filters experiments; it does not apply to the runs of one experiment"
            )
        runs = manage.list_runs(api, args.experiment_id, limit=args.limit)
        print(_json(runs) if args.output == "json" else render.table(
            [render.run_row(r) for r in runs], "no runs"))  # fmt: skip
        return 0
    experiments = manage.list_experiments(
        api,
        service_name=args.service_name,
        limit=args.limit,
    )
    print(_json(experiments) if args.output == "json" else render.table(
        [render.experiment_row(e) for e in experiments], "no experiments"))  # fmt: skip
    return 0


def _cmd_stop(args: argparse.Namespace) -> int:
    by_name = args.experiment is not None or args.run_id_flag is not None
    if by_name == (args.experiment_id is not None):
        raise UsageError("pass either `<experimentId> <runId>` or `--experiment NAME --run-id ID`")
    if by_name:
        if not (args.experiment and args.run_id_flag) or args.run_id is not None:
            raise UsageError("`--experiment` and `--run-id` go together")
        experiment, run_id = args.experiment, args.run_id_flag
    else:
        if args.run_id is None:
            raise UsageError("`stop` needs a run id after the experiment id")
        experiment, run_id = args.experiment_id, args.run_id
    api = _build_api(args)
    run = manage.stop_run(
        api,
        experiment=experiment,
        run_id=run_id,
        service_name=args.service_name,
        detail=args.detail,
    )
    if args.output == "json":
        print(_json(run))
    else:
        shown = safe(run)
        print(f"run {shown['runId']} is {shown['status']}")
        if run["status"] == "STOPPING":
            print(
                f"AgentCore has to stop first; follow it with "
                f"`experiments wait {shown['experimentId']} {shown['runId']}`"
            )
    return 0


def _confirm_delete(args: argparse.Namespace, experiment: JsonDict) -> bool:
    if args.yes:
        return True
    if not sys.stdin.isatty():
        raise UsageError(
            "delete needs --yes when there is no terminal to ask on "
            f"(it would delete {experiment.get('name') or experiment['experimentId']} "
            f"and its {experiment.get('runCount', 0)} run(s))"
        )
    answer = input(
        f"Delete experiment {escape(str(experiment.get('name') or ''))} "
        f"({escape(str(experiment['experimentId']))}) "
        f"and its {experiment.get('runCount', 0)} run(s)? [y/N] "
    )
    return answer.strip().lower() in ("y", "yes")


def _cmd_delete(args: argparse.Namespace) -> int:
    # An id only. Deleting cannot be undone and --yes skips the prompt, so a name is not guessed
    # at: a mistyped one would otherwise look like an experiment that is already gone.
    if not is_experiment_id(args.experiment_id):
        raise UsageError(
            f"delete takes an experiment id (exp-...), not {args.experiment_id!r}; "
            "`experiments list` shows the ids"
        )
    api = _build_api(args)
    existing = manage.get_experiment_or_none(api, args.experiment_id)
    if existing is None:
        message = f"experiment {args.experiment_id} does not exist; nothing to delete"
        print(
            _json({"deleted": False, "experiment_id": args.experiment_id})
            if args.output == "json"
            else message
        )
        return 0
    if not _confirm_delete(args, existing):
        print("not deleted", file=sys.stderr)
        return 1
    manage.delete_experiment(api, args.experiment_id)
    if args.output == "json":
        print(_json({"deleted": True, "experiment_id": args.experiment_id}))
    else:
        print(f"deleted experiment {args.experiment_id}")
    return 0


def _confirm_delete_run(args: argparse.Namespace, also: str) -> bool:
    if args.yes:
        return True
    if not sys.stdin.isatty():
        raise UsageError(
            "delete-run needs --yes when there is no terminal to ask on "
            f"(it would delete run {args.run_id} of experiment {args.experiment_id}{also} "
            "and its results)"
        )
    answer = input(
        f"Delete run {escape(args.run_id)} of experiment {escape(args.experiment_id)}"
        f"{escape(also)} and its results? [y/N] "
    )
    return answer.strip().lower() in ("y", "yes")


def _cmd_delete_run(args: argparse.Namespace) -> int:
    # Ids only, like `delete`: a name is not guessed at for something that cannot be undone.
    if not is_experiment_id(args.experiment_id):
        raise UsageError(
            f"delete-run takes an experiment id (exp-...), not {args.experiment_id!r}; "
            "`experiments list` shows the ids"
        )
    api = _build_api(args)
    ids = {"experiment_id": args.experiment_id, "run_id": args.run_id}
    run = manage.get_run_or_none(api, args.experiment_id, args.run_id)
    if run is None:
        print(
            _json({"deleted": False, **ids})
            if args.output == "json"
            else f"run {safe(args.run_id)} does not exist; nothing to delete"
        )
        return 0
    # A run's live control goes with it, as the service deletes it.
    live_control = run.get("controlRunId") if "target" in (run.get("control") or {}) else None
    also = f" with its live control's run {live_control}" if live_control else ""
    if not _confirm_delete_run(args, also):
        print("not deleted", file=sys.stderr)
        return 1
    manage.delete_run(api, args.experiment_id, args.run_id)
    if args.output == "json":
        print(_json({"deleted": True, **ids}))
    else:
        print(f"deleted run {safe(args.run_id)} of experiment {args.experiment_id}{safe(also)}")
    return 0


def _cmd_update(args: argparse.Namespace) -> int:
    api = _build_api(args)
    experiment = manage.update_experiment(
        api,
        args.experiment,
        service_name=args.service_name,
        name=args.name,
        description=args.description,
        execution_role_arn=args.execution_role_arn,
        results_log_group=args.results_log_group,
        trace_log_groups=args.trace_log_group,
        collect_trace_stats=args.collect_trace_stats,
    )
    print(
        _json(experiment)
        if args.output == "json"
        else "\n".join(render.experiment_lines(experiment))
    )
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    """``experiments check``: is everything a run needs in place? With --local, a local run."""
    evaluators = [e.strip() for e in (args.evaluators or "").split(",") if e.strip()]
    if args.local:
        report = check_module.run_local_checks(
            workspace_root(),
            agent_endpoint=args.agent_endpoint,
            service_name=args.service_name,
            dataset=args.dataset,
            evaluators=evaluators,
            profile=args.profile,
        )
        return _print_check_report(args, report)
    # The endpoint the check calls: --endpoint-url, else the region's.
    label = args.endpoint_url or default_endpoint(args.region or DEFAULT_REGION)
    report = check_module.run_checks(
        api_factory=lambda: _build_api(args),
        api_label=label,
        region=args.region,
        agent_endpoint=args.agent_endpoint,
        service_name=args.service_name,
        dataset=args.dataset,
        evaluators=evaluators,
    )
    return _print_check_report(args, report)


def _print_check_report(args: argparse.Namespace, report: check_module.CheckReport) -> int:
    if args.output == "json":
        print(
            _json(
                {
                    "ready": report.ok,
                    "checks": [asdict(c) for c in report.checks],
                    "next_command": report.next_command,
                }
            )
        )
    else:
        print(check_module.format_report(report))
    return 0 if report.ok else EXIT_USAGE


_COMMANDS = {
    "check": _cmd_check,
    "run": _cmd_run,
    "start": _cmd_start,
    "wait": _cmd_wait,
    "get": _cmd_get,
    "list": _cmd_list,
    "stop": _cmd_stop,
    "delete": _cmd_delete,
    "delete-run": _cmd_delete_run,
    "update": _cmd_update,
    "agentcore-runtimes": _cmd_agentcore_runtimes,
    "agentcore-datasets": _cmd_agentcore_datasets,
    "agentcore-evaluators": _cmd_agentcore_evaluators,
}


if __name__ == "__main__":
    sys.exit(main())
