# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""What an experiment tests (its target definition), and which version of it a run tests.

The API keeps the two apart. ``CreateExperiment`` fixes ``target.definition``, one of:

- ``agentCoreRuntime: {runtimeArn}``: an AgentCore Runtime;
- ``httpsEndpoint: {baseUrl}``: a service behind HTTPS;
- ``custom: {}``: anything else (reported runs only).

Each run then names a ``target`` of the same kind (the service refuses another kind with
``TARGET_MISMATCH``):

- ``agentCoreRuntime: {endpointArn, version?, requestTemplate?}``: an endpoint of that runtime;
- ``httpsEndpoint: {url, version?}``: a URL of that service;
- ``custom: {version?, endpoint?}``: a label for what was tried.

The SDK keeps one ``--agent-endpoint`` and derives both from it:

- An AgentCore Runtime ARN, plain (``...:runtime/<id>``) or an endpoint's
  (``...:runtime/<id>/runtime-endpoint/<name>``), gives the runtime ARN (the endpoint suffix
  removed) and the endpoint ARN. A plain runtime ARN means the endpoint the invoker calls: its
  qualifier, else AgentCore's ``DEFAULT`` endpoint.
- An https URL gives ``baseUrl``, the URL's origin (scheme, host and port: no userinfo, path,
  query or fragment), and the run's ``url`` (userinfo and query removed).
- Anything else, including an ``http://`` URL to a local agent, is ``custom``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import urlsplit, urlunsplit

from omni_experiments.errors import UsageError

if TYPE_CHECKING:
    from omni_experiments.types import JsonDict

AGENTCORE_RUNTIME = "agentCoreRuntime"
LAMBDA = "lambda"
HTTPS_ENDPOINT = "httpsEndpoint"
CUSTOM = "custom"

# AgentCore's own name for the endpoint a runtime gets when it is created.
DEFAULT_ENDPOINT_NAME = "DEFAULT"
_ENDPOINT_SEPARATOR = "/runtime-endpoint/"
# The service's check on agentCoreRuntime.runtimeArn.
_RUNTIME_ARN = re.compile(
    r"arn:aws[a-z-]*:bedrock-agentcore:[a-z0-9-]+:\d{12}:runtime/[A-Za-z0-9_-]+"
)
# The API's limits on the strings a target carries.
_VERSION_MAX = 128
_ENDPOINT_MAX = 2048


def is_agentcore_arn(value: str) -> bool:
    """An AgentCore ARN of any kind: the SDK treats it as a Runtime agent."""
    return value.startswith("arn:") and ":bedrock-agentcore:" in value


def split_runtime_arn(arn: str) -> tuple[str, str | None]:
    """``(runtimeArn, endpoint name or None)`` from a runtime ARN or a runtime endpoint ARN."""
    runtime_arn, separator, name = arn.partition(_ENDPOINT_SEPARATOR)
    if not _RUNTIME_ARN.fullmatch(runtime_arn) or (separator and (not name or "/" in name)):
        raise UsageError(
            f"{arn!r} is not an AgentCore Runtime ARN "
            "(arn:aws:bedrock-agentcore:<region>:<account>:runtime/<id>[/runtime-endpoint/<name>])"
        )
    return runtime_arn, (name if separator else None)


def runtime_endpoint_arn(arn: str, qualifier: str | None = None) -> tuple[str, str]:
    """``(runtimeArn, endpointArn)`` for a runtime or runtime endpoint ARN.

    A plain runtime ARN names the ``qualifier`` endpoint, else ``DEFAULT`` (the endpoint
    ``InvokeAgentRuntime`` calls without a qualifier). An endpoint ARN and a different qualifier
    name two endpoints, so they are refused.
    """
    runtime_arn, name = split_runtime_arn(arn)
    if name and qualifier and name != qualifier:
        raise UsageError(
            f"{arn!r} names endpoint {name!r} but the qualifier is {qualifier!r}; give one of them"
        )
    endpoint = name or qualifier or DEFAULT_ENDPOINT_NAME
    return runtime_arn, f"{runtime_arn}{_ENDPOINT_SEPARATOR}{endpoint}"


def endpoint_belongs_to(endpoint_arn: str, runtime_arn: str) -> bool:
    """The service's rule: ``<runtimeArn>/runtime-endpoint/<name>``, the name non-empty with no ``/``."""
    prefix = runtime_arn + _ENDPOINT_SEPARATOR
    name = endpoint_arn[len(prefix) :]
    return endpoint_arn.startswith(prefix) and bool(name) and "/" not in name


def https_origin(url: str) -> str:
    """The origin of an https URL, ``https://host[:port]``: the experiment's ``baseUrl``."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    netloc = f"[{host}]" if ":" in host else host
    if parts.port:
        netloc += f":{parts.port}"
    return f"https://{netloc}"


def _is_https(url: str) -> bool:
    try:
        parts = urlsplit(url)
        return parts.scheme.lower() == "https" and bool(parts.hostname) and parts.port != 0
    except ValueError:  # a malformed port or IPv6 host
        return False


def _check_version(version: str | None) -> None:
    if version is not None and not 1 <= len(version) <= _VERSION_MAX:
        raise UsageError(f"the agent version must be 1 to {_VERSION_MAX} characters")


@dataclass(frozen=True)
class Target:
    """A target definition for ``CreateExperiment`` and the run's ``target``, of the same kind."""

    definition: JsonDict  # TargetDefinition: one member
    config: JsonDict  # TargetConfig: the same member

    @property
    def kind(self) -> str:
        return next(iter(self.definition))

    def as_custom(self) -> Target:
        """The same run as a ``custom`` target: its version, and its endpoint ARN or URL as the endpoint."""
        body: JsonDict = next(iter(self.config.values()))
        run: JsonDict = {}
        if body.get("version"):
            run["version"] = body["version"]
        endpoint = next((body[k] for k in ("endpointArn", "url", "endpoint") if body.get(k)), None)
        if endpoint:
            run["endpoint"] = _without_secrets(str(endpoint))
        return Target({CUSTOM: {}}, {CUSTOM: run})


def _without_secrets(value: str) -> str:
    """An absolute URL without userinfo, query or fragment; anything else as it is."""
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError:
        return value
    if not (parts.scheme and parts.netloc):
        return value
    host = parts.hostname or ""
    netloc = f"[{host}]" if ":" in host else host
    if port:
        netloc += f":{port}"
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def reported_target(
    endpoint: str, *, recorded: str, version: str | None = None, qualifier: str | None = None
) -> Target:
    """The target of a run this process runs and reports.

    ``endpoint`` is ``--agent-endpoint`` as given; ``recorded`` is what the run records of it
    (an https URL with its userinfo and query removed, or ``endpoint`` itself); ``qualifier`` is
    the Runtime invoker's endpoint, when it has one.
    """
    _check_version(version)
    if is_agentcore_arn(endpoint):
        runtime_arn, endpoint_arn = runtime_endpoint_arn(endpoint, qualifier)
        run: JsonDict = {"endpointArn": endpoint_arn}
        if version:
            run["version"] = version
        return Target({AGENTCORE_RUNTIME: {"runtimeArn": runtime_arn}}, {AGENTCORE_RUNTIME: run})
    if _is_https(recorded):
        run = {"url": recorded}
        if version:
            run["version"] = version
        return Target({HTTPS_ENDPOINT: {"baseUrl": https_origin(recorded)}}, {HTTPS_ENDPOINT: run})
    run = {}
    if version:
        run["version"] = version
    if recorded:
        if len(recorded) > _ENDPOINT_MAX:
            raise UsageError(f"the agent endpoint must be at most {_ENDPOINT_MAX} characters")
        run["endpoint"] = _without_secrets(recorded)
    return Target({CUSTOM: {}}, {CUSTOM: run})


def hosted_target(endpoint: str, request_template: str | None = None) -> Target:
    """The target of a hosted run: an AgentCore Runtime endpoint, and the per-turn request.

    No version is sent: the service reads it from the endpoint when the run starts.
    """
    runtime_arn, endpoint_arn = runtime_endpoint_arn(endpoint)
    run: JsonDict = {"endpointArn": endpoint_arn}
    if request_template is not None:
        run["requestTemplate"] = request_template
    return Target({AGENTCORE_RUNTIME: {"runtimeArn": runtime_arn}}, {AGENTCORE_RUNTIME: run})


def definition_kind(experiment: JsonDict) -> str | None:
    """The member of an experiment's ``target.definition``, or None when it has none."""
    definition = (experiment.get("target") or {}).get("definition")
    return next(iter(definition), None) if isinstance(definition, dict) else None


def predates_targets(experiment: JsonDict) -> bool:
    """An experiment created before targets existed reads back with a ``custom`` target."""
    return definition_kind(experiment) == CUSTOM


def predates_targets_note(name: str) -> str:
    return (
        f"experiment {name!r} predates targets (its target is custom), so this run is recorded as "
        "a custom target; use a new --experiment name to record the agent's own kind"
    )


def check_experiment_target(
    experiment: JsonDict, target: Target, name: str, *, hosted: bool = False
) -> Target:
    """The target to send with a run of ``experiment``; exit 3 for one it can't take, before any call.

    The service checks the same (``TARGET_MISMATCH``); checking here says what to do instead. A
    ``custom`` experiment (every one created before targets existed) takes any reported run, sent
    as a ``custom`` target with the same version and endpoint. A hosted run can't run one.
    """
    stored = definition_kind(experiment)
    if stored == CUSTOM and target.kind != CUSTOM:
        if hosted:
            raise UsageError(
                f"experiment {name!r} predates targets (its target is custom), and a hosted run "
                f"needs an {AGENTCORE_RUNTIME} target. Pass a new --experiment name to create one "
                "for this runtime"
            )
        return target.as_custom()
    if stored != target.kind:
        raise UsageError(
            f"experiment {name!r} tests a {stored or 'missing'} target, and this run's agent is "
            f"{target.kind}; the target is fixed at create. Use another --experiment name, or an "
            "--agent-endpoint of the experiment's kind"
        )
    if target.kind == AGENTCORE_RUNTIME:
        runtime_arn = str(experiment["target"]["definition"][AGENTCORE_RUNTIME]["runtimeArn"])
        endpoint_arn = str(target.config[AGENTCORE_RUNTIME]["endpointArn"])
        if not endpoint_belongs_to(endpoint_arn, runtime_arn):
            raise UsageError(
                f"experiment {name!r} tests runtime {runtime_arn}, and {endpoint_arn} is not one of "
                "its endpoints; the runtime is fixed at create. Use another --experiment name"
            )
    return target


def describe_definition(definition: JsonDict | None) -> str:
    """``agentCoreRuntime <runtimeArn>``, ``httpsEndpoint <baseUrl>``, ``custom``, for text output."""
    if not isinstance(definition, dict) or not definition:
        return "-"
    kind, body = next(iter(definition.items()))
    identity = next(
        (
            body[k]
            for k in ("runtimeArn", "functionArn", "baseUrl")
            if isinstance(body, dict) and body.get(k)
        ),
        None,
    )
    return f"{kind} {identity}" if identity else str(kind)


def describe_config(config: JsonDict | None) -> str | None:
    """The run's target in one phrase (``agentCoreRuntime <endpointArn> version 3``), or None."""
    if not isinstance(config, dict) or not config:
        return None
    kind, member = next(iter(config.items()))
    body: JsonDict = member if isinstance(member, dict) else {}
    where = next(
        (body[k] for k in ("endpointArn", "url", "qualifier", "endpoint") if body.get(k)), None
    )
    phrase = f"{kind} {where}" if where else str(kind)
    if body.get("version"):
        phrase += f" version {body['version']}"
    return phrase
