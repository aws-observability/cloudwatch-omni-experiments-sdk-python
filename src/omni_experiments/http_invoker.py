# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The HTTP agent invoker and its spec.

Safe by construction:

* The request body is built **structurally**: ``{{input}}`` and ``{{sessionId}}`` are
  substituted into string values of a JSON template, never into serialized JSON, so a case
  input containing quotes or braces cannot change the request shape.
* Plain ``http://`` is allowed only for loopback hosts; everything else must be ``https://``.
* Redirects are not followed.
* The response body is size-capped.
* Credentials are never read from the spec, only named in it. ``auth`` is ``NONE``,
  ``ENV:<VAR>`` (a bearer token or API key read from that environment variable) or
  ``SIGV4:<service>`` (the request is signed with the caller's AWS credentials, and only for an
  agent endpoint of that service: see ``_SIGNED_TARGETS``). The value of an
  ``ENV:`` variable is never printed, logged or recorded; ``IDENTITY_PROVIDER:`` and ``SECRET:``
  references are rejected rather than ignored.
* A reply may be a stream: ``text/event-stream`` or newline-delimited JSON is read to its end
  and the text of each event is joined. ``response.eventFilter`` limits that to the events whose
  ``field`` (a dotted path, such as ``type``) is one of the listed strings, for streams that put
  other text (AG-UI tool-call arguments) under the same field as the answer. The whole turn, not
  each read, is held to ``timeoutSeconds``.
"""

from __future__ import annotations

import hashlib
import http.client
import importlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

from omni_experiments.errors import UsageError
from omni_experiments.types import COMPLETED, TARGET_ERROR, TIMED_OUT, AgentOutput, JsonDict

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})
_RETRYABLE_HTTP = frozenset({429, 502, 503, 504})
_MAX_RESPONSE_BYTES = 10 * 1024 * 1024
_READ_CHUNK = 64 * 1024
_FORBIDDEN_HEADERS = frozenset({"traceparent", "host", "content-length"})


def phantom_parent_span_id(trace_id: str) -> str:
    """The parent span id sent in a turn's ``traceparent``: 16 hex, fixed for the trace id.

    No span has it. The agent's root span for the turn names it as its parent, which is how a
    reader of the agent's spans (local mode) knows it has the whole trace.
    """
    digest = hashlib.sha256(f"omni-experiments-parent\0{trace_id.lower()}".encode()).hexdigest()
    return digest[:16] if digest[:16] != "0" * 16 else "0" * 15 + "1"


_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")
_ENV_VAR = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SIGV4_SERVICE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_HEADER_NAME = re.compile(r"^[A-Za-z0-9!#$%&'*+.^_`|~-]+$")
# ``https://<service>.<region>.amazonaws.com`` and ``<id>.lambda-url.<region>.on.aws`` carry it.
_REGION_IN_HOST = re.compile(r"\.((?:[a-z]{2}|us-gov|us-iso[a-z]?)-[a-z]+-\d)\.")
_STREAM_TYPES = ("text/event-stream", "application/x-ndjson", "application/jsonl")

# What ``SIGV4:<service>`` signs for: agent invocation endpoints only, each bound to its signing
# name, as (host, path) patterns; the host names the region. Whoever can edit a spec could
# otherwise send the caller's signed request to a host of their choosing, or name another service
# and have the caller's credentials call that service's API. The service is part of the spec, so
# a host allowlist alone wouldn't stop the second.
_SIGNED_TARGETS: dict[str, tuple[re.Pattern[str], re.Pattern[str] | None]] = {
    # An AgentCore Runtime: InvokeAgentRuntime, the runtime ARN URL-encoded in the path.
    "bedrock-agentcore": (
        re.compile(r"^bedrock-agentcore\.(?P<region>[a-z0-9-]+)\.amazonaws\.com$"),
        re.compile(r"^/runtimes/[^/]+/invocations$"),
    ),
    # A Lambda function URL with IAM auth.
    "lambda": (re.compile(r"^[a-z0-9]+\.lambda-url\.(?P<region>[a-z0-9-]+)\.on\.aws$"), None),
    # An API Gateway API with IAM auth, on its execute-api host.
    "execute-api": (
        re.compile(r"^[a-z0-9]+\.execute-api\.(?P<region>[a-z0-9-]+)\.amazonaws\.com$"),
        None,
    ),
}


@dataclass(frozen=True)
class EventFilter:
    """Which events of a streamed reply carry the answer: those whose ``field`` is in ``values``.

    ``field`` is a dotted path into the event (``type``, or ``delta.type`` for an event that
    nests it). AG-UI marks message text ``TEXT_MESSAGE_CONTENT`` and tool-call arguments
    ``TOOL_CALL_ARGS``, both under ``delta``; only the type tells them apart.
    """

    field: str
    values: tuple[str, ...]


@dataclass(frozen=True)
class HttpAgentSpec:
    url: str
    template: Any = field(default_factory=lambda: {"prompt": "{{input}}"})
    # Where the answer is in a JSON reply (dotted). None: find it (see _find_answer).
    output_path: str | None = None
    # Streams only: read the answer from just the events this selects. None: every event.
    event_filter: EventFilter | None = None
    headers: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    timeout_seconds: float = 60.0
    # NONE, ENV:<VAR> or SIGV4:<service>. Only the *name* of the credential source is here.
    auth: str = "NONE"
    # Where an ENV: credential goes. Authorization sends "Bearer <value>" unless auth_scheme says
    # otherwise ("" sends the bare value); any other header (x-api-key) sends the bare value.
    auth_header: str = "Authorization"
    auth_scheme: str | None = None
    # SIGV4: the region to sign for; else read from the host name, else the AWS default.
    region: str | None = None


def sanitize_endpoint(url: str) -> str:
    """Drop userinfo and query before the URL is sent anywhere (the service does too)."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    netloc = f"[{host}]" if ":" in host else host
    if parts.port:
        netloc += f":{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _check_url(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme == "https" and parts.hostname:
        return
    if parts.scheme == "http" and parts.hostname in _LOOPBACK:
        return
    raise UsageError(
        f"agent url {sanitize_endpoint(url)!r} must be https (http is allowed only for localhost)"
    )


def load_http_agent_spec(value: str | Path | JsonDict) -> HttpAgentSpec:
    """Build a spec from a URL, a JSON spec file, or a dict."""
    raw: Any
    if isinstance(value, dict):
        raw = value
    else:
        text = str(value)
        if text.startswith(("http://", "https://")):
            _check_url(text)
            return HttpAgentSpec(url=text)
        path = Path(text)
        if not path.is_file():
            raise UsageError(f"agent {text!r} is neither a URL nor a spec file")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise UsageError(
                f"{path} is not valid JSON (YAML specs are not supported yet): {exc}"
            ) from exc
    if not isinstance(raw, dict):
        raise UsageError("HTTP agent spec must be an object")
    body: JsonDict = raw
    url = body.get("url")
    if not isinstance(url, str):
        raise UsageError("HTTP agent spec: url is required")
    _check_url(url)

    auth = _auth(body)
    request: JsonDict = body.get("request") or {}
    response: JsonDict = body.get("response") or {}
    headers_raw: Any = body.get("headers") or {}
    if not isinstance(headers_raw, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in headers_raw.items()
    ):
        raise UsageError("HTTP agent spec: headers must map strings to strings")
    headers: dict[str, str] = dict(headers_raw)
    for name, header_value in headers.items():
        if name.lower() in _FORBIDDEN_HEADERS:
            raise UsageError(
                f"HTTP agent spec: header {name!r} is set by the SDK and cannot be overridden"
            )
        if "\r" in name or "\n" in name or "\r" in header_value or "\n" in header_value:
            raise UsageError(f"HTTP agent spec: header {name!r} contains a line break")
    if auth.auth != "NONE" and auth.auth_header.lower() in {name.lower() for name in headers}:
        raise UsageError(
            f"HTTP agent spec: header {auth.auth_header!r} is set by auth {auth.auth!r}; "
            "remove it from headers"
        )
    return HttpAgentSpec(
        url=url,
        template=request.get("template", {"prompt": "{{input}}"}),
        output_path=_output_path(response.get("outputPath")),
        event_filter=_event_filter(response.get("eventFilter")),
        headers=headers,
        timeout_seconds=_timeout_seconds(body.get("timeoutSeconds", 60.0)),
        auth=auth.auth,
        auth_header=auth.auth_header,
        auth_scheme=auth.auth_scheme,
        region=auth.region,
    )


@dataclass(frozen=True)
class _Auth:
    auth: str = "NONE"
    auth_header: str = "Authorization"
    auth_scheme: str | None = None
    region: str | None = None


def _auth(body: JsonDict) -> _Auth:
    """The ``auth`` of a spec, checked. Names a credential source; never holds a credential."""
    raw = body.get("auth", "NONE")
    if not isinstance(raw, str):
        raise UsageError("HTTP agent spec: auth must be a string")
    kind, _, name = raw.partition(":")
    header = body.get("authHeader", "Authorization")
    scheme = body.get("authScheme")
    if raw == "NONE":
        if any(k in body for k in ("authHeader", "authScheme")):
            raise UsageError("HTTP agent spec: authHeader and authScheme need auth ENV:<VAR>")
        if "region" in body:
            raise UsageError("HTTP agent spec: region needs auth SIGV4:<service>")
        return _Auth()
    if kind == "ENV":
        if not _ENV_VAR.match(name):
            raise UsageError(
                "HTTP agent spec: auth ENV:<VAR> needs the name of an environment variable, "
                f"got {raw!r}"
            )
        if not isinstance(header, str) or not _HEADER_NAME.match(header):
            raise UsageError(f"HTTP agent spec: authHeader {header!r} is not a header name")
        if header.lower() in _FORBIDDEN_HEADERS:
            raise UsageError(f"HTTP agent spec: authHeader {header!r} is set by the SDK")
        if scheme is not None and (not isinstance(scheme, str) or "\r" in scheme or "\n" in scheme):
            raise UsageError("HTTP agent spec: authScheme must be a string without line breaks")
        if "region" in body:
            raise UsageError("HTTP agent spec: region does not apply to ENV, only to SIGV4")
        return _Auth(raw, header, scheme)
    if kind == "SIGV4":
        if not _SIGV4_SERVICE.match(name):
            raise UsageError(
                "HTTP agent spec: auth SIGV4:<service> needs the signing name of the service "
                f"(for example bedrock-agentcore or lambda), got {raw!r}"
            )
        if any(k in body for k in ("authHeader", "authScheme")):
            raise UsageError("HTTP agent spec: authHeader and authScheme do not apply to SIGV4")
        return _Auth(raw, region=_region(body.get("region")))
    # Name the kind only: what follows the colon may be a secret someone pasted in.
    raise UsageError(
        f"HTTP agent spec: auth {kind!r} is not supported; use NONE, ENV:<VAR> or SIGV4:<service>"
    )


def _region(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not re.match(r"^[a-z]+(-[a-z]+)+-\d$", value):
        raise UsageError(f"HTTP agent spec: region {value!r} is not a region name")
    return value


def _output_path(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise UsageError("HTTP agent spec: response.outputPath must be a non-empty string")
    # The stripped text is what is looked up, so what was checked is what is used.
    return value.strip()


_MAX_FILTER_VALUES = 20


def _event_filter(value: Any) -> EventFilter | None:
    """The ``response.eventFilter`` of a spec, checked: ``{"field": "type", "values": [...]}``."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise UsageError(
            'HTTP agent spec: response.eventFilter must be {"field": ..., "values": [...]}'
        )
    unknown = sorted(str(k) for k in value if k not in ("field", "values"))
    if unknown:
        raise UsageError(f"HTTP agent spec: response.eventFilter has unknown keys {unknown}")
    path = value.get("field")
    if not isinstance(path, str) or not path.strip().removeprefix("$.").removeprefix("$").strip(
        "."
    ):
        raise UsageError("HTTP agent spec: response.eventFilter.field must be a non-empty path")
    # Store what is looked up: no surrounding whitespace, no leading "$." (as _extract ignores it).
    path = path.strip().removeprefix("$.").removeprefix("$")
    values = value.get("values")
    if (
        not isinstance(values, list)
        or not values
        or len(values) > _MAX_FILTER_VALUES
        or not all(isinstance(v, str) and v for v in values)
    ):
        raise UsageError(
            "HTTP agent spec: response.eventFilter.values must be a list of 1 to "
            f"{_MAX_FILTER_VALUES} non-empty strings"
        )
    return EventFilter(field=path, values=tuple(values))


def _timeout_seconds(value: Any) -> float:
    """A finite number of seconds above zero. A bool, string, NaN, infinity or non-positive value is a usage error.

    Zero or a negative timeout would time out every turn, and an infinite one lets a hung agent
    block the run forever.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UsageError(f"HTTP agent spec: timeoutSeconds must be a number, got {value!r}")
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise UsageError(
            f"HTTP agent spec: timeoutSeconds must be a finite number above 0, got {value!r}"
        )
    return seconds


def _substitute(node: Any, values: dict[str, str]) -> Any:
    """Replace ``{{name}}`` in string values of a JSON-like structure (never in the JSON text).

    One simultaneous pass per string, so text that was substituted in (a case input) is never
    re-scanned for another placeholder. Unknown placeholders are left as they are.
    """
    if isinstance(node, str):
        return _PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), node)
    if isinstance(node, list):
        return [_substitute(item, values) for item in node]
    if isinstance(node, dict):
        return {key: _substitute(item, values) for key, item in node.items()}
    return node


def _extract(payload: Any, path: str) -> Any:
    """Resolve ``a.b.0.c`` (an optional leading ``$.`` is ignored) against parsed JSON."""
    current = payload
    for part in path.removeprefix("$.").removeprefix("$").split("."):
        if part == "":
            continue
        if isinstance(current, list):
            if not part.isdigit() or int(part) >= len(current):
                raise KeyError(part)
            current = current[int(part)]
        elif isinstance(current, dict):
            current = current[part]
        else:
            raise KeyError(part)
    return current


class _TruncatedReplyError(Exception):
    """The connection ended before the reply did (a chunked body cut short, a reset)."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # typing.override needs Python 3.12 and the package supports 3.10, so this one override
    # is not decorated. Returning None makes urllib raise HTTPError for a 3xx instead of
    # following it (an agent URL that redirects elsewhere should not be followed).
    def redirect_request(  # pyrefly: ignore[missing-override-decorator]
        self,
        *args: Any,  # noqa: ARG002 - signature is fixed by urllib
        **kwargs: Any,  # noqa: ARG002
    ) -> None:
        return None


def _read_secret(name: str, env: Mapping[str, str]) -> str:
    """The value of the environment variable that holds a token or key, checked.

    Surrounding whitespace is dropped (``$(cat token)`` ends in a newline). Nothing about the
    value is put in a message: it is a credential.
    """
    value = env.get(name, "").strip()
    if not value:
        raise UsageError(f"HTTP agent auth: environment variable {name} is not set or is empty")
    if "\r" in value or "\n" in value:
        raise UsageError(f"HTTP agent auth: environment variable {name} contains a line break")
    return value


def _region_of(spec: HttpAgentSpec) -> str | None:
    if spec.region:
        return spec.region
    match = _REGION_IN_HOST.search(urlsplit(spec.url).hostname or "")
    return match.group(1) if match else None


def _check_signed_target(
    url: str, service: str, region: str | None, headers: Mapping[str, str]
) -> None:
    """Refuse a ``SIGV4:<service>`` spec unless the URL is that service's agent endpoint.

    The host must match the service's pattern in ``_SIGNED_TARGETS`` on the default port with no
    userinfo, the region signed for must be the host's, and the spec's headers can't set the
    signature's headers or ``X-Amz-*`` ones (they would make the request another API call).
    """
    supported = ", ".join(f"SIGV4:{name}" for name in _SIGNED_TARGETS)
    target = _SIGNED_TARGETS.get(service)
    if target is None:
        raise UsageError(
            f"HTTP agent auth SIGV4:{service} is not supported: SIGV4 signs only for an agent "
            f"endpoint ({supported})"
        )
    host_pattern, path_pattern = target
    parts = urlsplit(url)
    shown = sanitize_endpoint(url)
    try:
        port = parts.port
    except ValueError:
        port = -1
    match = host_pattern.fullmatch(parts.hostname or "")
    if (
        parts.scheme != "https"
        or parts.username is not None
        or parts.password is not None
        or port not in (None, 443)
        or match is None
    ):
        raise UsageError(
            f"HTTP agent auth SIGV4:{service} signs only for its agent endpoint, not {shown!r}: "
            "the caller's AWS credentials sign the request, so the host must be the service's"
        )
    if path_pattern is not None and not path_pattern.fullmatch(parts.path):
        raise UsageError(
            f"HTTP agent auth SIGV4:{service} signs only for its agent invocations, not {shown!r}"
        )
    if region is not None and region != match.group("region"):
        raise UsageError(
            f"HTTP agent auth SIGV4:{service}: region {region!r} is not the region of "
            f"{shown!r} ({match.group('region')})"
        )
    for name in headers:
        if name.lower() == "authorization" or name.lower().startswith("x-amz-"):
            raise UsageError(
                f"HTTP agent spec: header {name!r} is set by the SIGV4 signature or would change "
                "the request into another AWS call; remove it"
            )


class _SigV4Signer:
    """Signs a request with the caller's AWS credentials (``SIGV4:<service>``).

    Credentials come from botocore's default chain, so ``AWS_PROFILE`` (which the CLI sets from
    ``--profile``), environment keys, SSO and instance roles all work. They are looked up when
    the invoker is built, so a missing credential fails before a run exists, and refreshed when
    a request is signed, so a long run outlives a short-lived session.
    """

    def __init__(self, service: str, region: str | None) -> None:
        try:
            session_module = importlib.import_module("botocore.session")
            self._auth = importlib.import_module("botocore.auth")
            self._awsrequest = importlib.import_module("botocore.awsrequest")
        except ImportError as exc:
            raise UsageError("SIGV4 auth needs botocore: reinstall omni-experiments") from exc
        session = session_module.Session()
        self._region: str | None = region or session.get_config_variable("region")
        if not self._region:
            raise UsageError(
                'HTTP agent auth SIGV4 needs a region: put "region" in the spec, use a URL '
                "that names it, or set AWS_DEFAULT_REGION"
            )
        self._credentials = session.get_credentials()
        if self._credentials is None:
            raise UsageError(
                "HTTP agent auth SIGV4 found no AWS credentials: set --profile or the "
                "environment's credentials"
            )
        self._service = service

    def sign(self, url: str, data: bytes, headers: dict[str, str]) -> dict[str, str]:
        request = self._awsrequest.AWSRequest(
            method="POST", url=url, data=data, headers=dict(headers)
        )
        frozen = self._credentials.get_frozen_credentials()
        self._auth.SigV4Auth(frozen, self._service, self._region).add_auth(request)
        return {str(k): str(v) for k, v in request.headers.items()}


# The field an agent's answer usually sits in, most specific first. FastAPI agents wrap it in
# ``{"output": {"message": ...}}``; AgentCore's own SDK, LangGraph, CrewAI and the Vercel and
# OpenAI agent templates use ``result``; Strands puts content blocks under ``message``.
_ANSWER_KEYS = ("result", "response", "output", "answer", "message", "text", "content")
_STREAM_ANSWER_KEYS = (*_ANSWER_KEYS, "delta")
_DETECT_DEPTH = 4
_DESCRIBE_KEYS = 10


def _find_answer(
    value: Any, keys: tuple[str, ...] = _ANSWER_KEYS, depth: int = _DETECT_DEPTH
) -> str | None:
    """The answer text in a reply when the spec does not say where it is, else None.

    A bare JSON string is the answer. In an object the first of ``result``, ``response``,
    ``output``, ``answer``, ``message``, ``text`` and ``content`` that holds text (directly, or
    inside a nested object) is. A list of content blocks ``[{"text": ...}]`` is their text,
    joined. An object that carries an ``error`` is never read for an answer: a ``message`` beside
    it is the error's, not the agent's.
    """
    if isinstance(value, str):
        return value
    if depth <= 0:
        return None
    if isinstance(value, list):
        blocks = [b.get("text") for b in value if isinstance(b, dict)]
        if value and len(blocks) == len(value) and all(isinstance(b, str) for b in blocks):
            return "".join(str(b) for b in blocks)
        return None
    if isinstance(value, dict):
        if value.get("error") or value.get("errors"):
            return None
        for key in keys:
            if key in value:
                found = _find_answer(value[key], keys, depth - 1)
                if found is not None:
                    return found
    return None


def _describe(value: Any) -> str:
    """What a reply is, by shape only: key names and sizes, never values (they may be private)."""
    if isinstance(value, dict):
        names = sorted(str(k) for k in value)
        more = f" and {len(names) - _DESCRIBE_KEYS} more" if len(names) > _DESCRIBE_KEYS else ""
        return f"a JSON object with keys {names[:_DESCRIBE_KEYS]}{more}"
    if isinstance(value, list):
        return f"a JSON list of {len(value)} items"
    return f"JSON {type(None if value is None else value).__name__}".replace("NoneType", "null")


def _event_matches(value: Any, selected: EventFilter) -> bool:
    """Whether a parsed event's ``field`` holds one of the wanted strings.

    Only an object can carry a type, so a string, a list, an event without the field, or one
    whose field is not a string does not match.
    """
    if not isinstance(value, dict):
        return False
    try:
        kind = _extract(value, selected.field)
    except KeyError:
        return False
    return isinstance(kind, str) and kind in selected.values


def _stream_text(
    text: str,
    *,
    sse: bool,
    output_path: str | None,
    event_filter: EventFilter | None = None,
) -> str | None:
    """The answer in a streamed reply: the text of each event, joined; None if there is none.

    Server-sent events are the ``data:`` lines (a blank line ends an event; ``event:``, ``id:``,
    ``retry:`` and comments are ignored); newline-delimited JSON is one event per line. An event
    that is a JSON string is that text; one that is an object is read with ``outputPath`` (or,
    when the spec names none, searched for an answer field) and skipped if it has no text there
    (role, usage and finish events); one that is not JSON is taken as text. ``[DONE]`` ends
    nothing, it is just ignored.

    With ``event_filter`` only the events it selects are read at all; every other event, text or
    not, is dropped first. That is how an AG-UI stream keeps message text and leaves out
    tool-call arguments that sit under the same ``delta`` field.
    """
    events: list[str] = []
    if sse:
        data: list[str] = []
        for line in [*text.splitlines(), ""]:
            if line == "":
                if data:
                    events.append("\n".join(data))
                    data = []
            elif line.startswith("data:"):
                data.append(line[len("data:") :].removeprefix(" "))
    else:
        events = [line for line in text.splitlines() if line.strip()]
    pieces: list[str] = []
    for event in events:
        if event.strip() == "[DONE]":
            continue
        try:
            value: Any = json.loads(event)
        except ValueError:
            if event_filter is None:
                pieces.append(event)
            continue
        if event_filter is not None and not _event_matches(value, event_filter):
            continue
        if isinstance(value, str):
            pieces.append(value)
        elif isinstance(value, (dict, list)):
            if output_path is None:
                found: Any = _find_answer(value, _STREAM_ANSWER_KEYS)
            else:
                try:
                    found = _extract(value, output_path)
                except KeyError:
                    continue
            if isinstance(found, str):
                pieces.append(found)
    return "".join(pieces) if pieces else None


class HttpInvoker:
    """Invokes an HTTP agent described by an :class:`HttpAgentSpec`.

    Retries throttling and connection errors in the same session with backoff, then reports
    ``TARGET_ERROR`` / ``TARGET_INVOKE_ERROR``. Any other failure is ``TARGET_RESPONSE_INVALID``
    with no retry (a partly-run turn could repeat side effects). A turn that takes longer than
    ``timeoutSeconds`` in all, however it is spread over reads, is ``TIMED_OUT``.

    The spec's ``headers`` may use ``{{sessionId}}`` and ``{{traceId}}``: an agent that takes its
    session from a header (AgentCore Runtime's ``X-Amzn-Bedrock-AgentCore-Runtime-Session-Id``)
    gets the session the run scores.
    """

    def __init__(
        self,
        spec: HttpAgentSpec,
        *,
        retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._spec = spec
        self._retries = retries
        self._sleep = sleep
        self._opener = urllib.request.build_opener(_NoRedirect)
        kind, _, name = spec.auth.partition(":")
        self._secret: str | None = None
        self._signer: _SigV4Signer | None = None
        if kind == "ENV":
            self._secret = _read_secret(name, os.environ if env is None else env)
        elif kind == "SIGV4":
            _check_signed_target(spec.url, name, spec.region, spec.headers)
            self._signer = _SigV4Signer(name, _region_of(spec))

    def _credential_header(self) -> dict[str, str]:
        if self._secret is None:
            return {}
        spec = self._spec
        scheme = spec.auth_scheme
        if scheme is None and spec.auth_header.lower() == "authorization":
            scheme = "Bearer"
        return {spec.auth_header: f"{scheme} {self._secret}" if scheme else self._secret}

    def invoke(self, turn_input: str, session_id: str, trace_id: str) -> AgentOutput:
        body = _substitute(self._spec.template, {"input": turn_input, "sessionId": session_id})
        is_json = isinstance(body, (dict, list))
        data = json.dumps(body).encode("utf-8") if is_json else str(body).encode("utf-8")
        custom = _substitute(self._spec.headers, {"sessionId": session_id, "traceId": trace_id})
        started = time.monotonic()
        if any("\r" in v or "\n" in v for v in custom.values()):
            return self._failure(
                TARGET_ERROR,
                "TARGET_INVOKE_ERROR",
                "a header has a line break once the session is filled in",
                trace_id,
                started,
            )
        last_error = "no attempt made"
        for attempt in range(self._retries + 1):
            headers = {
                "Content-Type": "application/json" if is_json else "text/plain; charset=utf-8",
                # W3C trace context: sampled. The parent span id is never emitted; it is derived
                # from the trace id so a reader of the agent's spans can tell its root span.
                "traceparent": f"00-{trace_id}-{phantom_parent_span_id(trace_id)}-01",
                **custom,
                **self._credential_header(),
            }
            if self._signer is not None:
                try:
                    headers = self._signer.sign(self._spec.url, data, headers)  # fresh each attempt
                except Exception as exc:  # noqa: BLE001 - botocore raises many types on refresh
                    # A credential that can no longer be refreshed (an expired SSO or role
                    # session) fails this turn, not the run. Only the type is reported: the
                    # message can carry account or role details. Not retried: it would fail again.
                    return self._failure(
                        TARGET_ERROR,
                        "TARGET_INVOKE_ERROR",
                        f"could not sign the request ({type(exc).__name__}); "
                        "check the AWS credentials",
                        trace_id,
                        started,
                    )
            # The scheme is checked by _check_url (https, or http for loopback only).
            request = urllib.request.Request(  # noqa: S310
                self._spec.url, data=data, headers=headers, method="POST"
            )
            attempt_started = time.monotonic()
            try:
                with self._opener.open(request, timeout=self._spec.timeout_seconds) as response:
                    content_type = str(response.headers.get("Content-Type") or "").lower()
                    raw = self._read(response, attempt_started)
            except _TruncatedReplyError as exc:
                # The agent ran and its reply broke off: not a retry (a retry could repeat side
                # effects), and not "never reached", so the turn keeps its trace.
                return self._failure(
                    TARGET_ERROR, "TARGET_RESPONSE_INVALID", str(exc), trace_id, started
                )
            except urllib.error.HTTPError as exc:
                if exc.code in _RETRYABLE_HTTP and attempt < self._retries:
                    last_error = f"HTTP {exc.code}"
                    self._sleep(0.5 * 2**attempt)
                    continue
                reason = (
                    "TARGET_INVOKE_ERROR"
                    if exc.code in _RETRYABLE_HTTP
                    else "TARGET_RESPONSE_INVALID"
                )
                return self._failure(TARGET_ERROR, reason, f"HTTP {exc.code}", trace_id, started)
            except TimeoutError:
                return self._failure(
                    TIMED_OUT, "TURN_TIME_LIMIT", "turn time limit exceeded", trace_id, started
                )
            except urllib.error.URLError as exc:
                if isinstance(exc.reason, TimeoutError):
                    return self._failure(
                        TIMED_OUT, "TURN_TIME_LIMIT", "turn time limit exceeded", trace_id, started
                    )
                last_error = f"connection error: {exc.reason}"
                if attempt < self._retries:
                    self._sleep(0.5 * 2**attempt)
                    continue
                return self._failure(
                    TARGET_ERROR, "TARGET_INVOKE_ERROR", last_error, trace_id, started
                )
            return self._parse(raw, content_type, trace_id, started)
        return self._failure(TARGET_ERROR, "TARGET_INVOKE_ERROR", last_error, trace_id, started)

    def _read(self, response: Any, began: float) -> bytes:
        """The whole body, up to the size cap, within the turn's time limit.

        A socket timeout only bounds the wait for the next bytes, so a stream that trickles in
        would never trip it. The deadline is on the turn.
        """
        chunks: list[bytes] = []
        total = 0
        while total <= _MAX_RESPONSE_BYTES:
            left = self._spec.timeout_seconds - (time.monotonic() - began)
            if left <= 0:
                raise TimeoutError
            # ``read1`` returns what has arrived, not what was asked for, so a slow stream is
            # seen one piece at a time and the deadline above is checked between them. The
            # socket timeout is cut to the time left, so one silent wait cannot outlast it.
            self._limit_wait(response, left)
            try:
                chunk: bytes = self._next_piece(response)
            except (http.client.IncompleteRead, http.client.HTTPException, ConnectionError) as exc:
                raise _TruncatedReplyError(
                    f"the reply broke off after {total} bytes ({type(exc).__name__})"
                ) from exc
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        return b"".join(chunks)

    @staticmethod
    def _next_piece(response: Any) -> bytes:
        read1: Any = getattr(response, "read1", None)
        reader: Any = read1 if callable(read1) else response.read
        piece: bytes = reader(_READ_CHUNK)
        return piece

    @staticmethod
    def _limit_wait(response: Any, seconds: float) -> None:
        """Make the next wait for bytes at most ``seconds`` (best effort: not every reply has a socket)."""
        sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
        settimeout = getattr(sock, "settimeout", None)
        if callable(settimeout):
            settimeout(max(seconds, 0.001))

    def _parse(self, raw: bytes, content_type: str, trace_id: str, started: float) -> AgentOutput:
        if len(raw) > _MAX_RESPONSE_BYTES:
            return self._failure(
                TARGET_ERROR, "TARGET_RESPONSE_INVALID", "response too large", trace_id, started
            )
        streamed = next((kind for kind in _STREAM_TYPES if kind in content_type), None)
        if streamed is not None:
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                return self._failure(
                    TARGET_ERROR,
                    "TARGET_RESPONSE_INVALID",
                    "response is not UTF-8",
                    trace_id,
                    started,
                )
            answer = _stream_text(
                text,
                sse=streamed == "text/event-stream",
                output_path=self._spec.output_path,
                event_filter=self._spec.event_filter,
            )
            if answer is None:
                return self._failure(
                    TARGET_ERROR,
                    "TARGET_RESPONSE_INVALID",
                    "the stream has no text" + self._no_text_hint(),
                    trace_id,
                    started,
                )
            return AgentOutput(
                output_text=answer,
                trace_id=trace_id,
                status=COMPLETED,
                latency_ms=int((time.monotonic() - started) * 1000),
            )
        try:
            payload: Any = json.loads(raw)
        except ValueError:
            return self._failure(
                TARGET_ERROR, "TARGET_RESPONSE_INVALID", "the reply is not JSON", trace_id, started
            )
        path = self._spec.output_path
        output: Any
        if path is None:
            output = _find_answer(payload)
            if output is None:
                return self._failure(
                    TARGET_ERROR,
                    "TARGET_RESPONSE_INVALID",
                    f"no answer found in the reply, which is {_describe(payload)}; "
                    "set response.outputPath to where the answer is",
                    trace_id,
                    started,
                )
        else:
            try:
                output = _extract(payload, path)
            except KeyError:
                return self._failure(
                    TARGET_ERROR,
                    "TARGET_RESPONSE_INVALID",
                    f"nothing at outputPath {path!r} in the reply, which is {_describe(payload)}",
                    trace_id,
                    started,
                )
            if not isinstance(output, str):
                return self._failure(
                    TARGET_ERROR,
                    "TARGET_RESPONSE_INVALID",
                    f"the value at outputPath {path!r} is {_describe(output)}, not text",
                    trace_id,
                    started,
                )
        return AgentOutput(
            output_text=output,
            trace_id=trace_id,
            status=COMPLETED,
            latency_ms=int((time.monotonic() - started) * 1000),
        )

    def _no_text_hint(self) -> str:
        """Why a stream gave no text, from the spec only (never from the events, which may be private)."""
        spec = self._spec
        parts: list[str] = []
        if spec.event_filter is not None:
            parts.append(
                f"eventFilter {spec.event_filter.field!r} in {list(spec.event_filter.values)!r} "
                "selected no event with text"
            )
        if spec.output_path:
            parts.append(f"outputPath {spec.output_path!r} matched no event")
        if not parts:
            parts.append("no event had an answer field; set response.outputPath")
        return " (" + "; ".join(parts) + ")"

    @staticmethod
    def _failure(
        status: str, reason: str, detail: str, trace_id: str, started: float
    ) -> AgentOutput:
        return AgentOutput(
            output_text="",
            trace_id=trace_id,
            status=status,
            latency_ms=int((time.monotonic() - started) * 1000),
            error=detail,
            status_reason=reason,
        )
