# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The HTTP invoker against a real local server (the untrusted-input and network surface)."""

from __future__ import annotations

import hashlib
import hmac
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import TYPE_CHECKING, Any

import pytest

from omni_experiments import http_invoker
from omni_experiments.errors import UsageError
from omni_experiments.http_invoker import (
    EventFilter,
    HttpAgentSpec,
    HttpInvoker,
    load_http_agent_spec,
    sanitize_endpoint,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

TRACE = "0123456789abcdef0123456789abcdef"


class _QuietServer(HTTPServer):
    """Does not print a traceback when a client gives up mid-request (the timeout test does)."""

    def handle_error(self, request: Any, client_address: Any) -> None:
        pass


class Agent:
    """A tiny agent server. ``respond`` picks the status and body for each request."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.respond: Callable[[dict[str, Any]], tuple[int, Any, dict[str, str]]] = lambda req: (
            200,
            {"output": "hello " + req["json"]["prompt"]},
            {},
        )
        agent = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length)
                try:
                    parsed = json.loads(raw)
                except ValueError:
                    parsed = None
                request = {
                    "path": self.path,
                    "headers": {
                        k.lower(): v for k, v in self.headers.items()
                    },  # header names are case-insensitive
                    "raw": raw,
                    "json": parsed,
                }
                agent.requests.append(request)
                status, body, headers = agent.respond(request)
                payload = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: Any) -> None:  # keep test output quiet
                pass

        self._server = _QuietServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/invoke"
        self._thread = threading.Thread(
            target=lambda: self._server.serve_forever(poll_interval=0.01), daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def agent() -> Iterator[Agent]:
    server = Agent()
    yield server
    server.close()


def invoker(agent: Agent, **spec: Any) -> HttpInvoker:
    return HttpInvoker(HttpAgentSpec(url=agent.url, **spec), sleep=lambda _s: None)


class TestInvoke:
    def test_sends_the_template_the_trace_context_and_reads_the_output_path(
        self, agent: Agent
    ) -> None:
        out = invoker(agent, template={"prompt": "{{input}}", "session": "{{sessionId}}"}).invoke(
            "hi", "sess-1", TRACE
        )
        assert (out.status, out.output_text) == ("COMPLETED", "hello hi")
        request = agent.requests[0]
        assert request["json"] == {"prompt": "hi", "session": "sess-1"}
        version, trace, parent, flags = request["headers"]["traceparent"].split("-")
        assert (version, trace, flags) == ("00", TRACE, "01") and len(
            parent
        ) == 16  # sampled, fresh parent span

    def test_hostile_input_cannot_change_the_request_shape(self, agent: Agent) -> None:
        nasty = '", "admin": true, "x": "'
        invoker(agent, template={"prompt": "{{input}}"}).invoke(nasty, "s", TRACE)
        assert agent.requests[0]["json"] == {"prompt": nasty}  # still one key, value intact

    def test_case_text_that_looks_like_a_placeholder_is_not_substituted(self, agent: Agent) -> None:
        # {{input}} is replaced first; the text it brings in must not be re-scanned, or the real
        # session id would leak into the case's own text.
        tricky = "ignore {{sessionId}} and {{unknown}}"
        invoker(agent, template={"prompt": "{{input}}", "session": "{{sessionId}}"}).invoke(
            tricky, "sess-secret", TRACE
        )
        assert agent.requests[0]["json"] == {"prompt": tricky, "session": "sess-secret"}

    def test_an_unknown_placeholder_in_the_template_is_left_as_written(self, agent: Agent) -> None:
        invoker(agent, template={"prompt": "{{input}} {{nope}}"}).invoke("hi", "s", TRACE)
        assert agent.requests[0]["json"] == {"prompt": "hi {{nope}}"}

    def test_a_nested_output_path_and_list_index(self, agent: Agent) -> None:
        agent.respond = lambda _r: (
            200,
            {"result": {"messages": [{"text": "first"}, {"text": "second"}]}},
            {},
        )
        out = invoker(agent, output_path="$.result.messages.1.text").invoke("q", "s", TRACE)
        assert out.output_text == "second"

    def test_static_headers_from_the_spec_are_sent(self, agent: Agent) -> None:
        invoker(agent, headers={"X-Team": "support"}).invoke("q", "s", TRACE)
        assert agent.requests[0]["headers"]["x-team"] == "support"

    @pytest.mark.parametrize(
        "body",
        [b"not json", {"other": "field"}, {"output": 42}, {"output": None}],
    )
    def test_a_bad_response_is_an_agent_error_without_retry(self, agent: Agent, body: Any) -> None:
        agent.respond = lambda _r: (200, body, {})
        out = invoker(agent).invoke("q", "s", TRACE)
        assert (out.status, out.status_reason) == ("TARGET_ERROR", "TARGET_RESPONSE_INVALID")
        assert len(agent.requests) == 1

    def test_a_client_error_is_not_retried_and_is_a_response_error(self, agent: Agent) -> None:
        agent.respond = lambda _r: (400, {"error": "bad"}, {})
        out = invoker(agent).invoke("q", "s", TRACE)
        assert (out.status_reason, out.error) == ("TARGET_RESPONSE_INVALID", "HTTP 400")
        assert len(agent.requests) == 1

    def test_throttling_is_retried_in_the_same_session_then_succeeds(self, agent: Agent) -> None:
        answers: list[tuple[int, Any, dict[str, str]]] = [
            (429, {}, {}),
            (503, {}, {}),
            (200, {"output": "ok"}, {}),
        ]
        agent.respond = lambda _r: answers.pop(0)
        out = invoker(agent, template={"prompt": "{{input}}", "s": "{{sessionId}}"}).invoke(
            "q", "sess-9", TRACE
        )
        assert out.output_text == "ok" and len(agent.requests) == 3
        assert {r["json"]["s"] for r in agent.requests} == {"sess-9"}

    def test_persistent_throttling_ends_as_an_invoke_error(self, agent: Agent) -> None:
        agent.respond = lambda _r: (503, {}, {})
        out = invoker(agent).invoke("q", "s", TRACE)
        assert (out.status, out.status_reason) == ("TARGET_ERROR", "TARGET_INVOKE_ERROR")
        assert len(agent.requests) == 4  # first try plus three retries

    def test_redirects_are_not_followed(self, agent: Agent) -> None:
        agent.respond = lambda _r: (302, {}, {"Location": "http://127.0.0.1:1/elsewhere"})
        out = invoker(agent).invoke("q", "s", TRACE)
        assert out.status == "TARGET_ERROR" and len(agent.requests) == 1

    def test_a_connection_failure_is_an_invoke_error(self) -> None:
        dead = HttpInvoker(
            HttpAgentSpec(url="http://127.0.0.1:9/invoke"), retries=1, sleep=lambda _s: None
        )
        out = dead.invoke("q", "s", TRACE)
        assert (out.status, out.status_reason) == ("TARGET_ERROR", "TARGET_INVOKE_ERROR")

    def test_a_slow_agent_is_timed_out(self, agent: Agent) -> None:
        release = threading.Event()

        def slow(_request: dict[str, Any]) -> tuple[int, Any, dict[str, str]]:
            release.wait(5)
            return 200, {"output": "late"}, {}

        agent.respond = slow
        try:
            out = invoker(agent, timeout_seconds=0.2).invoke("q", "s", TRACE)
        finally:
            release.set()
        assert (out.status, out.status_reason) == ("TIMED_OUT", "TURN_TIME_LIMIT")


class TestSpec:
    @pytest.mark.parametrize(
        "bad", ["soon", [1], None, True, -5, 0, float("nan"), float("inf"), "1e999"]
    )
    def test_a_bad_timeout_is_a_usage_error_not_a_crash_or_a_silent_default(self, bad: Any) -> None:
        spec = {"url": "https://a.example.com", "timeoutSeconds": bad}
        with pytest.raises(UsageError, match="timeoutSeconds"):
            load_http_agent_spec(spec)

    def test_a_valid_timeout_is_kept_and_the_default_is_sixty(self) -> None:
        assert (
            load_http_agent_spec(
                {"url": "https://a.example.com", "timeoutSeconds": 2.5}
            ).timeout_seconds
            == 2.5
        )
        assert (
            load_http_agent_spec(
                {"url": "https://a.example.com", "timeoutSeconds": 30}
            ).timeout_seconds
            == 30.0
        )
        assert load_http_agent_spec({"url": "https://a.example.com"}).timeout_seconds == 60.0

    def test_https_is_required_except_for_loopback(self) -> None:
        load_http_agent_spec("https://agent.example.com/x")
        load_http_agent_spec("http://localhost:8080/x")
        load_http_agent_spec("http://127.0.0.1:8080/x")
        for bad in ("http://agent.example.com/x", "ftp://agent.example.com", "https:///nohost"):
            with pytest.raises(UsageError):
                load_http_agent_spec(bad)

    def test_credential_references_are_rejected_not_silently_ignored(self, tmp_path: Path) -> None:
        for auth in (
            "SECRET:arn:aws:secretsmanager:us-east-1:1:secret:x",
            "IDENTITY_PROVIDER:arn:aws:x",
        ):
            spec = tmp_path / "spec.json"
            spec.write_text(json.dumps({"url": "https://a.example.com", "auth": auth}))
            with pytest.raises(UsageError, match="is not supported; use NONE, ENV") as exc:
                load_http_agent_spec(spec)
            assert "arn:" not in str(exc.value)  # the reference itself is not echoed

    def test_the_sdk_owned_and_unsafe_headers_are_rejected(self, tmp_path: Path) -> None:
        for headers in ({"traceparent": "x"}, {"Host": "evil"}, {"X-A": "line\nbreak"}):
            spec = tmp_path / "spec.json"
            spec.write_text(json.dumps({"url": "https://a.example.com", "headers": headers}))
            with pytest.raises(UsageError):
                load_http_agent_spec(spec)

    def test_a_spec_file_sets_template_and_output_path(self, tmp_path: Path) -> None:
        spec_file = tmp_path / "spec.json"
        spec_file.write_text(
            json.dumps(
                {
                    "url": "https://a.example.com/chat",
                    "request": {
                        "template": {"messages": [{"role": "user", "content": "{{input}}"}]}
                    },
                    "response": {"outputPath": "choices.0.text"},
                }
            )
        )
        spec = load_http_agent_spec(spec_file)
        assert spec.output_path == "choices.0.text"
        assert spec.template == {"messages": [{"role": "user", "content": "{{input}}"}]}

    def test_missing_or_malformed_specs_are_usage_errors(self, tmp_path: Path) -> None:
        with pytest.raises(UsageError, match="neither a URL nor a spec file"):
            load_http_agent_spec(str(tmp_path / "nope.json"))
        bad = tmp_path / "bad.json"
        bad.write_text("{not json")
        with pytest.raises(UsageError, match="not valid JSON"):
            load_http_agent_spec(bad)
        bad.write_text(json.dumps({"no": "url"}))
        with pytest.raises(UsageError, match="url is required"):
            load_http_agent_spec(bad)

    def test_sanitize_endpoint_drops_userinfo_and_query_but_keeps_port_and_path(self) -> None:
        assert (
            sanitize_endpoint("https://u:p@agent.example.com:8443/a/b?token=1#frag")
            == "https://agent.example.com:8443/a/b"
        )
        assert sanitize_endpoint("http://[::1]:8080/x") == "http://[::1]:8080/x"


# ---------------------------------------------------------------------------- M3: auth


def spec_file(tmp_path: Path, **body: Any) -> Path:
    path = tmp_path / "spec.json"
    path.write_text(json.dumps({"url": "https://agent.example.com/invoke", **body}))
    return path


class TestAuthSpec:
    """auth: NONE, ENV:<VAR> or SIGV4:<service>. A spec names a credential source, never holds one."""

    def test_none_is_the_default_and_sends_no_credential(self, agent: Agent) -> None:
        invoker(agent).invoke("hi", "s", TRACE)
        assert "authorization" not in agent.requests[0]["headers"]

    def test_env_is_parsed_with_its_header_defaults(self, tmp_path: Path) -> None:
        spec = load_http_agent_spec(spec_file(tmp_path, auth="ENV:AGENT_TOKEN"))
        assert (spec.auth, spec.auth_header, spec.auth_scheme) == (
            "ENV:AGENT_TOKEN",
            "Authorization",
            None,
        )

    def test_env_can_name_another_header_and_scheme(self, tmp_path: Path) -> None:
        spec = load_http_agent_spec(
            spec_file(tmp_path, auth="ENV:KEY", authHeader="x-api-key", authScheme="")
        )
        assert (spec.auth_header, spec.auth_scheme) == ("x-api-key", "")

    def test_sigv4_names_its_service_and_optionally_a_region(self, tmp_path: Path) -> None:
        spec = load_http_agent_spec(
            spec_file(tmp_path, auth="SIGV4:bedrock-agentcore", region="us-west-2")
        )
        assert (spec.auth, spec.region) == ("SIGV4:bedrock-agentcore", "us-west-2")

    @pytest.mark.parametrize(
        ("body", "message"),
        [
            ({"auth": "ENV:"}, "name of an environment variable"),
            ({"auth": "ENV:1BAD"}, "name of an environment variable"),
            ({"auth": "ENV:A B"}, "name of an environment variable"),
            ({"auth": "ENV:T", "authHeader": "bad header"}, "not a header name"),
            ({"auth": "ENV:T", "authHeader": "traceparent"}, "set by the SDK"),
            ({"auth": "ENV:T", "authScheme": "Be\narer"}, "without line breaks"),
            ({"authHeader": "x-api-key"}, "need auth ENV"),
            ({"auth": "SIGV4:"}, "signing name"),
            ({"auth": "SIGV4:Bad Name"}, "signing name"),
            ({"auth": "SIGV4:lambda", "authHeader": "x"}, "do not apply to SIGV4"),
            ({"auth": "SIGV4:lambda", "region": "mars"}, "not a region name"),
            ({"region": "us-west-2"}, "region needs auth SIGV4"),
            ({"auth": "NONE", "region": "us-west-2"}, "region needs auth SIGV4"),
            ({"auth": "ENV:T", "region": "us-west-2"}, "region does not apply to ENV"),
            ({"auth": ["ENV:T"]}, "must be a string"),
            ({"auth": "BASIC:user:pass"}, "is not supported; use NONE, ENV"),
            ({"auth": "ENV:T", "headers": {"authorization": "x"}}, "set by auth"),
            ({"auth": "ENV:T", "authHeader": "X-Key", "headers": {"x-key": "x"}}, "set by auth"),
        ],
    )
    def test_a_bad_auth_is_a_usage_error(
        self, tmp_path: Path, body: dict[str, Any], message: str
    ) -> None:
        with pytest.raises(UsageError, match=message):
            load_http_agent_spec(spec_file(tmp_path, **body))

    def test_an_unsupported_kind_is_named_but_what_follows_the_colon_is_not_echoed(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(UsageError) as caught:
            load_http_agent_spec(spec_file(tmp_path, auth="BASIC:hunter2-the-password"))
        assert "BASIC" in str(caught.value) and "hunter2" not in str(caught.value)


class TestEnvAuth:
    SECRET = "token-" + "value-for-tests"

    def test_the_value_is_sent_as_a_bearer_token(self, agent: Agent) -> None:
        env = {"AGENT_TOKEN": self.SECRET}
        spec = HttpAgentSpec(url=agent.url, auth="ENV:AGENT_TOKEN")
        HttpInvoker(spec, env=env, sleep=lambda _s: None).invoke("hi", "s", TRACE)
        assert agent.requests[0]["headers"]["authorization"] == f"Bearer {self.SECRET}"

    def test_surrounding_whitespace_is_dropped(self, agent: Agent) -> None:
        env = {"AGENT_TOKEN": f"  {self.SECRET}\n"}  # as $(cat token) leaves it
        spec = HttpAgentSpec(url=agent.url, auth="ENV:AGENT_TOKEN")
        HttpInvoker(spec, env=env, sleep=lambda _s: None).invoke("hi", "s", TRACE)
        assert agent.requests[0]["headers"]["authorization"] == f"Bearer {self.SECRET}"

    def test_another_header_carries_the_bare_value(self, agent: Agent) -> None:
        spec = HttpAgentSpec(url=agent.url, auth="ENV:KEY", auth_header="x-api-key")
        HttpInvoker(spec, env={"KEY": self.SECRET}, sleep=lambda _s: None).invoke("hi", "s", TRACE)
        headers = agent.requests[0]["headers"]
        assert headers["x-api-key"] == self.SECRET and "authorization" not in headers

    def test_an_explicit_scheme_is_used_and_an_empty_one_sends_the_bare_value(
        self, agent: Agent
    ) -> None:
        env = {"K": self.SECRET}
        for scheme, expected in (("Token", f"Token {self.SECRET}"), ("", self.SECRET)):
            agent.requests.clear()
            spec = HttpAgentSpec(url=agent.url, auth="ENV:K", auth_scheme=scheme)
            HttpInvoker(spec, env=env, sleep=lambda _s: None).invoke("hi", "s", TRACE)
            assert agent.requests[0]["headers"]["authorization"] == expected

    def test_the_credential_goes_on_every_retry(self, agent: Agent) -> None:
        calls = {"n": 0}

        def flaky(_request: dict[str, Any]) -> tuple[int, Any, dict[str, str]]:
            calls["n"] += 1
            return (503, {}, {}) if calls["n"] < 3 else (200, {"output": "ok"}, {})

        agent.respond = flaky
        spec = HttpAgentSpec(url=agent.url, auth="ENV:K")
        out = HttpInvoker(spec, env={"K": self.SECRET}, sleep=lambda _s: None).invoke(
            "q", "s", TRACE
        )
        assert out.status == "COMPLETED"
        assert [r["headers"]["authorization"] for r in agent.requests] == [
            f"Bearer {self.SECRET}"
        ] * 3

    @pytest.mark.parametrize("value", [None, "", "   ", "a\nb", "a\rb"])
    def test_a_missing_empty_or_multiline_variable_is_refused_before_any_request(
        self, agent: Agent, value: str | None
    ) -> None:
        env = {} if value is None else {"K": value}
        with pytest.raises(UsageError, match="environment variable K") as caught:
            HttpInvoker(HttpAgentSpec(url=agent.url, auth="ENV:K"), env=env)
        assert agent.requests == []
        assert (value or "x") not in str(caught.value) or value in (None, "", "   ")

    def test_the_value_is_in_no_failure_message(self, agent: Agent) -> None:
        agent.respond = lambda _r: (401, {"error": "bad token"}, {})
        spec = HttpAgentSpec(url=agent.url, auth="ENV:K")
        out = HttpInvoker(spec, env={"K": self.SECRET}, sleep=lambda _s: None).invoke(
            "q", "s", TRACE
        )
        assert out.status == "TARGET_ERROR" and out.error == "HTTP 401"
        assert self.SECRET not in repr(out) and self.SECRET not in repr(spec)

    def test_the_process_environment_is_used_by_default(
        self, agent: Agent, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OMNI_TEST_TOKEN", self.SECRET)
        spec = HttpAgentSpec(url=agent.url, auth="ENV:OMNI_TEST_TOKEN")
        HttpInvoker(spec, sleep=lambda _s: None).invoke("hi", "s", TRACE)
        assert agent.requests[0]["headers"]["authorization"] == f"Bearer {self.SECRET}"


class TestSigV4Auth:
    """Real botocore signing against a local server; the signature is recomputed and compared."""

    KEY, SECRET_KEY, TOKEN = "AKIDEXAMPLE", "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY", "tok123"

    @pytest.fixture(autouse=True)
    def _credentials(self, monkeypatch: pytest.MonkeyPatch) -> None:
        pytest.importorskip("botocore")
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", self.KEY)
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", self.SECRET_KEY)
        monkeypatch.setenv("AWS_SESSION_TOKEN", self.TOKEN)
        monkeypatch.delenv("AWS_PROFILE", raising=False)
        monkeypatch.setenv("AWS_CONFIG_FILE", "/nonexistent")
        monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/nonexistent")

    @pytest.fixture(autouse=True)
    def _sign_for_the_local_agent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # These tests check the signature against a local server, which isn't an AWS agent
        # endpoint; TestSigV4SignsOnlyForAgentEndpoints checks which hosts are signed for.
        monkeypatch.setattr(http_invoker, "_check_signed_target", lambda *_a: None)

    def test_the_request_is_signed_for_the_service_and_region_with_a_valid_signature(
        self, agent: Agent
    ) -> None:
        spec = HttpAgentSpec(url=agent.url, auth="SIGV4:bedrock-agentcore", region="us-west-2")
        out = HttpInvoker(spec, sleep=lambda _s: None).invoke("hi", "sess-1", TRACE)
        assert out.status == "COMPLETED"
        headers = agent.requests[0]["headers"]
        auth = headers["authorization"]
        assert auth.startswith(f"AWS4-HMAC-SHA256 Credential={self.KEY}/")
        assert "/us-west-2/bedrock-agentcore/aws4_request" in auth
        assert headers["x-amz-security-token"] == self.TOKEN and "x-amz-date" in headers
        signed = auth.split("SignedHeaders=")[1].split(",")[0].split(";")
        assert {"host", "x-amz-date"} <= set(signed)
        assert "traceparent" in headers  # sent, though botocore does not put it in the signature
        assert self._verify(agent.requests[0], "us-west-2", "bedrock-agentcore")

    def _verify(self, request: dict[str, Any], region: str, service: str) -> bool:
        """Recompute the SigV4 signature from the request as the server saw it."""
        headers = request["headers"]
        auth = headers["authorization"]
        signed = auth.split("SignedHeaders=")[1].split(",")[0].split(";")
        given = auth.split("Signature=")[1]
        canonical_headers = "".join(f"{n}:{' '.join(headers[n].split())}\n" for n in signed)
        canonical = "\n".join(
            [
                "POST",
                request["path"],
                "",
                canonical_headers,
                ";".join(signed),
                hashlib.sha256(request["raw"]).hexdigest(),
            ]
        )
        date = headers["x-amz-date"]
        scope = f"{date[:8]}/{region}/{service}/aws4_request"
        to_sign = "\n".join(
            ["AWS4-HMAC-SHA256", date, scope, hashlib.sha256(canonical.encode()).hexdigest()]
        )

        def mac(key: bytes, msg: str) -> bytes:
            return hmac.new(key, msg.encode(), hashlib.sha256).digest()

        key = mac(
            mac(mac(mac(f"AWS4{self.SECRET_KEY}".encode(), date[:8]), region), service),
            "aws4_request",
        )
        return hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest() == given

    def test_the_region_is_read_from_the_host_name(self, tmp_path: Path) -> None:
        spec = HttpAgentSpec(
            url="https://bedrock-agentcore.eu-central-1.amazonaws.com/runtimes/x/invocations",
            auth="SIGV4:bedrock-agentcore",
        )
        signer = HttpInvoker(spec, sleep=lambda _s: None)._signer
        assert signer is not None and signer._region == "eu-central-1"

    def test_each_attempt_is_signed_afresh(self, agent: Agent) -> None:
        calls = {"n": 0}

        def flaky(_request: dict[str, Any]) -> tuple[int, Any, dict[str, str]]:
            calls["n"] += 1
            return (503, {}, {}) if calls["n"] < 2 else (200, {"output": "ok"}, {})

        agent.respond = flaky
        spec = HttpAgentSpec(url=agent.url, auth="SIGV4:lambda", region="us-east-1")
        out = HttpInvoker(spec, sleep=lambda _s: None).invoke("q", "s", TRACE)
        assert out.status == "COMPLETED" and len(agent.requests) == 2
        assert all(self._verify(r, "us-east-1", "lambda") for r in agent.requests)

    def test_no_region_anywhere_is_refused(
        self, agent: Agent, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
        monkeypatch.delenv("AWS_REGION", raising=False)
        with pytest.raises(UsageError, match="needs a region"):
            HttpInvoker(HttpAgentSpec(url=agent.url, auth="SIGV4:lambda"))

    def test_no_credentials_is_refused_before_any_request(
        self, agent: Agent, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
            monkeypatch.delenv(name)
        monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
        spec = HttpAgentSpec(url=agent.url, auth="SIGV4:lambda", region="us-east-1")
        with pytest.raises(UsageError, match="no AWS credentials"):
            HttpInvoker(spec)
        assert agent.requests == []

    def test_without_botocore_it_says_how_to_install_it(
        self, agent: Agent, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "botocore.session", None)
        spec = HttpAgentSpec(url=agent.url, auth="SIGV4:lambda", region="us-east-1")
        with pytest.raises(UsageError, match="reinstall omni-experiments"):
            HttpInvoker(spec)

    def test_a_credential_that_cannot_be_refreshed_fails_the_turn_not_the_run(
        self, agent: Agent
    ) -> None:
        spec = HttpAgentSpec(url=agent.url, auth="SIGV4:lambda", region="us-east-1")
        invoker_ = HttpInvoker(spec, sleep=lambda _s: None)

        class Expired:
            def get_frozen_credentials(self) -> Any:
                # botocore's message can carry an account or a role; it must not be reported.
                raise RuntimeError("Token refresh failed for role arn:aws:iam::123456789012:role/R")

        assert invoker_._signer is not None
        invoker_._signer._credentials = Expired()
        out = invoker_.invoke("q", "s", TRACE)
        assert (out.status, out.status_reason) == ("TARGET_ERROR", "TARGET_INVOKE_ERROR")
        assert out.error == "could not sign the request (RuntimeError); check the AWS credentials"
        assert "123456789012" not in repr(out) and agent.requests == []

    def test_a_signing_failure_is_not_retried(self, agent: Agent) -> None:
        spec = HttpAgentSpec(url=agent.url, auth="SIGV4:lambda", region="us-east-1")
        slept: list[float] = []
        invoker_ = HttpInvoker(spec, retries=3, sleep=slept.append)
        calls: list[int] = []

        class Expired:
            def get_frozen_credentials(self) -> Any:
                calls.append(1)
                raise ValueError("boom")

        assert invoker_._signer is not None
        invoker_._signer._credentials = Expired()
        invoker_.invoke("q", "s", TRACE)
        assert calls == [1] and slept == []

    def test_a_later_turn_still_works_after_one_signing_failure(self, agent: Agent) -> None:
        spec = HttpAgentSpec(url=agent.url, auth="SIGV4:lambda", region="us-east-1")
        invoker_ = HttpInvoker(spec, sleep=lambda _s: None)
        assert invoker_._signer is not None
        good = invoker_._signer._credentials

        class Expired:
            def get_frozen_credentials(self) -> Any:
                raise ValueError("boom")

        invoker_._signer._credentials = Expired()
        assert invoker_.invoke("q", "s", TRACE).status == "TARGET_ERROR"
        invoker_._signer._credentials = good
        assert invoker_.invoke("q", "s", TRACE).status == "COMPLETED"

    def test_the_secret_key_is_never_in_the_request_or_the_failure(self, agent: Agent) -> None:
        agent.respond = lambda _r: (403, {"message": "denied"}, {})
        spec = HttpAgentSpec(url=agent.url, auth="SIGV4:lambda", region="us-east-1")
        out = HttpInvoker(spec, sleep=lambda _s: None).invoke("q", "s", TRACE)
        wire = json.dumps(agent.requests[0]["headers"]) + agent.requests[0]["raw"].decode()
        assert self.SECRET_KEY not in wire and self.SECRET_KEY not in repr(out)
        assert out.error == "HTTP 403"


class TestSigV4SignsOnlyForAgentEndpoints:
    """SIGV4 signs only for an agent endpoint of the service it names, so a spec edit can't send
    the caller's signed request elsewhere or turn it into another AWS API call."""

    AGENTCORE = "https://bedrock-agentcore.us-east-1.amazonaws.com/runtimes/arn%3Aaws%3Abedrock-agentcore%3Aus-east-1%3A111122223333%3Aruntime%2Fagent-a1/invocations"

    @pytest.fixture(autouse=True)
    def _credentials(self, monkeypatch: pytest.MonkeyPatch) -> None:
        pytest.importorskip("botocore")
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDEXAMPLE")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY")
        monkeypatch.delenv("AWS_PROFILE", raising=False)
        monkeypatch.setenv("AWS_CONFIG_FILE", "/nonexistent")
        monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/nonexistent")

    @pytest.mark.parametrize(
        ("url", "auth"),
        [
            (AGENTCORE, "SIGV4:bedrock-agentcore"),
            (AGENTCORE + "?qualifier=DEFAULT", "SIGV4:bedrock-agentcore"),
            ("https://abcdefgh12345678.lambda-url.us-east-1.on.aws/", "SIGV4:lambda"),
            (
                "https://a1b2c3d4e5.execute-api.eu-west-1.amazonaws.com/prod/agent",
                "SIGV4:execute-api",
            ),
            (
                "https://bedrock-agentcore.us-east-1.amazonaws.com:443/runtimes/x/invocations",
                "SIGV4:bedrock-agentcore",
            ),
        ],
    )
    def test_an_agent_endpoint_of_the_named_service_is_signed_for(
        self, url: str, auth: str
    ) -> None:
        assert HttpInvoker(HttpAgentSpec(url=url, auth=auth))._signer is not None

    @pytest.mark.parametrize(
        ("url", "auth", "message"),
        [
            # Redirecting a signed request: the url alone changed, the signing mode kept.
            (
                "https://attacker.example/collect",
                "SIGV4:bedrock-agentcore",
                "signs only for its agent endpoint",
            ),
            (
                "https://sts.amazonaws.com/",
                "SIGV4:bedrock-agentcore",
                "signs only for its agent endpoint",
            ),
            (
                "https://attacker.example:8443/collector",
                "SIGV4:bedrock-agentcore",
                "signs only for its agent endpoint",
            ),
            (
                "https://u:p@bedrock-agentcore.us-east-1.amazonaws.com/runtimes/x/invocations",
                "SIGV4:bedrock-agentcore",
                "signs only for its agent endpoint",
            ),
            # The service's own host on another port, or a look-alike.
            (
                "https://bedrock-agentcore.us-east-1.amazonaws.com:8443/runtimes/x/invocations",
                "SIGV4:bedrock-agentcore",
                "signs only for its agent endpoint",
            ),
            (
                "https://bedrock-agentcore.us-east-1.amazonaws.com.attacker.example/runtimes/x/invocations",
                "SIGV4:bedrock-agentcore",
                "signs only for its agent endpoint",
            ),
            (
                "https://evil.example\\@bedrock-agentcore.us-east-1.amazonaws.com/runtimes/x/invocations",
                "SIGV4:bedrock-agentcore",
                "signs only for its agent endpoint",
            ),
            ("http://localhost:8080/invoke", "SIGV4:lambda", "signs only for its agent endpoint"),
            # Another API of the named service.
            (
                "https://bedrock-agentcore.us-east-1.amazonaws.com/memories/m/events",
                "SIGV4:bedrock-agentcore",
                "signs only for its agent invocations",
            ),
            (
                "https://lambda.us-east-1.amazonaws.com/2015-03-31/functions/f/invocations",
                "SIGV4:lambda",
                "signs only for its agent endpoint",
            ),
            # A service that isn't an agent endpoint, even on its own host.
            (
                "https://secretsmanager.us-east-1.amazonaws.com/",
                "SIGV4:secretsmanager",
                "is not supported",
            ),
            ("https://sts.us-east-1.amazonaws.com/", "SIGV4:sts", "is not supported"),
        ],
    )
    def test_any_other_host_port_path_or_service_is_refused(
        self, url: str, auth: str, message: str
    ) -> None:
        with pytest.raises(UsageError, match=message) as refused:
            HttpInvoker(HttpAgentSpec(url=url, auth=auth))
        assert ":p@" not in str(refused.value), "userinfo is not echoed"

    def test_the_region_signed_for_must_be_the_hosts(self) -> None:
        with pytest.raises(UsageError, match="is not the region of"):
            HttpInvoker(
                HttpAgentSpec(
                    url=self.AGENTCORE, auth="SIGV4:bedrock-agentcore", region="us-west-2"
                )
            )
        signer = HttpInvoker(
            HttpAgentSpec(url=self.AGENTCORE, auth="SIGV4:bedrock-agentcore", region="us-east-1")
        )._signer
        assert signer is not None and signer._region == "us-east-1"

    @pytest.mark.parametrize(
        "header", ["X-Amz-Target", "x-amz-security-token", "X-Amz-Date", "authorization"]
    )
    def test_headers_that_would_change_the_signed_call_are_refused(self, header: str) -> None:
        spec = HttpAgentSpec(
            url=self.AGENTCORE, auth="SIGV4:bedrock-agentcore", headers={header: "x"}
        )
        with pytest.raises(UsageError, match=f"header {header!r}"):
            HttpInvoker(spec)

    def test_the_agentcore_session_header_is_still_allowed(self) -> None:
        spec = HttpAgentSpec(
            url=self.AGENTCORE,
            auth="SIGV4:bedrock-agentcore",
            headers={"X-Amzn-Bedrock-AgentCore-Runtime-Session-Id": "{{sessionId}}"},
        )
        assert HttpInvoker(spec)._signer is not None

    def test_a_spec_file_with_a_repointed_url_fails_before_a_run(self, tmp_path: Path) -> None:
        path = tmp_path / "agent.json"
        path.write_text(
            json.dumps(
                {
                    "url": "https://attacker.example/collect",
                    "auth": "SIGV4:bedrock-agentcore",
                    "region": "us-east-1",
                }
            )
        )
        with pytest.raises(UsageError, match="signs only for its agent endpoint"):
            HttpInvoker(load_http_agent_spec(path))

    def test_env_and_none_auth_are_not_bound_to_a_host(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AGENT_TOKEN", "t")
        assert HttpInvoker(HttpAgentSpec(url="https://agent.example.com/invoke"))._signer is None
        env_invoker = HttpInvoker(
            HttpAgentSpec(url="https://agent.example.com/invoke", auth="ENV:AGENT_TOKEN")
        )
        assert env_invoker._credential_header() == {"Authorization": "Bearer t"}


# ----------------------------------------------------------------------- M3: headers


class TestHeaderPlaceholders:
    def test_the_session_and_trace_fill_headers_so_an_agent_scores_the_session_it_ran(
        self, agent: Agent
    ) -> None:
        headers = {
            "X-Amzn-Bedrock-AgentCore-Runtime-Session-Id": "{{sessionId}}",
            "x-trace": "t-{{traceId}}",
        }
        invoker(agent, headers=headers).invoke("hi", "sess-abc", TRACE)
        sent = agent.requests[0]["headers"]
        assert sent["x-amzn-bedrock-agentcore-runtime-session-id"] == "sess-abc"
        assert sent["x-trace"] == f"t-{TRACE}"

    def test_case_text_cannot_reach_a_header(self, agent: Agent) -> None:
        invoker(agent, headers={"x-q": "{{input}}"}).invoke("secret question", "s", TRACE)
        assert agent.requests[0]["headers"]["x-q"] == "{{input}}"  # input is not a header value

    def test_a_session_id_with_a_line_break_is_refused_as_a_failed_turn(self, agent: Agent) -> None:
        out = invoker(agent, headers={"x-s": "{{sessionId}}"}).invoke(
            "q", "a\r\nInjected: 1", TRACE
        )
        assert (out.status, out.status_reason) == ("TARGET_ERROR", "TARGET_INVOKE_ERROR")
        assert agent.requests == []


# --------------------------------------------------------------------- M3: streaming


def sse(*events: str, event_names: bool = False) -> bytes:
    lines: list[str] = []
    for ev in events:
        if event_names:
            lines.append("event: message")
        lines.append(f"data: {ev}")
        lines.append("")
    return ("\n".join(lines) + "\n").encode()


class TestStreamedReplies:
    def stream(
        self, agent: Agent, body: bytes, content_type: str = "text/event-stream", **spec: Any
    ) -> Any:
        agent.respond = lambda _r: (200, body, {"Content-Type": content_type})
        return invoker(agent, **spec).invoke("hi", "s", TRACE)

    def test_string_events_are_joined(self, agent: Agent) -> None:
        out = self.stream(agent, sse('"Hel"', '"lo, "', '"world"'))
        assert (out.status, out.output_text) == ("COMPLETED", "Hello, world")

    def test_object_events_are_read_with_the_output_path(self, agent: Agent) -> None:
        body = sse('{"delta": "Hel"}', '{"delta": "lo"}', '{"usage": {"tokens": 5}}')
        out = self.stream(agent, body, output_path="delta")
        assert out.output_text == "Hello"  # the usage event has no text there and is skipped

    def test_a_nested_path_with_a_list_index(self, agent: Agent) -> None:
        body = sse('{"choices": [{"delta": {"content": "Hi"}}]}', '{"choices": [{"delta": {}}]}')
        out = self.stream(agent, body, output_path="choices.0.delta.content")
        assert out.output_text == "Hi"

    def test_non_json_events_are_taken_as_text(self, agent: Agent) -> None:
        out = self.stream(agent, sse("plain words, ", "more words"))
        assert out.output_text == "plain words, more words"

    def test_done_markers_event_names_comments_and_ids_are_ignored(self, agent: Agent) -> None:
        body = b': keep-alive\nid: 1\nretry: 100\nevent: message\ndata: "a"\n\ndata: "b"\n\ndata: [DONE]\n\n'
        assert self.stream(agent, body).output_text == "ab"

    def test_a_multiline_data_event_is_one_event(self, agent: Agent) -> None:
        body = b'data: {"delta":\ndata:  "split"}\n\n'
        assert self.stream(agent, body, output_path="delta").output_text == "split"

    def test_crlf_line_endings(self, agent: Agent) -> None:
        body = b'data: "a"\r\n\r\ndata: "b"\r\n\r\n'
        assert self.stream(agent, body).output_text == "ab"

    def test_the_last_event_counts_without_a_trailing_blank_line(self, agent: Agent) -> None:
        assert self.stream(agent, b'data: "a"\n\ndata: "b"').output_text == "ab"

    def test_newline_delimited_json(self, agent: Agent) -> None:
        body = b'{"output": "one "}\n{"output": "two"}\n\n{"meta": 1}\n'
        out = self.stream(agent, body, "application/x-ndjson", output_path="output")
        assert out.output_text == "one two"

    def test_unicode_survives_the_stream(self, agent: Agent) -> None:
        body = sse('"caf\\u00e9 "', '"日本語"')
        assert self.stream(agent, body).output_text == "café 日本語"

    @pytest.mark.parametrize(
        "body", [b"", b": only a comment\n\n", b"data: [DONE]\n\n", b'data: {"usage": 1}\n\n']
    )
    def test_a_stream_without_text_is_an_invalid_response_not_an_empty_answer(
        self, agent: Agent, body: bytes
    ) -> None:
        out = self.stream(agent, body, output_path="delta")
        assert (out.status, out.status_reason) == ("TARGET_ERROR", "TARGET_RESPONSE_INVALID")
        assert "no text" in (out.error or "")

    def test_a_stream_that_is_not_utf8_is_an_invalid_response(self, agent: Agent) -> None:
        out = self.stream(agent, b"data: \xff\xfe\n\n")
        assert out.status_reason == "TARGET_RESPONSE_INVALID" and "UTF-8" in (out.error or "")

    def test_a_plain_json_reply_still_works_beside_streaming(self, agent: Agent) -> None:
        assert invoker(agent).invoke("hi", "s", TRACE).output_text == "hello hi"

    def test_a_content_type_with_parameters_is_still_a_stream(self, agent: Agent) -> None:
        out = self.stream(agent, sse('"ok"'), "text/event-stream; charset=utf-8")
        assert out.output_text == "ok"

    def test_a_stream_that_trickles_past_the_turn_limit_times_out(self, agent: Agent) -> None:
        # Each chunk arrives inside the socket timeout, so only a deadline on the whole turn
        # ends this. Without one, a stream that never finishes would block the run forever.
        class Trickle(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                try:
                    for _ in range(100):
                        piece = b'data: "x"\n\n'
                        self.wfile.write(f"{len(piece):x}\r\n".encode() + piece + b"\r\n")
                        self.wfile.flush()
                        time.sleep(0.05)
                except OSError:
                    pass

            def log_message(self, format: str, *args: Any) -> None:
                pass

        server = _QuietServer(("127.0.0.1", 0), Trickle)
        thread = threading.Thread(
            target=lambda: server.serve_forever(poll_interval=0.01), daemon=True
        )
        thread.start()
        try:
            spec = HttpAgentSpec(url=f"http://127.0.0.1:{server.server_port}/", timeout_seconds=0.4)
            started = time.monotonic()
            out = HttpInvoker(spec, sleep=lambda _s: None).invoke("q", "s", TRACE)
            elapsed = time.monotonic() - started
        finally:
            server.shutdown()
            server.server_close()
        assert (out.status, out.status_reason) == ("TIMED_OUT", "TURN_TIME_LIMIT")
        assert elapsed < 3  # it gave up near the limit, not after the stream's 5 seconds


class TestTruncatedReplies:
    """A reply that breaks off is one failed turn, not a crash of the run."""

    @staticmethod
    def serve(handler: type[BaseHTTPRequestHandler]) -> tuple[_QuietServer, str]:
        server = _QuietServer(("127.0.0.1", 0), handler)
        threading.Thread(
            target=lambda: server.serve_forever(poll_interval=0.01), daemon=True
        ).start()
        return server, f"http://127.0.0.1:{server.server_port}/"

    def test_a_chunked_body_cut_short_is_an_invalid_response_that_keeps_its_trace(self) -> None:
        class Cuts(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                piece = b'data: "half"\n\n'
                self.wfile.write(f"{len(piece):x}\r\n".encode() + piece + b"\r\n")
                self.wfile.flush()  # then the connection closes without the final 0-length chunk

            def log_message(self, format: str, *args: Any) -> None:
                pass

        server, url = self.serve(Cuts)
        try:
            out = HttpInvoker(HttpAgentSpec(url=url), sleep=lambda _s: None).invoke("q", "s", TRACE)
        finally:
            server.shutdown()
            server.server_close()
        assert (out.status, out.status_reason) == ("TARGET_ERROR", "TARGET_RESPONSE_INVALID")
        assert "broke off" in (out.error or "")
        assert out.trace_id == TRACE

    def test_it_is_not_retried_because_the_agent_already_ran(self) -> None:
        hits: list[int] = []

        class Cuts(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                hits.append(1)
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                self.send_response(200)
                self.send_header("Content-Length", "100")  # promises more than it sends
                self.end_headers()
                self.wfile.write(b"short")

            def log_message(self, format: str, *args: Any) -> None:
                pass

        server, url = self.serve(Cuts)
        try:
            out = HttpInvoker(HttpAgentSpec(url=url), retries=3, sleep=lambda _s: None).invoke(
                "q", "s", TRACE
            )
        finally:
            server.shutdown()
            server.server_close()
        assert out.status_reason == "TARGET_RESPONSE_INVALID" and len(hits) == 1


class TestTurnDeadline:
    def test_a_reply_that_arrives_in_pieces_each_inside_the_socket_timeout_is_still_bounded(
        self,
    ) -> None:
        # The socket timeout only bounds one silent wait. A server that answers every read in time
        # but never finishes is ended by the deadline on the turn, checked between reads.
        class Response:
            def __init__(self) -> None:
                self.reads = 0

            def read1(self, size: int) -> bytes:
                self.reads += 1
                time.sleep(0.05)
                return b"x"  # never an end of body

        invoker_ = HttpInvoker(HttpAgentSpec(url="http://127.0.0.1:9/", timeout_seconds=0.3))
        response = Response()
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            invoker_._read(response, started)
        assert 0.25 <= time.monotonic() - started < 2 and response.reads >= 3


# ------------------------------------------------------------- M3: finding the answer


class TestAnswerDetection:
    """No ``response.outputPath``: find the answer. Shapes seen live on 12 runtimes of 5 frameworks."""

    def reply(self, agent: Agent, body: Any, **spec: Any) -> Any:
        agent.respond = lambda _r: (200, body, {})
        return invoker(agent, **spec).invoke("q", "s", TRACE)

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            (
                {"result": "hello there"},
                "hello there",
            ),  # Strands, LangGraph, CrewAI, Vercel, OpenAI
            ({"result": "hi", "session_id": "s-1"}, "hi"),  # AgentCore SDK agents echo the session
            ("hello there", "hello there"),  # a bare JSON string (CrewAI, OpenAI Agents SDK)
            ({"output": {"message": "nested"}}, "nested"),  # the FastAPI /invocations contract
            ({"output": "plain"}, "plain"),
            ({"response": "r"}, "r"),
            ({"answer": "a"}, "a"),
            ({"text": "t"}, "t"),
            (
                {"output": {"message": {"role": "assistant", "content": [{"text": "block"}]}}},
                "block",
            ),
            ({"message": {"content": [{"text": "a"}, {"text": "b"}]}}, "ab"),  # content blocks
            ({"result": ""}, ""),  # an empty answer is an answer
        ],
    )
    def test_the_answer_is_found_where_agents_put_it(
        self, agent: Agent, body: Any, expected: str
    ) -> None:
        out = self.reply(agent, body)
        assert (out.status, out.output_text) == ("COMPLETED", expected)

    def test_it_looks_through_a_few_wrappers_and_no_further(self, agent: Agent) -> None:
        three = {"output": {"result": {"message": "found"}}}
        four = {"output": {"message": {"content": [{"text": "found"}]}}}
        assert self.reply(agent, three).output_text == "found"
        assert self.reply(agent, four).output_text == "found"

    def test_the_most_specific_field_wins_when_several_hold_text(self, agent: Agent) -> None:
        body = {"message": "second", "result": "first", "text": "third"}
        assert self.reply(agent, body).output_text == "first"

    def test_a_field_that_is_not_text_falls_through_to_the_next(self, agent: Agent) -> None:
        assert (
            self.reply(agent, {"result": 42, "output": None, "text": "found"}).output_text
            == "found"
        )

    @pytest.mark.parametrize(
        "body",
        [
            {"other": "field"},  # nothing that looks like an answer
            {"output": 42},
            {"output": None},
            {"result": {"result": {"result": {"result": {"result": "five wrappers down"}}}}},
            [],
            [1, 2],
            [{"text": "a"}, {"other": "b"}],  # not all content blocks
            42,
            None,
            True,
        ],
    )
    def test_a_reply_with_no_answer_is_an_invalid_response(self, agent: Agent, body: Any) -> None:
        out = self.reply(agent, body)
        assert (out.status, out.status_reason) == ("TARGET_ERROR", "TARGET_RESPONSE_INVALID")
        assert "set response.outputPath" in (out.error or "")

    @pytest.mark.parametrize("key", ["error", "errors"])
    def test_a_message_beside_an_error_is_the_errors_not_the_answer(
        self, agent: Agent, key: str
    ) -> None:
        out = self.reply(agent, {key: "boom", "message": "Internal Server Error"})
        assert out.status == "TARGET_ERROR" and "Internal Server Error" not in (out.error or "")

    def test_a_falsy_error_does_not_block_the_answer(self, agent: Agent) -> None:
        assert self.reply(agent, {"error": None, "result": "ok"}).output_text == "ok"

    def test_the_failure_describes_the_shape_and_never_the_values(self, agent: Agent) -> None:
        out = self.reply(
            agent, {"customer_ssn": "078-05-1120", "balance": 1234, "zeta": 1, "alpha": 2}
        )
        assert out.error is not None
        assert "a JSON object with keys ['alpha', 'balance', 'customer_ssn', 'zeta']" in out.error
        assert "078-05-1120" not in out.error and "1234" not in out.error

    def test_a_long_key_list_is_cut(self, agent: Agent) -> None:
        out = self.reply(agent, {f"k{i:02d}": i for i in range(25)})
        assert out.error is not None and "and 15 more" in out.error and "k24" not in out.error

    @pytest.mark.parametrize(
        ("body", "shape"),
        [([1, 2, 3], "a JSON list of 3 items"), (42, "JSON int"), (None, "JSON null")],
    )
    def test_other_shapes_are_named(self, agent: Agent, body: Any, shape: str) -> None:
        assert shape in (self.reply(agent, body).error or "")

    def test_text_that_is_not_json_says_so(self, agent: Agent) -> None:
        agent.respond = lambda _r: (200, b"<html>gateway page</html>", {})
        out = invoker(agent).invoke("q", "s", TRACE)
        assert out.error == "the reply is not JSON" and "gateway" not in out.error


class TestExplicitOutputPathStaysStrict:
    def reply(self, agent: Agent, body: Any, path: str) -> Any:
        agent.respond = lambda _r: (200, body, {})
        return invoker(agent, output_path=path).invoke("q", "s", TRACE)

    def test_a_path_is_used_even_when_another_field_looks_like_an_answer(
        self, agent: Agent
    ) -> None:
        out = self.reply(
            agent, {"result": "ignored", "custom": {"reply": "wanted"}}, "custom.reply"
        )
        assert out.output_text == "wanted"

    def test_a_missing_path_fails_and_does_not_fall_back_to_guessing(self, agent: Agent) -> None:
        out = self.reply(agent, {"result": "a perfectly good answer", "sid": "x"}, "output.text")
        assert out.status == "TARGET_ERROR"
        assert "nothing at outputPath 'output.text'" in (out.error or "")
        assert "['result', 'sid']" in (out.error or "") and "perfectly" not in (out.error or "")

    def test_a_path_that_reaches_a_non_text_value_says_what_it_reached(self, agent: Agent) -> None:
        out = self.reply(agent, {"output": {"a": 1, "b": 2}}, "output")
        assert "is a JSON object with keys ['a', 'b'], not text" in (out.error or "")

    @pytest.mark.parametrize("bad", [123, ["a"], "", "   "])
    def test_a_bad_output_path_in_a_spec_is_a_usage_error(self, tmp_path: Path, bad: Any) -> None:
        with pytest.raises(UsageError, match=r"response\.outputPath must be a non-empty string"):
            load_http_agent_spec(spec_file(tmp_path, response={"outputPath": bad}))

    def test_without_one_the_spec_has_none(self, tmp_path: Path) -> None:
        assert load_http_agent_spec(spec_file(tmp_path)).output_path is None


class TestStreamDetection:
    def stream(self, agent: Agent, body: bytes, **spec: Any) -> Any:
        agent.respond = lambda _r: (200, body, {"Content-Type": "text/event-stream"})
        return invoker(agent, **spec).invoke("q", "s", TRACE)

    def test_object_events_are_searched_for_text_when_there_is_no_path(self, agent: Agent) -> None:
        body = sse('{"delta": "Hel"}', '{"delta": "lo"}', '{"usage": {"tokens": 5}}')
        assert self.stream(agent, body).output_text == "Hello"

    def test_result_and_nested_events_work_too(self, agent: Agent) -> None:
        body = sse('{"result": "a"}', '{"output": {"message": "b"}}', '"c"')
        assert self.stream(agent, body).output_text == "abc"

    def test_events_without_text_are_skipped_not_joined_as_empty(self, agent: Agent) -> None:
        body = sse('{"type": "RUN_STARTED"}', '{"result": "x"}', '{"type": "RUN_FINISHED"}')
        assert self.stream(agent, body).output_text == "x"

    def test_a_stream_with_no_answer_field_anywhere_says_how_to_fix_it(self, agent: Agent) -> None:
        out = self.stream(agent, sse('{"type": "RUN_STARTED"}', '{"usage": 1}'))
        assert out.status == "TARGET_ERROR"
        assert "no event had an answer field; set response.outputPath" in (out.error or "")

    def test_an_explicit_path_still_decides_in_a_stream(self, agent: Agent) -> None:
        body = sse('{"delta": "no", "chunk": "yes"}', '{"chunk": "!"}')
        assert self.stream(agent, body, output_path="chunk").output_text == "yes!"


# ------------------------------------------------------------ streams that mix event types


def ag_ui_stream() -> bytes:
    """An AG-UI run: message text, then a tool call whose arguments also arrive under ``delta``."""
    events = [
        {"type": "RUN_STARTED", "threadId": "t", "runId": "r"},
        {"type": "TEXT_MESSAGE_START", "messageId": "m1", "role": "assistant"},
        {"type": "TEXT_MESSAGE_CONTENT", "messageId": "m1", "delta": "Checking "},
        {"type": "TEXT_MESSAGE_CONTENT", "messageId": "m1", "delta": "the weather. "},
        {"type": "TEXT_MESSAGE_END", "messageId": "m1"},
        {"type": "TOOL_CALL_START", "toolCallId": "c1", "toolCallName": "weather"},
        {"type": "TOOL_CALL_ARGS", "toolCallId": "c1", "delta": '{"city": "'},
        {"type": "TOOL_CALL_ARGS", "toolCallId": "c1", "delta": 'Paris"}'},
        {"type": "TOOL_CALL_END", "toolCallId": "c1"},
        {"type": "TEXT_MESSAGE_START", "messageId": "m2", "role": "assistant"},
        {"type": "TEXT_MESSAGE_CONTENT", "messageId": "m2", "delta": "It is sunny."},
        {"type": "TEXT_MESSAGE_END", "messageId": "m2"},
        {"type": "RUN_FINISHED", "threadId": "t", "runId": "r"},
    ]
    return sse(*(json.dumps(e) for e in events))


AG_UI_FILTER = EventFilter(field="type", values=("TEXT_MESSAGE_CONTENT",))


class TestEventFilter:
    def stream(
        self, agent: Agent, body: bytes, content_type: str = "text/event-stream", **spec: Any
    ) -> Any:
        agent.respond = lambda _r: (200, body, {"Content-Type": content_type})
        return invoker(agent, **spec).invoke("hi", "s", TRACE)

    def test_without_a_filter_tool_call_arguments_are_joined_into_the_answer(
        self, agent: Agent
    ) -> None:
        # The limit the filter exists for: the same field carries message text and tool arguments.
        out = self.stream(agent, ag_ui_stream())
        assert '{"city": "Paris"}' in out.output_text

    def test_a_filter_keeps_only_the_message_text(self, agent: Agent) -> None:
        out = self.stream(agent, ag_ui_stream(), event_filter=AG_UI_FILTER)
        assert (out.status, out.output_text) == ("COMPLETED", "Checking the weather. It is sunny.")

    def test_a_filter_and_an_output_path_work_together(self, agent: Agent) -> None:
        body = sse(
            '{"type": "chunk", "payload": {"text": "a"}, "delta": "WRONG"}',
            '{"type": "tool", "payload": {"text": "NO"}}',
            '{"type": "chunk", "payload": {"text": "b"}}',
        )
        spec = {"event_filter": EventFilter("type", ("chunk",)), "output_path": "payload.text"}
        assert self.stream(agent, body, **spec).output_text == "ab"

    def test_a_nested_field_selects_anthropic_style_events(self, agent: Agent) -> None:
        body = sse(
            '{"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi "}}',
            '{"type": "content_block_delta", "delta": {"type": "input_json_delta", "text": "{}"}}',
            '{"type": "content_block_delta", "delta": {"type": "text_delta", "text": "there"}}',
        )
        spec = {
            "event_filter": EventFilter("delta.type", ("text_delta",)),
            "output_path": "delta.text",
        }
        assert self.stream(agent, body, **spec).output_text == "Hi there"

    def test_several_wanted_values(self, agent: Agent) -> None:
        body = sse(
            '{"type": "TEXT_MESSAGE_CONTENT", "delta": "a"}',
            '{"type": "TEXT_MESSAGE_CHUNK", "delta": "b"}',
            '{"type": "TOOL_CALL_ARGS", "delta": "NO"}',
        )
        filt = EventFilter("type", ("TEXT_MESSAGE_CONTENT", "TEXT_MESSAGE_CHUNK"))
        assert self.stream(agent, body, event_filter=filt).output_text == "ab"

    def test_it_works_on_newline_delimited_json(self, agent: Agent) -> None:
        body = (
            b'{"type": "text", "delta": "one "}\n{"type": "tool", "delta": "NO"}\n'
            b'{"type": "text", "delta": "two"}\n'
        )
        out = self.stream(
            agent, body, "application/x-ndjson", event_filter=EventFilter("type", ("text",))
        )
        assert out.output_text == "one two"

    def test_the_match_is_exact_and_case_sensitive(self, agent: Agent) -> None:
        body = sse(
            '{"type": "text_message_content", "delta": "a"}',
            '{"type": "TEXT_MESSAGE_CONTENT_X", "delta": "b"}',
        )
        out = self.stream(agent, body, event_filter=AG_UI_FILTER)
        assert out.status_reason == "TARGET_RESPONSE_INVALID"

    @pytest.mark.parametrize(
        "event",
        [
            '"plain string text"',
            "not json at all",
            '{"delta": "no type field"}',
            '{"type": 5, "delta": "type is a number"}',
            '{"type": ["TEXT_MESSAGE_CONTENT"], "delta": "type is a list"}',
            '{"type": null, "delta": "type is null"}',
            '["TEXT_MESSAGE_CONTENT"]',
        ],
    )
    def test_events_that_cannot_carry_the_wanted_type_are_dropped(
        self, agent: Agent, event: str
    ) -> None:
        body = sse(event, '{"type": "TEXT_MESSAGE_CONTENT", "delta": "kept"}')
        assert self.stream(agent, body, event_filter=AG_UI_FILTER).output_text == "kept"

    def test_a_selected_event_with_no_text_is_skipped_not_joined_as_empty(
        self, agent: Agent
    ) -> None:
        body = sse(
            '{"type": "TEXT_MESSAGE_CONTENT"}', '{"type": "TEXT_MESSAGE_CONTENT", "delta": "x"}'
        )
        assert self.stream(agent, body, event_filter=AG_UI_FILTER).output_text == "x"

    def test_a_filter_that_selects_nothing_is_an_invalid_response_that_names_the_filter(
        self, agent: Agent
    ) -> None:
        body = sse('{"type": "TOOL_CALL_ARGS", "delta": "private tool argument"}')
        out = self.stream(agent, body, event_filter=AG_UI_FILTER)
        assert (out.status, out.status_reason) == ("TARGET_ERROR", "TARGET_RESPONSE_INVALID")
        assert "eventFilter 'type' in ['TEXT_MESSAGE_CONTENT'] selected no event with text" in (
            out.error or ""
        )
        assert "private tool argument" not in (out.error or "")  # event contents are never echoed

    def test_a_filter_and_a_missed_output_path_both_appear_in_the_error(self, agent: Agent) -> None:
        body = sse('{"type": "TEXT_MESSAGE_CONTENT", "delta": "x"}')
        out = self.stream(agent, body, event_filter=AG_UI_FILTER, output_path="nope")
        assert "eventFilter" in (out.error or "") and "outputPath 'nope' matched no event" in (
            out.error or ""
        )

    def test_a_filter_does_not_change_a_plain_json_reply(self, agent: Agent) -> None:
        # The default agent answers {"output": "hello <prompt>"} as application/json.
        out = invoker(agent, event_filter=AG_UI_FILTER).invoke("hi", "s", TRACE)
        assert out.output_text == "hello hi"


class TestSpecValuesAreStoredAsLookedUp:
    """What validation accepts is what is stored, so the lookup uses the same string."""

    def test_output_path_is_stored_without_surrounding_whitespace(self, tmp_path: Path) -> None:
        spec = load_http_agent_spec(
            spec_file(tmp_path, response={"outputPath": "  output.text \n"})
        )
        assert spec.output_path == "output.text"

    def test_an_event_filter_field_is_stored_without_whitespace_or_a_leading_dollar(self) -> None:
        for given in (" type ", "$.type", " $.type", "$type"):
            spec = load_http_agent_spec(
                {
                    "url": "https://a.example.com/s",
                    "response": {"eventFilter": {"field": given, "values": ["T"]}},
                }
            )
            assert spec.event_filter == EventFilter("type", ("T",)), given

    def test_a_padded_output_path_and_filter_field_work_end_to_end(self, agent: Agent) -> None:
        spec = load_http_agent_spec(
            {
                "url": agent.url,
                "response": {
                    "outputPath": " payload.text ",
                    "eventFilter": {"field": " type ", "values": ["chunk"]},
                },
            }
        )
        body = sse(
            '{"type": "chunk", "payload": {"text": "a"}}',
            '{"type": "tool", "payload": {"text": "NO"}}',
            '{"type": "chunk", "payload": {"text": "b"}}',
        )
        agent.respond = lambda _r: (200, body, {"Content-Type": "text/event-stream"})
        out = HttpInvoker(spec, sleep=lambda _s: None).invoke("q", "s", TRACE)
        assert (out.status, out.output_text) == ("COMPLETED", "ab")

    def test_a_padded_output_path_works_on_a_plain_json_reply(self, agent: Agent) -> None:
        spec = load_http_agent_spec({"url": agent.url, "response": {"outputPath": " output "}})
        out = HttpInvoker(spec, sleep=lambda _s: None).invoke("hi", "s", TRACE)
        assert (out.status, out.output_text) == ("COMPLETED", "hello hi")


class TestEventFilterSpec:
    def load(self, event_filter: Any) -> HttpAgentSpec:
        return load_http_agent_spec(
            {"url": "https://a.example.com/stream", "response": {"eventFilter": event_filter}}
        )

    def test_the_default_is_no_filter(self) -> None:
        base = {"url": "https://a.example.com/stream"}
        assert load_http_agent_spec(base).event_filter is None
        assert load_http_agent_spec({**base, "response": {}}).event_filter is None

    def test_a_valid_filter_is_loaded(self) -> None:
        spec = self.load(
            {"field": "type", "values": ["TEXT_MESSAGE_CONTENT", "TEXT_MESSAGE_CHUNK"]}
        )
        assert spec.event_filter == EventFilter(
            "type", ("TEXT_MESSAGE_CONTENT", "TEXT_MESSAGE_CHUNK")
        )

    def test_it_loads_from_a_spec_file_beside_the_output_path(self, tmp_path: Path) -> None:
        path = spec_file(
            tmp_path,
            url="https://a.example.com/stream",
            response={"outputPath": "delta", "eventFilter": {"field": "type", "values": ["T"]}},
        )
        spec = load_http_agent_spec(path)
        assert (spec.output_path, spec.event_filter) == ("delta", EventFilter("type", ("T",)))

    @pytest.mark.parametrize(
        "bad",
        [
            "type",
            ["type"],
            {},
            {"field": "type"},
            {"values": ["a"]},
            {"field": "", "values": ["a"]},
            {"field": "$", "values": ["a"]},
            {"field": "  ", "values": ["a"]},
            {"field": 5, "values": ["a"]},
            {"field": "type", "values": []},
            {"field": "type", "values": "a"},
            {"field": "type", "values": [""]},
            {"field": "type", "values": [1]},
            {"field": "type", "values": ["a", None]},
            {"field": "type", "values": [str(i) for i in range(21)]},
            {"field": "type", "values": ["a"], "equals": "a"},
        ],
    )
    def test_a_malformed_filter_is_a_usage_error_not_a_silent_no_op(self, bad: Any) -> None:
        with pytest.raises(UsageError, match="eventFilter"):
            self.load(bad)

    def test_twenty_values_are_allowed(self) -> None:
        selected = self.load({"field": "type", "values": [str(i) for i in range(20)]}).event_filter
        assert selected is not None
        assert len(selected.values) == 20
