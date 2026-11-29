# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deriving the experiment's target definition and a run's target from ``--agent-endpoint``."""

from __future__ import annotations

import pytest

from omni_experiments.errors import UsageError
from omni_experiments.targets import (
    check_experiment_target,
    describe_config,
    describe_definition,
    endpoint_belongs_to,
    hosted_target,
    https_origin,
    reported_target,
    runtime_endpoint_arn,
    split_runtime_arn,
)

RUNTIME = "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/agent-AbC123"


class TestRuntimeArns:
    def test_an_endpoint_arn_splits_into_the_runtime_and_the_endpoint_name(self) -> None:
        assert split_runtime_arn(RUNTIME + "/runtime-endpoint/live") == (RUNTIME, "live")
        assert split_runtime_arn(RUNTIME) == (RUNTIME, None)

    @pytest.mark.parametrize(
        "arn",
        [
            RUNTIME + "/runtime-endpoint/",
            RUNTIME + "/runtime-endpoint/a/b",
            "arn:aws:bedrock-agentcore:us-east-1:111122223333:gateway/g-1",
            "arn:aws:bedrock-agentcore:us-east-1:1234:runtime/agent",
            RUNTIME + "/extra",
        ],
    )
    def test_anything_else_is_refused(self, arn: str) -> None:
        with pytest.raises(UsageError, match="not an AgentCore Runtime ARN"):
            split_runtime_arn(arn)

    def test_a_runtime_arn_means_its_qualifier_endpoint_or_default(self) -> None:
        assert runtime_endpoint_arn(RUNTIME) == (RUNTIME, RUNTIME + "/runtime-endpoint/DEFAULT")
        assert runtime_endpoint_arn(RUNTIME, "live")[1] == RUNTIME + "/runtime-endpoint/live"
        endpoint = RUNTIME + "/runtime-endpoint/live"
        assert runtime_endpoint_arn(endpoint, "live")[1] == endpoint

    @pytest.mark.parametrize(
        ("endpoint", "belongs"),
        [
            (RUNTIME + "/runtime-endpoint/live", True),
            (RUNTIME + "/runtime-endpoint/", False),
            (RUNTIME + "/runtime-endpoint/a/b", False),
            (RUNTIME + "2/runtime-endpoint/live", False),
            (RUNTIME, False),
        ],
    )
    def test_belonging_is_the_services_prefix_rule(self, endpoint: str, belongs: bool) -> None:
        assert endpoint_belongs_to(endpoint, RUNTIME) is belongs


class TestHttpsOrigin:
    @pytest.mark.parametrize(
        ("url", "origin"),
        [
            ("https://agent.example.com/v1/invoke?x=1#f", "https://agent.example.com"),
            ("https://u:p@Agent.Example.com:8443/path", "https://agent.example.com:8443"),
            ("https://[::1]:8443/invoke", "https://[::1]:8443"),
        ],
    )
    def test_the_base_url_is_scheme_host_and_port(self, url: str, origin: str) -> None:
        assert https_origin(url) == origin


class TestDerivedTargets:
    def test_a_hosted_target_never_carries_a_version(self) -> None:
        target = hosted_target(RUNTIME, '{"prompt": "{{turn.input}}"}')
        assert target.definition == {"agentCoreRuntime": {"runtimeArn": RUNTIME}}
        assert target.config == {
            "agentCoreRuntime": {
                "endpointArn": RUNTIME + "/runtime-endpoint/DEFAULT",
                "requestTemplate": '{"prompt": "{{turn.input}}"}',
            }
        }

    def test_a_malformed_https_url_is_custom(self) -> None:
        target = reported_target("x", recorded="https://host:badport/x")
        assert target.kind == "custom"

    def test_an_endpoint_over_the_api_limit_is_refused(self) -> None:
        with pytest.raises(UsageError, match="at most 2048"):
            reported_target("x", recorded="e" * 2049)

    def test_as_custom_keeps_the_version_and_the_endpoint_without_secrets(self) -> None:
        https = reported_target("x", recorded="https://agent.example.com/invoke", version="3")
        assert https.as_custom().config == {
            "custom": {"version": "3", "endpoint": "https://agent.example.com/invoke"}
        }
        assert hosted_target(RUNTIME).as_custom().config == {
            "custom": {"endpoint": RUNTIME + "/runtime-endpoint/DEFAULT"}
        }
        local = reported_target("x", recorded="http://u:p@localhost:8080/a?t=1#f")
        assert local.config == {"custom": {"endpoint": "http://localhost:8080/a"}}
        assert reported_target("x", recorded="http://h:bad/x").config["custom"]["endpoint"] == (
            "http://h:bad/x"
        )

    def test_a_custom_target_may_carry_nothing(self) -> None:
        assert reported_target("", recorded="").config == {"custom": {}}


class TestKindCheck:
    def experiment(self, definition: dict[str, object]) -> dict[str, object]:
        return {"target": {"serviceName": "s", "environment": "e", "definition": definition}}

    def test_the_same_kind_passes(self) -> None:
        target = reported_target("prompt-v3", recorded="prompt-v3")
        check_experiment_target(self.experiment({"custom": {}}), target, "x")

    def test_another_kind_says_which_two_and_what_to_do(self) -> None:
        target = reported_target(RUNTIME, recorded=RUNTIME)
        https: dict[str, object] = {"httpsEndpoint": {"baseUrl": "https://a.example.com"}}
        with pytest.raises(UsageError) as caught:
            check_experiment_target(self.experiment(https), target, "pr-gate")
        message = str(caught.value)
        assert "'pr-gate' tests a httpsEndpoint target" in message and "agentCoreRuntime" in message
        assert "--experiment" in message

    def test_a_custom_experiment_takes_any_reported_run_as_custom_but_no_hosted_run(self) -> None:
        runtime = reported_target(RUNTIME, recorded=RUNTIME, version="5")
        sent = check_experiment_target(self.experiment({"custom": {}}), runtime, "x")
        assert sent.config == {
            "custom": {"version": "5", "endpoint": RUNTIME + "/runtime-endpoint/DEFAULT"}
        }
        with pytest.raises(UsageError, match="predates targets"):
            check_experiment_target(
                self.experiment({"custom": {}}), hosted_target(RUNTIME), "x", hosted=True
            )

    def test_an_experiment_with_no_target_is_a_mismatch_not_a_crash(self) -> None:
        with pytest.raises(UsageError, match="missing target"):
            check_experiment_target({}, reported_target("p", recorded="p"), "x")


class TestDescriptions:
    def test_a_definition_and_a_target_read_as_one_phrase(self) -> None:
        assert describe_definition({"agentCoreRuntime": {"runtimeArn": RUNTIME}}) == (
            f"agentCoreRuntime {RUNTIME}"
        )
        assert describe_definition({"custom": {}}) == "custom"
        assert describe_definition(None) == "-"
        assert describe_config({"httpsEndpoint": {"url": "https://a/x", "version": "7"}}) == (
            "httpsEndpoint https://a/x version 7"
        )
        assert describe_config({"custom": {}}) == "custom"
        assert describe_config(None) is None
