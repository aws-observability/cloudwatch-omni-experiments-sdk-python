# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hints that point a refused or failed hosted run at the permission it lacked."""

from __future__ import annotations

from pathlib import Path

import pytest

from omni_experiments.permissions import (
    PERMISSIONS_DOC,
    ROLE_DOC,
    hosted_permission_hint,
    late_failure_hint,
    looks_like_a_denial,
    missing_permission,
    role_error_hint,
    target_denial_hint,
)

IAM = (
    "User: arn:aws:sts::111122223333:assumed-role/ci/job is not authorized to perform: "
    "bedrock-agentcore:StartBatchEvaluation on resource: "
    "arn:aws:bedrock-agentcore:us-east-1:111122223333:dataset/ds-1 because no "
    "identity-based policy allows the bedrock-agentcore:StartBatchEvaluation action"
)


class TestMissingPermission:
    def test_the_action_and_resource_are_read_from_iams_message(self) -> None:
        assert missing_permission(IAM) == (
            "bedrock-agentcore:StartBatchEvaluation on "
            "arn:aws:bedrock-agentcore:us-east-1:111122223333:dataset/ds-1"
        )

    def test_without_a_resource_it_is_just_the_action(self) -> None:
        assert missing_permission("not authorized to perform: logs:StartQuery") == "logs:StartQuery"

    def test_a_trailing_full_stop_is_not_part_of_the_resource(self) -> None:
        text = "is not authorized to perform: logs:StartQuery on resource: arn:aws:logs:r:a:g."
        assert missing_permission(text) == "logs:StartQuery on arn:aws:logs:r:a:g"

    def test_the_other_spelling_and_colon_free_form_are_read(self) -> None:
        assert missing_permission("is not authorised to perform kms:Decrypt") == "kms:Decrypt"

    @pytest.mark.parametrize("text", [None, "", "access denied", "ValidationException: bad"])
    def test_a_message_that_names_no_action_gives_none(self, text: str | None) -> None:
        assert missing_permission(text) is None


class TestLooksLikeADenial:
    @pytest.mark.parametrize(
        "text",
        [
            "AccessDeniedException: x",
            "User is not authorized to perform: a:B",
            "UnauthorizedOperation",
            "with an explicit deny in a service control policy",
        ],
    )
    def test_denials(self, text: str) -> None:
        assert looks_like_a_denial(text)

    @pytest.mark.parametrize(
        "text", [None, "", "a workflow step kept failing", "ThrottlingException"]
    )
    def test_other_failures_are_not(self, text: str | None) -> None:
        assert not looks_like_a_denial(text)


class TestHostedPermissionHint:
    def test_it_names_the_action_and_points_at_the_permissions_doc(self) -> None:
        hint = hosted_permission_hint(IAM)
        assert "Missing permission: bedrock-agentcore:StartBatchEvaluation on arn:" in hint
        assert PERMISSIONS_DOC in hint

    def test_without_a_readable_action_it_still_points_at_the_permissions_doc(self) -> None:
        hint = hosted_permission_hint("Forbidden")
        assert "probably missing" in hint and PERMISSIONS_DOC in hint
        assert "Missing permission:" not in hint


class TestLateFailureHint:
    def test_a_denial_that_ended_the_run_is_the_likely_cause_and_is_named(self) -> None:
        detail = "User: x is not authorized to perform: bedrock-agentcore:GetDataset on resource: r"
        hint = late_failure_hint("RUNNER_FAILED", detail)
        assert hint is not None
        assert hint.startswith(
            "Likely cause: a missing permission (bedrock-agentcore:GetDataset on r)"
        )
        assert PERMISSIONS_DOC in hint

    def test_a_denial_whose_action_cannot_be_read_is_still_flagged(self) -> None:
        hint = late_failure_hint("RUNNER_FAILED", "AccessDeniedException")
        assert hint is not None and hint.startswith("Likely cause: a missing permission.")

    @pytest.mark.parametrize("detail", ["a workflow step kept failing", None, ""])
    def test_another_runner_failure_only_gets_a_pointer(self, detail: str | None) -> None:
        hint = late_failure_hint("RUNNER_FAILED", detail)
        assert hint is not None and "Likely cause" not in hint
        assert hint.startswith("If a permission is missing") and PERMISSIONS_DOC in hint

    def test_a_refused_results_write_names_what_the_results_group_needs(self) -> None:
        hint = late_failure_hint("RESULTS_WRITE_DENIED", "AccessDeniedException on /aws/x")
        assert hint is not None
        assert "needs logs:CreateLogStream and logs:PutLogEvents on it" in hint

    @pytest.mark.parametrize("reason", ["STOPPED", "INTERNAL_ERROR", None])
    def test_other_reasons_get_nothing(self, reason: str | None) -> None:
        assert late_failure_hint(reason, "AccessDeniedException") is None


# What the service says about an execution role.
NOT_ASSUMABLE = (
    "EXECUTION_ROLE_NOT_ASSUMABLE: the service couldn't assume executionRoleArn "
    "arn:aws:iam::111122223333:role/runner. Its trust policy must allow sts:AssumeRole by the "
    "CloudWatch service principal, with an aws:SourceAccount condition on the experiment's "
    "account and an aws:SourceArn condition on the experiment's ARN"
)
REQUIRED_ON_RUN = (
    "EXECUTION_ROLE_REQUIRED: experiment exp-01M66VWDGTQHR21YQ46X52AXCZ has no executionRoleArn, "
    "which IAM Identity Center callers need to use it"
)
REQUIRED_ON_CREATE = (
    "EXECUTION_ROLE_REQUIRED: executionRoleArn is required when the caller signs in with IAM "
    "Identity Center"
)
REQUIRED_BY_FRONTEND = "executionRoleArn is required for IAM Identity Center callers"
TRY_AGAIN = (
    "The service couldn't assume the experiment's executionRoleArn right now (Throttling). "
    "Retry the request with the same clientToken"
)


class TestRoleErrorHint:
    def test_a_role_the_service_cannot_assume_points_at_the_trust_policy(self) -> None:
        hint = role_error_hint(NOT_ASSUMABLE)
        assert hint is not None
        assert "trust policy" in hint and "CloudWatch service principal" in hint
        assert "aws:SourceAccount" in hint and "aws:SourceArn" in hint
        assert ROLE_DOC in hint

    @pytest.mark.parametrize("message", [REQUIRED_ON_RUN, REQUIRED_ON_CREATE, REQUIRED_BY_FRONTEND])
    def test_identity_center_credentials_need_a_role_in_every_wording(self, message: str) -> None:
        hint = role_error_hint(message)
        assert hint is not None
        assert "IAM Identity Center" in hint and "execution role" in hint
        assert "--execution-role-arn" in hint  # the SDK can set the role now, so it names the flag
        assert "does not set one yet" not in hint
        assert ROLE_DOC in hint

    @pytest.mark.parametrize("message", [NOT_ASSUMABLE, REQUIRED_ON_RUN, REQUIRED_BY_FRONTEND])
    def test_a_role_hint_never_says_the_permissions_are_the_callers_own(self, message: str) -> None:
        hint = role_error_hint(message)
        assert hint is not None
        assert "your own permissions" not in hint and "Missing permission" not in hint

    @pytest.mark.parametrize(
        "message",
        [
            None,
            "",
            "ValidationException: bad",
            IAM,
            TRY_AGAIN,  # a retryable STS failure: the message already says what to do
            "executionRoleArn must belong to the calling account",
        ],
    )
    def test_other_messages_get_none(self, message: str | None) -> None:
        assert role_error_hint(message) is None


# What the service says when AgentCore denies a target check.
RUNTIME_CHECK_DENIED = (
    "TARGET_RUNTIME_CHECK_DENIED: arn:aws:iam::111122223333:role/runner was denied "
    "bedrock-agentcore:GetAgentRuntime on arn:aws:bedrock-agentcore:us-east-1:111122223333:"
    "runtime/agent-AbC123, or the runtime doesn't exist in this account and Region"
)
ENDPOINT_DENIED = (
    "TARGET_ENDPOINT_DENIED: AgentCore denied GetAgentRuntimeEndpoint on "
    "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/agent-AbC123/runtime-endpoint/"
    "DEFAULT (not authorized), or the endpoint doesn't exist in this account and Region"
)


class TestTargetDenialHint:
    def test_a_denied_runtime_check_says_to_check_the_runtime_arn_first(self) -> None:
        hint = target_denial_hint(RUNTIME_CHECK_DENIED)
        assert hint is not None
        assert "doesn't exist" in hint and "runtime ARN first" in hint
        assert "bedrock-agentcore:GetAgentRuntime on it" in hint and PERMISSIONS_DOC in hint

    def test_a_denied_endpoint_says_to_check_the_endpoint_arn_first(self) -> None:
        hint = target_denial_hint(ENDPOINT_DENIED)
        assert hint is not None
        assert "doesn't exist" in hint and "endpoint ARN first" in hint
        assert "bedrock-agentcore:GetAgentRuntimeEndpoint on it" in hint and PERMISSIONS_DOC in hint

    @pytest.mark.parametrize("message", [RUNTIME_CHECK_DENIED, ENDPOINT_DENIED])
    def test_create_and_start_refusals_get_the_target_hint(self, message: str) -> None:
        # main() reads role_error_hint for a refused create; a refused start uses the hosted hint.
        assert role_error_hint(message) == target_denial_hint(message)
        assert hosted_permission_hint(message) == target_denial_hint(message)

    @pytest.mark.parametrize(
        "message", [None, "", IAM, NOT_ASSUMABLE, "TARGET_RUNTIME_NOT_FOUND: x"]
    )
    def test_other_messages_get_none(self, message: str | None) -> None:
        assert target_denial_hint(message) is None


class TestHintsTellWhoseRoleTheyMean:
    @pytest.mark.parametrize("message", [NOT_ASSUMABLE, REQUIRED_ON_RUN])
    def test_a_refused_start_over_a_role_gets_the_role_hint_not_the_generic_one(
        self, message: str
    ) -> None:
        assert hosted_permission_hint(message) == role_error_hint(message)

    def test_the_generic_start_hint_names_the_execution_role(self) -> None:
        hint = hosted_permission_hint(IAM)
        assert "your own permissions" not in hint and "execution role" in hint

    def test_a_late_denial_may_be_the_callers_or_the_roles(self) -> None:
        hint = late_failure_hint("RUNNER_FAILED", "AccessDeniedException")
        assert hint is not None and "execution role" in hint

    def test_a_refused_results_write_may_be_the_callers_or_the_roles(self) -> None:
        hint = late_failure_hint("RESULTS_WRITE_DENIED", "denied")
        assert hint is not None and "execution role" in hint
        assert "needs logs:CreateLogStream and logs:PutLogEvents on it" in hint

    def test_another_runner_failure_pointer_covers_the_role_too(self) -> None:
        hint = late_failure_hint("RUNNER_FAILED", "a workflow step kept failing")
        assert hint is not None and "execution role" in hint and "Likely cause" not in hint


class TestPermissionsDocExample:
    """docs/permissions.md shows what the CLI prints for a refused start; it must match the code."""

    def test_the_hint_example_is_what_a_refused_start_prints(self) -> None:
        doc = (Path(__file__).parent.parent / "docs" / "permissions.md").read_text(encoding="utf-8")
        shown = next(
            line for line in doc.splitlines() if line.startswith("hint: Missing permission")
        )
        printed = "hint: " + hosted_permission_hint(
            "User: x is not authorized to perform: bedrock-agentcore:StartBatchEvaluation "
            "on resource: arn:aws:bedrock-agentcore:us-east-1:111122223333:dataset/ds-1"
        )
        assert shown == printed
        # And the error line above it names the same action and resource.
        error = next(line for line in doc.splitlines() if line.startswith("error: AccessDenied"))
        assert error.endswith(
            "is not authorized to perform: bedrock-agentcore:StartBatchEvaluation on resource: "
            "arn:aws:bedrock-agentcore:us-east-1:111122223333:dataset/ds-1"
        )
