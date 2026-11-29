# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pointing a refused or failed hosted run at the permission it probably lacked.

A hosted run uses the permissions of the experiment's execution role (``executionRoleArn``).
AgentCore checks some when the run is
started, and refuses the call with ``AccessDeniedException``. It checks others later, inside its
workflow, hours into the run (``GetDataset``, ``InvokeAgentRuntime``, the dataset's key); those do
not fail the start, they end the run ``RUNNER_FAILED`` with AgentCore's error in ``statusDetail``.
Results that cannot be written to the results log group end it ``RESULTS_WRITE_DENIED``.

An execution role adds its own refusals, with codes in the message: ``EXECUTION_ROLE_NOT_ASSUMABLE``
(the role's trust policy does not let the service assume it) and ``EXECUTION_ROLE_REQUIRED``
(IAM Identity Center credentials need an experiment with a role). Neither is a missing permission of
the caller's, so they get their own hints and never the "your own permissions" one.

A denied target check names its code too: ``TARGET_RUNTIME_CHECK_DENIED`` (the create's
GetAgentRuntime) and ``TARGET_ENDPOINT_DENIED`` (the start's GetAgentRuntimeEndpoint). AgentCore
denies a runtime or endpoint that doesn't exist in the account and Region as well, so their hints
say to check the ARN first.

The service's messages are IAM's, which name the action when they are the usual
"... is not authorized to perform: <action> on resource: <arn>". That is read here when it is
there; when the text has another shape, the hint still points at docs/permissions.md.
"""

from __future__ import annotations

import re

PERMISSIONS_DOC = '"Permissions for hosted runs" in docs/permissions.md'
ROLE_DOC = '"With an execution role" in docs/permissions.md'
# A client-side run makes AgentCore's calls (the agent, the dataset, scoring) with the caller's own
# credentials, not the execution role's.
CLIENT_SIDE_PERMISSIONS_DOC = '"Client-side runs" in docs/permissions.md'

_ROLE_NOT_ASSUMABLE = "EXECUTION_ROLE_NOT_ASSUMABLE"
_ROLE_REQUIRED = "EXECUTION_ROLE_REQUIRED"
_RUNTIME_CHECK_DENIED = "TARGET_RUNTIME_CHECK_DENIED"
_ENDPOINT_DENIED = "TARGET_ENDPOINT_DENIED"
# The service's refusal of an IAM Identity Center caller can name no code.
_IDC_NEEDS_ROLE = re.compile(r"executionRoleArn is required for IAM Identity Center", re.IGNORECASE)

_ACTION = re.compile(
    r"not authori[sz]ed to perform:?\s+([A-Za-z0-9-]+:[A-Za-z0-9*]+)", re.IGNORECASE
)
_RESOURCE = re.compile(r"on resource:?\s+(\S+)", re.IGNORECASE)
_DENIAL = re.compile(
    r"AccessDenied|not authori[sz]ed|Unauthori[sz]ed|is not allowed to|explicit deny",
    re.IGNORECASE,
)


def looks_like_a_denial(text: str | None) -> bool:
    """True when ``text`` reads as a permission refusal (IAM's wording or an AccessDenied code)."""
    return bool(text and _DENIAL.search(text))


def missing_permission(text: str | None) -> str | None:
    """``<action> on <resource>`` (or just ``<action>``) from an IAM-style message, else None."""
    if not text:
        return None
    action = _ACTION.search(text)
    if action is None:
        return None
    resource = _RESOURCE.search(text)
    if resource is None:
        return action.group(1)
    return f"{action.group(1)} on {resource.group(1).rstrip('.,;')}"


def role_error_hint(message: str | None) -> str | None:
    """A hint for a refusal about the experiment's execution role, else None."""
    if not message:
        return None
    if _ROLE_NOT_ASSUMABLE in message:
        return (
            "The service could not assume the experiment's execution role. The role's trust "
            "policy must let the CloudWatch service principal assume it, with aws:SourceAccount "
            f"and aws:SourceArn conditions. {ROLE_DOC} has the policy."
        )
    if _ROLE_REQUIRED in message or _IDC_NEEDS_ROLE.search(message):
        return (
            "IAM Identity Center credentials need an experiment with an execution role. Create "
            "it with --execution-role-arn (on run, or on start with its create flags), or use "
            f"an experiment that already has one. See {ROLE_DOC}."
        )
    return target_denial_hint(message)


def target_denial_hint(message: str | None) -> str | None:
    """A hint for a denied check of the target's runtime or endpoint, else None."""
    if not message:
        return None
    if _RUNTIME_CHECK_DENIED in message:
        return (
            "AgentCore denies GetAgentRuntime for a runtime that doesn't exist in this account "
            "and Region too. Check the runtime ARN first, then that the execution role allows "
            f"bedrock-agentcore:GetAgentRuntime on it. See {PERMISSIONS_DOC}."
        )
    if _ENDPOINT_DENIED in message:
        return (
            "AgentCore denies GetAgentRuntimeEndpoint for an endpoint that doesn't exist in this "
            "account and Region too. Check the endpoint ARN first, then that the execution role "
            f"allows bedrock-agentcore:GetAgentRuntimeEndpoint on it. See {PERMISSIONS_DOC}."
        )
    return None


def hosted_permission_hint(message: str | None) -> str:
    """For ``AccessDeniedException`` on starting a hosted run."""
    role = role_error_hint(message)
    if role is not None:
        return role
    missing = missing_permission(message)
    lead = f"Missing permission: {missing}." if missing else "A permission is probably missing."
    return (
        f"{lead} A hosted run uses its experiment's execution role; "
        f"{PERMISSIONS_DOC} lists what each needs."
    )


def late_failure_hint(reason: str | None, detail: str | None) -> str | None:
    """For a hosted run that started and then ended ``RUNNER_FAILED`` or ``RESULTS_WRITE_DENIED``."""
    if reason == "RESULTS_WRITE_DENIED":
        return (
            "Likely cause: the experiment's execution role cannot write to the results log "
            "group; it needs logs:CreateLogStream and "
            f"logs:PutLogEvents on it. See {PERMISSIONS_DOC}."
        )
    if reason != "RUNNER_FAILED":
        return None
    if looks_like_a_denial(detail):
        missing = missing_permission(detail)
        named = f" ({missing})" if missing else ""
        return (
            f"Likely cause: a missing permission{named}. AgentCore checks some permissions only "
            "after a run has started. They are the experiment's execution role's. "
            f"See {PERMISSIONS_DOC}."
        )
    return (
        f"If a permission is missing, {PERMISSIONS_DOC} lists what a hosted run needs "
        "(yours, or the execution role's)."
    )
