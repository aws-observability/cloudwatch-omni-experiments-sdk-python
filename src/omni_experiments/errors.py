# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Errors and the exit-code mapping."""

from __future__ import annotations

# Exit codes.
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_DID_NOT_FINISH = 2
EXIT_USAGE = 3

# Error codes that are retried with the same clientToken. The deployed service
# model names its 500 ``InternalServerException`` (retryable); ``InternalServiceException`` is
# the older name for it. ``ServiceUnavailableException`` is also what the client raises
# for a network failure.
OUTCOME_UNKNOWN_CODES = frozenset(
    {"ServiceUnavailableException", "InternalServerException", "InternalServiceException"}
)
# Throttling is refused before any work, so it is retryable but never applied. The service's
# rate limits are per account, shared by every caller in it, so the runner backs off from a
# throttle longer, and with jitter, than from a server error (see runner._Api).
THROTTLING_CODES = frozenset({"ThrottlingException"})
RETRYABLE_CODES = OUTCOME_UNKNOWN_CODES | THROTTLING_CODES
# HTTP 429 Too Many Requests: a throttle, whatever error code the body names.
HTTP_TOO_MANY_REQUESTS = 429


class ExperimentsError(Exception):
    """Base class for SDK errors that map to a process exit code."""

    exit_code: int = EXIT_USAGE


class UsageError(ExperimentsError):
    """Bad arguments, an unresolvable dataset or agent, or an invalid rule or dataset file."""

    exit_code = EXIT_USAGE


class ApiError(ExperimentsError):
    """An error returned by the Experiments API.

    ``code`` is the exception name (``ValidationException``, ``ConflictException``, ...).
    ``reason`` is the service's reason code when it has one (``RUN_TERMINAL``,
    ``RUN_DEFINITION_MISMATCH``, ``TRACE_ID_REQUIRED``, ...). For a ``ConflictException`` it is
    the ``conflictType``; for a ``ValidationException`` it is the code named in the message.
    """

    def __init__(
        self, code: str, message: str, reason: str | None = None, *, http_status: int | None = None
    ) -> None:
        super().__init__(f"{code}: {message}" + (f" [{reason}]" if reason else ""))
        self.code = code
        self.message = message
        self.reason = reason
        # The HTTP status of the reply, when the client saw one.
        self.http_status = http_status
        # Exit code when this error is fatal. An
        # AccessDeniedException that names RESULTS_WRITE_DENIED means the run has ended
        # DID_NOT_FINISH, which differs from the caller's own IAM being denied.
        # Only that exception: another error that merely echoes the token must not change the
        # exit code, which CI gates on.
        denied_write = code == "AccessDeniedException" and (
            reason == "RESULTS_WRITE_DENIED" or "RESULTS_WRITE_DENIED" in message
        )
        self.exit_code = EXIT_DID_NOT_FINISH if denied_write else EXIT_USAGE
        # What the runner did about a run this error may have left behind (set by the runner).
        self.run_note: str | None = None
        # What to try, for an error whose cause the SDK can point at (a missing permission).
        self.hint: str | None = None

    @property
    def throttled(self) -> bool:
        """True when the service refused the call for its rate limit (``ThrottlingException``, 429)."""
        return self.code in THROTTLING_CODES or self.http_status == HTTP_TOO_MANY_REQUESTS

    @property
    def retryable(self) -> bool:
        return self.code in RETRYABLE_CODES or self.throttled

    @property
    def outcome_unknown(self) -> bool:
        """True when the request may have been applied before the error (a 5xx or a lost reply).

        A validation, permission or throttling error is refused before any change, so it is not.
        """
        return self.code in OUTCOME_UNKNOWN_CODES
