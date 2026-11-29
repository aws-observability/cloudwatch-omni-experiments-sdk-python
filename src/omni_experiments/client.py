# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The real Experiments API client.

:class:`BotoExperimentsApi` adapts a boto3-style client to :class:`ExperimentsApi`, and
:func:`create_client` builds that client. Together they are everything needed to point the
SDK at the real service; the run loop does not change.

The service is CloudWatch Omni (boto3 name ``cloudwatchomni``, SigV4 signing name
``cloudwatch``, wire protocol ``smithy-rpc-v2-cbor``). Its model, with the Experiments operations,
comes with botocore 1.44.14 and newer. ``ClientSettings.model_dir`` names another model directory,
read before botocore's own data (to try a newer model), laid out the way botocore expects:
``<model_dir>/<service>/<api-version>/service-2.json``.

Without an ``endpoint_url`` the client calls ``https://cloudwatch-omni.<region>.api.aws``.

Error responses are read defensively, so a reason code is found wherever the service puts it
(:func:`_reason`).

botocore is imported lazily, so commands that don't call AWS don't load it. Errors are recognised
by their shape (a ``response`` dict) and class name, not by importing botocore's exception
classes, for the same reason.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from omni_experiments._version import __version__
from omni_experiments.errors import ApiError, ExperimentsError, UsageError

if TYPE_CHECKING:
    from omni_experiments.types import JsonDict

# The boto3 service name of CloudWatch Omni.
PUBLISHED_SERVICE_NAME = "cloudwatchomni"

DEFAULT_REGION = "us-east-1"


def default_endpoint(region: str) -> str:
    """The Experiments API endpoint of a region: ``https://cloudwatch-omni.<region>.api.aws``."""
    return f"https://cloudwatch-omni.{region}.api.aws"


_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_REASON_TOKEN = re.compile(r"\b([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)\b")
# The SDK retries (with the same clientToken, see runner._Api); botocore must not stack its own
# retries underneath, or one logical call could be attempted far more times than intended.
_MAX_ATTEMPTS = 1

# Network failures that are worth retrying with the same clientToken.
_CONNECTION_ERRORS = frozenset(
    {
        "EndpointConnectionError",
        "ConnectTimeoutError",
        "ReadTimeoutError",
        "ConnectionClosedError",
        "ConnectionError",
    }
)
# botocore's text for a member the service model lacks: Unknown parameter in input: "name", ...
_UNKNOWN_CONFIG_FIELD = re.compile(
    r'Unknown parameter in input: "(experimentType|experimentConfig)"'
)
# A run's evaluators: StartExperimentRun.evaluators, or ReportedRunInfo.evaluators (in "run").
_UNKNOWN_RUN_EVALUATORS = re.compile(r'Unknown parameter in (input|run): "evaluators"')
# A run's description: StartExperimentRun.description, or ReportedRunInfo.description.
_UNKNOWN_RUN_DESCRIPTION = re.compile(r'Unknown parameter in (input|run): "description"')
# A run's dataset: an older model has no StartExperimentRun.dataset, and requires the dataset in
# CreateExperiment's experimentConfig.dataset.
_RUN_DATASET_PREDATES = re.compile(
    r'Unknown parameter in input: "dataset"'
    r'|Missing required parameter in experimentConfig\.dataset: "dataset"'
)
# The caller's own setup is wrong: no point retrying, and not a service error.
_SETUP_ERRORS = frozenset(
    {
        "NoCredentialsError",
        "PartialCredentialsError",
        "NoRegionError",
        "ProfileNotFound",
        "UnknownServiceError",
        "DataNotFoundError",
        # The SDK and the service model disagree (a member the model lacks, a bad model file).
        # Found by running against a model, so it must read as a config problem, not a crash.
        "ParamValidationError",
        "UndefinedModelAttributeError",
    }
)


@dataclass(frozen=True)
class ClientSettings:
    """Where and how to reach the Experiments API. Every field is optional."""

    endpoint_url: str | None = None
    region: str | None = None
    profile: str | None = None
    # The botocore service name; falls back to PUBLISHED_SERVICE_NAME.
    service: str | None = None
    # A directory of botocore service models, read before botocore's own.
    model_dir: str | None = None


# --------------------------------------------------------------------------- errors


def _reason(code: str, message: str, response: JsonDict, error: JsonDict) -> str | None:
    """The service's reason code, when it has one (see :class:`ApiError`).

    The error shape is read defensively: a modeled error member is looked for at the top level
    of the botocore response (``conflictType`` on a ``ConflictException``) and in its ``Error``
    dict, and a ``ValidationException`` may name its reason code in the message
    (``RUN_TERMINAL: ...``).
    """
    for source in (response, error):
        for key in ("conflictType", "reason"):
            value = source.get(key)
            if isinstance(value, str) and value:
                return value
    if code in ("ValidationException", "ConflictException"):
        match = _REASON_TOKEN.search(message)
        if match:
            return match.group(1)
    return None


def translate_error(exc: Exception) -> ExperimentsError | None:
    """Map a client exception to an SDK error, or ``None`` when it is not one we recognise."""
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        error = response.get("Error")
        if isinstance(error, dict):
            code = str(error.get("Code") or "UnknownError")
            message = str(error.get("Message") or exc)
            metadata = response.get("ResponseMetadata")
            status = metadata.get("HTTPStatusCode") if isinstance(metadata, dict) else None
            return ApiError(
                code,
                message,
                _reason(code, message, response, error),
                http_status=status if isinstance(status, int) else None,
            )
    name = type(exc).__name__
    if name in _CONNECTION_ERRORS:
        return ApiError(
            "ServiceUnavailableException", f"could not reach the Experiments API: {exc}"
        )
    if name in _SETUP_ERRORS:
        # botocore lists every valid member after "must be one of", so match the unknown one only.
        if name == "ParamValidationError" and _UNKNOWN_CONFIG_FIELD.search(str(exc)):
            return UsageError(
                f"client setup problem ({name}): {exc}. The API model in use predates "
                "experimentType and experimentConfig; point --api-model-dir (or "
                "ClientSettings.model_dir) at a newer one"
            )
        if name == "ParamValidationError" and _RUN_DATASET_PREDATES.search(str(exc)):
            return UsageError(
                f"client setup problem ({name}): {exc}. The API model in use predates a run's "
                "dataset; point --api-model-dir (or ClientSettings.model_dir) at a newer one"
            )
        if name == "ParamValidationError" and _UNKNOWN_RUN_EVALUATORS.search(str(exc)):
            return UsageError(
                f"client setup problem ({name}): {exc}. The API model in use predates a run's "
                "evaluators; point --api-model-dir (or ClientSettings.model_dir) at a newer one"
            )
        if name == "ParamValidationError" and _UNKNOWN_RUN_DESCRIPTION.search(str(exc)):
            return UsageError(
                f"client setup problem ({name}): {exc}. The API model in use predates a run's "
                "description; point --api-model-dir (or ClientSettings.model_dir) at a newer one"
            )
        return UsageError(f"client setup problem ({name}): {exc}")
    return None


# --------------------------------------------------------------------------- adapter


class BotoExperimentsApi:
    """Adapts a boto3-style client to :class:`omni_experiments.api.ExperimentsApi`.

    The protocol already uses boto3's conventions (snake_case methods, camelCase parameters,
    plain-dict responses), so each method forwards its arguments unchanged. The only work is
    dropping ``ResponseMetadata`` and translating errors.
    """

    def __init__(self, client: Any) -> None:
        self._client = client

    def _call(self, operation: str, kwargs: JsonDict) -> JsonDict:
        method = getattr(self._client, operation, None)
        if method is None:
            raise UsageError(f"the service model has no operation for {operation!r}")
        try:
            response: JsonDict = method(**kwargs)
        except ExperimentsError:
            raise
        except Exception as exc:
            translated = translate_error(exc)
            if translated is None:
                raise
            raise translated from exc
        return {key: value for key, value in response.items() if key != "ResponseMetadata"}

    def create_experiment(self, **kwargs: Any) -> JsonDict:
        return self._call("create_experiment", kwargs)

    def get_experiment(self, **kwargs: Any) -> JsonDict:
        return self._call("get_experiment", kwargs)

    def delete_experiment(self, **kwargs: Any) -> JsonDict:
        return self._call("delete_experiment", kwargs)

    def list_experiments(self, **kwargs: Any) -> JsonDict:
        return self._call("list_experiments", kwargs)

    def get_experiment_run(self, **kwargs: Any) -> JsonDict:
        return self._call("get_experiment_run", kwargs)

    def list_experiment_runs(self, **kwargs: Any) -> JsonDict:
        return self._call("list_experiment_runs", kwargs)

    def put_experiment_run_results(self, **kwargs: Any) -> JsonDict:
        return self._call("put_experiment_run_results", kwargs)

    def complete_experiment_run(self, **kwargs: Any) -> JsonDict:
        return self._call("complete_experiment_run", kwargs)

    def stop_experiment_run(self, **kwargs: Any) -> JsonDict:
        return self._call("stop_experiment_run", kwargs)

    def start_experiment_run(self, **kwargs: Any) -> JsonDict:
        return self._call("start_experiment_run", kwargs)

    def delete_experiment_run(self, **kwargs: Any) -> JsonDict:
        return self._call("delete_experiment_run", kwargs)

    def update_experiment(self, **kwargs: Any) -> JsonDict:
        return self._call("update_experiment", kwargs)


# --------------------------------------------------------------------------- factory


def _check_endpoint(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme == "https" and parts.hostname:
        return
    if parts.scheme == "http" and parts.hostname in _LOCAL_HOSTS:
        return
    raise UsageError(
        f"--endpoint-url must be https (http is allowed only for localhost), got {url!r}"
    )


def create_client(settings: ClientSettings) -> BotoExperimentsApi:
    """Build the real client. Raises :class:`UsageError` for anything the caller can fix."""
    service = settings.service or PUBLISHED_SERVICE_NAME
    if settings.endpoint_url:
        _check_endpoint(settings.endpoint_url)
    if settings.model_dir and not Path(settings.model_dir).is_dir():
        raise UsageError(f"--api-model-dir {settings.model_dir!r} is not a directory")
    try:
        botocore_session = importlib.import_module("botocore.session")
        botocore_config = importlib.import_module("botocore.config")
    except ImportError as exc:
        raise UsageError("the real API client needs botocore: reinstall omni-experiments") from exc
    try:
        session = botocore_session.Session(profile=settings.profile)
        search_paths: list[str] = session.get_component("data_loader").search_paths
        if settings.model_dir:
            search_paths.insert(0, settings.model_dir)
        region = settings.region
        endpoint_url = settings.endpoint_url
        if endpoint_url is None:
            region = region or session.get_config_variable("region") or DEFAULT_REGION
            endpoint_url = default_endpoint(region)
        config = botocore_config.Config(
            retries={"max_attempts": _MAX_ATTEMPTS, "mode": "standard"},
            user_agent_extra=f"omni-experiments/{__version__}",
        )
        client = session.create_client(
            service,
            region_name=region,
            endpoint_url=endpoint_url,
            config=config,
        )
    except Exception as exc:
        if type(exc).__name__ == "UnknownServiceError" and not settings.model_dir:
            raise UsageError(
                f"botocore has no model for {service!r}: upgrade it (pip install -U botocore; "
                "needs 1.44.14 or newer), or pass --api-model-dir with a directory holding "
                f"{service}/<version>/service-2.json"
            ) from exc
        translated = translate_error(exc)
        if translated is None:
            raise
        raise translated from exc
    return BotoExperimentsApi(client)
