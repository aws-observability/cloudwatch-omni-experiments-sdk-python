# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The real-client seam: the adapter, error translation and the client factory (client.py).

There is no real service to call yet, so these tests prove the seam from the other side: a
boto-shaped client (snake_case methods, ``ResponseMetadata``, errors that carry a botocore-style
``response``) is built around the fake API, and the whole run loop is driven through the adapter.
"""

from __future__ import annotations

import sys
import types
from typing import TYPE_CHECKING, Any

import pytest

from omni_experiments import (
    ApiError,
    BotoExperimentsApi,
    ClientSettings,
    UsageError,
    create_client,
    manage,
    run_experiment,
)
from omni_experiments import client as client_module
from omni_experiments.client import translate_error
from omni_experiments.errors import EXIT_DID_NOT_FINISH, EXIT_USAGE

from .fake_api import FakeExperimentsApi
from .helpers import ROLE, RULE, ScriptedInvoker
from .stubs import StubEvaluator

if TYPE_CHECKING:
    from pathlib import Path

OPERATIONS = (
    "create_experiment",
    "get_experiment",
    "delete_experiment",
    "list_experiments",
    "get_experiment_run",
    "list_experiment_runs",
    "put_experiment_run_results",
    "complete_experiment_run",
    "stop_experiment_run",
    "start_experiment_run",
    "delete_experiment_run",
    "update_experiment",
)


class FakeClientError(Exception):
    """Shaped like botocore's ClientError: a ``response`` dict, modeled members at the top."""

    def __init__(self, response: dict[str, Any]) -> None:
        super().__init__(response["Error"]["Message"])
        self.response = response


class ConnectTimeoutError(Exception):
    """Same name as botocore's, which is how the adapter recognises it."""


class NoCredentialsError(Exception):
    """Same name as botocore's."""


class ParamValidationError(Exception):
    """Same name as botocore's: the request does not fit the service model."""


class UndefinedModelAttributeError(Exception):
    """Same name as botocore's: the service model file is incomplete."""


class BotoShapedClient:
    """What boto3 would hand back, built around the fake API."""

    def __init__(self, api: FakeExperimentsApi) -> None:
        self.api = api
        for name in OPERATIONS:
            setattr(self, name, self._wrap(name))

    def _wrap(self, name: str) -> Any:
        def call(**kwargs: Any) -> dict[str, Any]:
            try:
                response = getattr(self.api, name)(**kwargs)
            except ApiError as exc:
                body: dict[str, Any] = {"Error": {"Code": exc.code, "Message": exc.message}}
                if exc.code == "ConflictException" and exc.reason:
                    body["conflictType"] = exc.reason
                elif exc.code == "ValidationException" and exc.reason:
                    body["Error"]["Message"] = f"{exc.reason}: {exc.message}"
                raise FakeClientError(body) from None
            return {**response, "ResponseMetadata": {"HTTPStatusCode": 200}}

        return call


# --------------------------------------------------------------------------- the adapter


@pytest.mark.parametrize("operation", OPERATIONS)
def test_each_operation_forwards_its_arguments_and_drops_response_metadata(
    operation: str,
) -> None:
    seen: dict[str, Any] = {}

    class Recording:
        def __getattr__(self, name: str) -> Any:
            def call(**kwargs: Any) -> dict[str, Any]:
                seen[name] = kwargs
                return {"echo": name, "ResponseMetadata": {"RequestId": "r"}}

            return call

    result = getattr(BotoExperimentsApi(Recording()), operation)(experimentId="e1", extra=[1])
    assert seen == {operation: {"experimentId": "e1", "extra": [1]}}
    assert result == {"echo": operation}


def _run(api: Any, dataset: Path, invoker: ScriptedInvoker) -> Any:
    return run_experiment(
        dataset=str(dataset),
        agent_endpoint="https://agent.example.com/invoke",
        service_name="support-agent",
        environment="beta",
        api=api,
        evaluator=StubEvaluator(["Builtin.Helpfulness"]),
        agent_invoker=invoker,
        rule=RULE,
        experiment="pr-gate",
        run_id="adapter-run-1",
        results_log_group="/aws/cloudwatch/experiments/results",
        execution_role_arn=ROLE,
        sleep=lambda _s: None,
        env={},
    )


def test_a_whole_run_through_the_adapter_matches_a_direct_run(dataset_file: Path) -> None:
    direct = FakeExperimentsApi()
    wrapped = FakeExperimentsApi()
    expected = _run(direct, dataset_file, ScriptedInvoker())
    actual = _run(BotoExperimentsApi(BotoShapedClient(wrapped)), dataset_file, ScriptedInvoker())

    assert (actual.status, actual.verdict, actual.exit_code) == (
        expected.status,
        expected.verdict,
        expected.exit_code,
    )
    assert actual.summary == expected.summary
    assert [op for op, _ in wrapped.calls] == [op for op, _ in direct.calls]


def test_a_conflict_survives_the_round_trip_with_its_reason(dataset_file: Path) -> None:
    fake = FakeExperimentsApi()
    api = BotoExperimentsApi(BotoShapedClient(fake))
    _run(api, dataset_file, ScriptedInvoker())

    # The run has ended, so reusing its id is the service's RUN_TERMINAL conflict.
    with pytest.raises(ApiError) as caught:
        _run(api, dataset_file, ScriptedInvoker())
    assert caught.value.code == "ConflictException"
    assert caught.value.reason == "RUN_TERMINAL"


def test_a_throttled_call_is_retried_with_the_same_arguments(dataset_file: Path) -> None:
    fake = FakeExperimentsApi()
    fake.fail_next["PutExperimentRunResults"] = [ApiError("ThrottlingException", "slow down")]
    result = _run(BotoExperimentsApi(BotoShapedClient(fake)), dataset_file, ScriptedInvoker())

    puts = [req for op, req in fake.calls if op == "PutExperimentRunResults"]
    assert result.exit_code == 0
    assert len(puts) >= 2
    assert puts[0] == puts[1]


# --------------------------------------------------------------------------- error translation


def _error(code: str, message: str = "m", **top: Any) -> FakeClientError:
    return FakeClientError({"Error": {"Code": code, "Message": message}, **top})


def test_modeled_conflict_type_becomes_the_reason() -> None:
    translated = translate_error(_error("ConflictException", conflictType="RUN_TERMINAL"))
    assert isinstance(translated, ApiError)
    assert (translated.code, translated.reason) == ("ConflictException", "RUN_TERMINAL")


class _ConflictingApi:
    """An API whose delete_experiment_run and update_experiment answer with one translated error."""

    def __init__(self, error: Exception) -> None:
        self._error = error

    def get_experiment(self, **_kwargs: Any) -> dict[str, Any]:
        return {"experiment": {"experimentId": EXP}}

    def delete_experiment_run(self, **_kwargs: Any) -> dict[str, Any]:
        raise self._error

    def update_experiment(self, **_kwargs: Any) -> dict[str, Any]:
        raise self._error


EXP = "exp-" + "0" * 26


def _conflict_hint(operation: str, message: str, **top: Any) -> str:
    """The text of the error the manage function raises for a real-client ConflictException."""
    error = translate_error(_error("ConflictException", message, **top))
    assert isinstance(error, ApiError)
    api = _ConflictingApi(error)

    def call() -> None:
        if operation == "delete-run":
            manage.delete_run(api, EXP, "r1")  # type: ignore[arg-type]
        else:
            manage.update_experiment(api, EXP, name="n")  # type: ignore[arg-type]

    with pytest.raises(ApiError) as caught:
        call()
    return str(caught.value)


@pytest.mark.parametrize(
    ("operation", "code", "hint"),
    [
        ("delete-run", "RUN_ACTIVE", "experiments stop"),
        ("delete-run", "DELETE_IN_PROGRESS", "repeat the command to continue"),
        ("update", "EXPERIMENT_HAS_ACTIVE_RUNS", "experiments list"),
    ],
)
def test_a_conflict_code_at_the_start_of_the_message_gets_the_hint(
    operation: str, code: str, hint: str
) -> None:
    assert hint in _conflict_hint(operation, f"{code}: the run is busy")


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        ("delete-run", "a run is RUN_ACTIVE-like"),
        ("delete-run", "see DELETE_IN_PROGRESS docs"),
        ("update", "see EXPERIMENT_HAS_ACTIVE_RUNS docs"),
    ],
)
def test_a_conflict_code_only_inside_the_message_gets_no_hint(operation: str, message: str) -> None:
    # translate_error finds the token anywhere in the message and calls it the reason; the hint
    # must not follow that.
    translated = translate_error(_error("ConflictException", message))
    assert isinstance(translated, ApiError) and translated.reason is not None
    text = _conflict_hint(operation, message)
    assert message in text
    assert "experiments stop" not in text
    assert "experiments list" not in text
    assert "repeat the command" not in text


def test_a_validation_reason_is_read_from_the_message() -> None:
    translated = translate_error(_error("ValidationException", "TRACE_ID_REQUIRED: case c1"))
    assert isinstance(translated, ApiError)
    assert translated.reason == "TRACE_ID_REQUIRED"


def test_a_message_without_a_reason_token_has_none() -> None:
    translated = translate_error(_error("ValidationException", "runId is too long"))
    assert isinstance(translated, ApiError)
    assert translated.reason is None


@pytest.mark.parametrize(
    "code",
    [
        "ThrottlingException",
        "ServiceUnavailableException",
        "InternalServiceException",
        "InternalServerException",
    ],
)
def test_service_side_transient_errors_are_retryable(code: str) -> None:
    translated = translate_error(_error(code))
    assert isinstance(translated, ApiError)
    assert translated.retryable


@pytest.mark.parametrize(
    ("code", "status", "throttled"),
    [
        ("ThrottlingException", 400, True),
        ("TooManyRequestsException", 429, True),  # a 429 is a throttle whatever its code
        ("InternalServerException", 500, False),
        ("ValidationException", 400, False),
    ],
)
def test_a_429_or_a_throttling_exception_is_a_throttle(
    code: str, status: int, *, throttled: bool
) -> None:
    translated = translate_error(_error(code, ResponseMetadata={"HTTPStatusCode": status}))
    assert isinstance(translated, ApiError)
    assert translated.http_status == status
    assert translated.throttled is throttled
    assert translated.retryable is (throttled or code == "InternalServerException")
    assert not translated.outcome_unknown or code == "InternalServerException"


def test_an_error_without_response_metadata_has_no_http_status() -> None:
    translated = translate_error(_error("ThrottlingException"))
    assert isinstance(translated, ApiError)
    assert translated.http_status is None and translated.throttled


def test_a_denied_results_write_ends_the_run_did_not_finish() -> None:
    translated = translate_error(_error("AccessDeniedException", "RESULTS_WRITE_DENIED: logs"))
    assert isinstance(translated, ApiError)
    assert translated.exit_code == EXIT_DID_NOT_FINISH


def test_a_callers_own_denial_is_a_usage_error_exit() -> None:
    translated = translate_error(_error("AccessDeniedException", "not allowed"))
    assert isinstance(translated, ApiError)
    assert translated.exit_code == EXIT_USAGE


def test_a_network_failure_is_a_retryable_service_error() -> None:
    translated = translate_error(ConnectTimeoutError("timed out"))
    assert isinstance(translated, ApiError)
    assert (translated.code, translated.retryable) == ("ServiceUnavailableException", True)


def test_missing_credentials_are_a_usage_error_not_a_service_error() -> None:
    assert isinstance(translate_error(NoCredentialsError("no creds")), UsageError)


@pytest.mark.parametrize(
    "exc", [ParamValidationError("bad member"), UndefinedModelAttributeError("x")]
)
def test_a_model_mismatch_is_a_usage_error_not_a_crash(exc: Exception) -> None:
    translated = translate_error(exc)
    assert isinstance(translated, UsageError)
    assert translated.exit_code == EXIT_USAGE


def test_a_model_without_the_operation_is_a_usage_error() -> None:
    with pytest.raises(UsageError, match="no operation"):
        BotoExperimentsApi(object()).get_experiment(experimentId="e")


def test_a_request_the_model_rejects_comes_out_as_a_usage_error() -> None:
    class Rejecting:
        def put_experiment_run_results(self, **_kwargs: Any) -> dict[str, Any]:
            raise ParamValidationError("Unknown parameter in input: results")

    with pytest.raises(UsageError, match="results"):
        BotoExperimentsApi(Rejecting()).put_experiment_run_results(results=[])


def test_an_unrecognised_exception_is_not_swallowed() -> None:
    assert translate_error(KeyError("x")) is None

    class Broken:
        def get_experiment(self, **_kwargs: Any) -> dict[str, Any]:
            raise KeyError("bug")

    with pytest.raises(KeyError):
        BotoExperimentsApi(Broken()).get_experiment(experimentId="e")


# --------------------------------------------------------------------------- the factory


class _Loader:
    def __init__(self) -> None:
        self.search_paths = ["/botocore/data"]


class _Session:
    instances: list[_Session] = []  # noqa: RUF012
    create_error: Exception | None = None

    def __init__(self, profile: str | None = None) -> None:
        self.profile = profile
        self.loader = _Loader()
        self.created: dict[str, Any] = {}
        _Session.instances.append(self)

    configured_region: str | None = None

    def get_config_variable(self, name: str) -> str | None:
        assert name == "region"
        return _Session.configured_region

    def get_component(self, name: str) -> _Loader:
        assert name == "data_loader"
        return self.loader

    def create_client(self, service: str, **kwargs: Any) -> object:
        if _Session.create_error is not None:
            raise _Session.create_error
        self.created = {"service": service, **kwargs}
        return types.SimpleNamespace(marker="client")


class _Config:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


@pytest.fixture
def botocore_stub(monkeypatch: pytest.MonkeyPatch) -> type[_Session]:
    _Session.instances = []
    _Session.create_error = None
    _Session.configured_region = None
    session_module = types.ModuleType("botocore.session")
    session_module.Session = _Session  # type: ignore[attr-defined]
    config_module = types.ModuleType("botocore.config")
    config_module.Config = _Config  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "botocore", types.ModuleType("botocore"))
    monkeypatch.setitem(sys.modules, "botocore.session", session_module)
    monkeypatch.setitem(sys.modules, "botocore.config", config_module)
    return _Session


def test_the_client_is_built_for_the_given_service_endpoint_and_profile(
    botocore_stub: type[_Session], tmp_path: Path
) -> None:
    api = create_client(
        ClientSettings(
            endpoint_url="https://experiments.example.com",
            region="us-east-1",
            profile="gamma",
            service="cloudwatch-experiments",
            model_dir=str(tmp_path),
        )
    )
    session = botocore_stub.instances[0]
    assert isinstance(api, BotoExperimentsApi)
    assert session.profile == "gamma"
    assert session.loader.search_paths[0] == str(tmp_path)
    # The given directory first, then botocore's own data, and nothing else.
    assert session.loader.search_paths[1:] == ["/botocore/data"]
    assert session.created["service"] == "cloudwatch-experiments"
    assert session.created["region_name"] == "us-east-1"
    assert session.created["endpoint_url"] == "https://experiments.example.com"


def test_botocore_does_not_stack_its_own_retries_under_the_sdks(
    botocore_stub: type[_Session],
) -> None:
    create_client(ClientSettings(service="svc"))
    config = botocore_stub.instances[0].created["config"]
    assert config.kwargs["retries"]["max_attempts"] == 1
    assert config.kwargs["user_agent_extra"].startswith("omni-experiments/")


def test_the_published_service_name_is_used_once_it_is_set(
    botocore_stub: type[_Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client_module, "PUBLISHED_SERVICE_NAME", "published-name")
    create_client(ClientSettings())
    assert botocore_stub.instances[0].created["service"] == "published-name"


def test_the_default_service_is_cloudwatchomni(botocore_stub: type[_Session]) -> None:
    create_client(ClientSettings())
    assert botocore_stub.instances[0].created["service"] == "cloudwatchomni"


def test_a_missing_model_says_where_to_get_it(botocore_stub: type[_Session]) -> None:
    class UnknownServiceError(Exception):
        """Same name as botocore's."""

    botocore_stub.create_error = UnknownServiceError("Unknown service: 'cloudwatchomni'")
    with pytest.raises(UsageError, match=r"pip install -U botocore.*1\.44\.14.*--api-model-dir"):
        create_client(ClientSettings())


@pytest.mark.usefixtures("botocore_stub")
@pytest.mark.parametrize("url", ["http://example.com", "ftp://x.example.com", "experiments"])
def test_a_non_https_endpoint_is_refused(url: str) -> None:
    with pytest.raises(UsageError, match="https"):
        create_client(ClientSettings(service="svc", endpoint_url=url))


def test_plain_http_is_allowed_for_localhost(botocore_stub: type[_Session]) -> None:
    create_client(ClientSettings(service="svc", endpoint_url="http://localhost:8080"))
    assert botocore_stub.instances[0].created["endpoint_url"] == "http://localhost:8080"


@pytest.mark.usefixtures("botocore_stub")
def test_a_missing_model_directory_is_a_usage_error(tmp_path: Path) -> None:
    with pytest.raises(UsageError, match="not a directory"):
        create_client(ClientSettings(service="svc", model_dir=str(tmp_path / "nope")))


def test_a_client_setup_failure_is_a_usage_error(botocore_stub: type[_Session]) -> None:
    botocore_stub.create_error = NoCredentialsError("Unable to locate credentials")
    with pytest.raises(UsageError, match="credentials"):
        create_client(ClientSettings(service="svc"))


def test_without_botocore_it_says_how_to_install_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "botocore.session", None)
    with pytest.raises(UsageError, match="reinstall omni-experiments"):
        create_client(ClientSettings(service="svc"))


@pytest.mark.parametrize("member", ["experimentType", "experimentConfig"])
def test_a_model_that_predates_the_typed_config_says_to_use_a_newer_one(member: str) -> None:
    class OldModel:
        def create_experiment(self, **_kwargs: Any) -> dict[str, Any]:
            # botocore's own wording: the member is quoted, and the valid ones follow.
            raise ParamValidationError(
                f'Parameter validation failed:\nUnknown parameter in input: "{member}", '
                "must be one of: clientToken, name, description, target, dataset, "
                "resultsLogGroup, traceLogGroups, executionRoleArn, tags"
            )

    with pytest.raises(
        UsageError, match=r"predates experimentType and experimentConfig.*--api-model-dir"
    ):
        BotoExperimentsApi(OldModel()).create_experiment(experimentType="DATASET")


@pytest.mark.parametrize(
    ("operation", "where"),
    [("start_experiment_run", "input"), ("put_experiment_run_results", "run")],
)
def test_a_model_that_predates_run_evaluators_says_to_use_a_newer_one(
    operation: str, where: str
) -> None:
    class OldModel:
        def _refuse(self, **_kwargs: Any) -> dict[str, Any]:
            raise ParamValidationError(
                f'Parameter validation failed:\nUnknown parameter in {where}: "evaluators", '
                "must be one of: producer, rule, target, dataset, metadata, startedAt"
            )

        start_experiment_run = put_experiment_run_results = _refuse

    with pytest.raises(UsageError, match=r"predates a run's evaluators.*--api-model-dir"):
        getattr(BotoExperimentsApi(OldModel()), operation)(evaluators=[])


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        # A 4.x model: StartExperimentRun has datasetVersion, not dataset.
        (
            "start_experiment_run",
            'Unknown parameter in input: "dataset", must be one of: experimentId, target, '
            "datasetVersion, evaluators, rule, metadata, clientToken",
        ),
        # A 4.x model: the experiment's config requires the dataset the SDK no longer sends.
        (
            "create_experiment",
            'Missing required parameter in experimentConfig.dataset: "dataset"',
        ),
    ],
)
def test_a_model_that_predates_a_runs_dataset_says_to_use_a_newer_one(
    operation: str, message: str
) -> None:
    class OldModel:
        def _refuse(self, **_kwargs: Any) -> dict[str, Any]:
            raise ParamValidationError(f"Parameter validation failed:\n{message}")

        start_experiment_run = create_experiment = _refuse

    with pytest.raises(UsageError, match=r"predates a run's dataset.*--api-model-dir"):
        getattr(BotoExperimentsApi(OldModel()), operation)()


# What botocore prints: the unknown member, then every valid one, which on a current model includes
# experimentType and experimentConfig. A test message without that list cannot tell the two apart.
_BOTOCORE_LIST = (
    "must be one of: clientToken, name, description, target, experimentType, experimentConfig, tags"
)


def test_the_old_model_message_is_for_the_unknown_member_not_the_list_of_valid_ones() -> None:
    class Current:
        def create_experiment(self, **_kwargs: Any) -> dict[str, Any]:
            raise ParamValidationError(
                f'Parameter validation failed:\nUnknown parameter in input: "someNewField", {_BOTOCORE_LIST}'
            )

    with pytest.raises(UsageError) as caught:
        BotoExperimentsApi(Current()).create_experiment()
    assert "predates" not in str(caught.value)


def test_another_model_mismatch_does_not_blame_the_typed_config() -> None:
    class Rejecting:
        def create_experiment(self, **_kwargs: Any) -> dict[str, Any]:
            raise ParamValidationError("Unknown parameter in input: somethingElse")

    with pytest.raises(UsageError) as caught:
        BotoExperimentsApi(Rejecting()).create_experiment()
    assert "predates" not in str(caught.value)


# --------------------------------------------------------------------------- botocore's model, endpoints


def test_botocores_model_has_every_operation_the_sdk_calls() -> None:
    botocore_session = pytest.importorskip("botocore.session")
    xform_name = pytest.importorskip("botocore").xform_name
    model = botocore_session.get_session().get_service_model("cloudwatchomni")
    in_model = {xform_name(name) for name in model.operation_names}
    called = {
        name
        for name in vars(BotoExperimentsApi)
        if not name.startswith("_") and callable(getattr(BotoExperimentsApi, name))
    }
    assert len(called) == 12
    assert called <= in_model


def test_members_with_no_value_survive_the_wire_both_ways() -> None:
    # custom, passRate and notScoredRate are Unit: an empty map on the wire, {} in Python.
    loaders = pytest.importorskip("botocore.loaders")
    model_module = pytest.importorskip("botocore.model")
    serialize = pytest.importorskip("botocore.serialize")
    parsers = pytest.importorskip("botocore.parsers")
    model = model_module.ServiceModel(
        loaders.Loader().load_service_model("cloudwatchomni", "service-2"), "cloudwatchomni"
    )
    protocol = model.metadata["protocol"]
    requests: dict[str, dict[str, Any]] = {
        "CreateExperiment": {
            "target": {"serviceName": "s", "environment": "e", "definition": {"custom": {}}},
            "experimentType": "DATASET",
            "experimentConfig": {
                "dataset": {
                    "executionRoleArn": "arn:aws:iam::111122223333:role/r",
                    "resultsLogGroup": "/aws/cloudwatch/r",
                }
            },
            "clientToken": "t",
        },
        "StartExperimentRun": {
            "experimentId": "exp-" + "A" * 26,
            "target": {"agentCoreRuntime": {"endpointArn": "arn:aws:x"}},
            "dataset": {"source": "AGENTCORE", "id": "ds-1", "version": "2"},
            "evaluators": [{"evaluatorId": "E1", "ratingScale": "NUMERIC"}],
            "rule": {
                "source": "INLINE",
                "caseCriteria": [],
                "gates": [
                    {"metric": {"passRate": {}}, "bound": {"min": 0.5}},
                    {"metric": {"notScoredRate": {}}, "bound": {"max": 0.1}},
                ],
            },
            "clientToken": "t",
        },
    }
    for name, params in requests.items():
        operation = model.operation_model(name)
        body = serialize.create_serializer(protocol).serialize_to_request(params, operation)["body"]
        parsed = parsers.create_parser(protocol).parse(
            {"status_code": 200, "headers": {"smithy-protocol": "rpc-v2-cbor"}, "body": body},
            operation.input_shape,
        )
        parsed.pop("ResponseMetadata", None)
        assert parsed == params, name


@pytest.mark.parametrize(
    ("region", "configured", "endpoint", "used_region"),
    [
        (None, None, "https://cloudwatch-omni.us-east-1.api.aws", "us-east-1"),
        ("us-west-2", None, "https://cloudwatch-omni.us-west-2.api.aws", "us-west-2"),
        (None, "eu-west-1", "https://cloudwatch-omni.eu-west-1.api.aws", "eu-west-1"),
    ],
)
def test_without_an_endpoint_url_the_region_picks_the_endpoint(
    botocore_stub: type[_Session],
    region: str | None,
    configured: str | None,
    endpoint: str,
    used_region: str,
) -> None:
    botocore_stub.configured_region = configured
    create_client(ClientSettings(region=region))
    created = botocore_stub.instances[0].created
    assert created["endpoint_url"] == endpoint
    assert created["region_name"] == used_region


def test_an_endpoint_url_is_called_as_given(botocore_stub: type[_Session]) -> None:
    create_client(ClientSettings(endpoint_url="https://x.example.com"))
    assert botocore_stub.instances[0].created["endpoint_url"] == "https://x.example.com"


@pytest.mark.parametrize(
    ("operation", "where"),
    [("start_experiment_run", "input"), ("put_experiment_run_results", "run")],
)
def test_a_model_that_predates_a_runs_description_says_to_use_a_newer_one(
    operation: str, where: str
) -> None:
    class OldModel:
        def _refuse(self, **_kwargs: Any) -> dict[str, Any]:
            raise ParamValidationError(
                f'Parameter validation failed:\nUnknown parameter in {where}: "description", '
                "must be one of: producer, rule, target, dataset, evaluators, metadata, startedAt"
            )

        start_experiment_run = put_experiment_run_results = _refuse

    with pytest.raises(UsageError, match=r"predates a run's description.*--api-model-dir"):
        getattr(BotoExperimentsApi(OldModel()), operation)(description="x")
