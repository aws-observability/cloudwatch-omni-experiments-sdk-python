# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The AgentCore resources a run names: agent runtimes, datasets and evaluators.

Backs ``experiments agentcore-runtimes``, ``agentcore-datasets`` and ``agentcore-evaluators``, so the
ids a run takes (``--agent-endpoint``, ``--dataset``, ``--evaluators``) can be found without a second
tool. Everything here reads; nothing is created or changed. The calls are AgentCore's own control
plane (``bedrock-agentcore-control``), made with the caller's credentials.

A resource can be named by its id, its ARN, or its name when the name is unique.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from omni_experiments._terminal import safe
from omni_experiments.client import translate_error
from omni_experiments.errors import ApiError, ExperimentsError, UsageError
from omni_experiments.permissions import looks_like_a_denial, missing_permission

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from omni_experiments.types import JsonDict

CONTROL_SERVICE = "bedrock-agentcore-control"
# The most results one list call asks for; the lists page until done (or --limit).
_PAGE_SIZE = 100
# What a dataset carries that must not be printed: a presigned download link is a credential.
_DATASET_SECRETS = ("downloadUrl", "downloadUrlExpiresAt")
_NOT_FOUND = ("ResourceNotFoundException", "ValidationException")
_CONNECTION_ERRORS = (
    "EndpointConnectionError",
    "ConnectTimeoutError",
    "ReadTimeoutError",
    "ConnectionClosedError",
)


def control_client(region: str, profile: str | None = None) -> Any:
    """A ``bedrock-agentcore-control`` client for ``region``, as ``profile`` (or the default chain)."""
    try:
        boto3: Any = importlib.import_module("boto3")
    except ImportError as exc:
        raise UsageError("boto3 is not installed: reinstall omni-experiments") from exc
    try:
        return boto3.Session(profile_name=profile).client(CONTROL_SERVICE, region_name=region)
    except Exception as exc:
        raise UsageError(f"can't make an AgentCore client: {type(exc).__name__}: {exc}") from exc


def _error(exc: Exception) -> ExperimentsError:
    """An SDK error for a failed AgentCore call, naming the missing permission when IAM refused."""
    if type(exc).__name__ in _CONNECTION_ERRORS:
        return ApiError("ServiceUnavailableException", f"could not reach AgentCore: {exc}")
    translated = translate_error(exc)
    if translated is None:
        return UsageError(f"AgentCore call failed: {type(exc).__name__}: {exc}")
    if isinstance(translated, ApiError) and looks_like_a_denial(translated.message):
        missing = missing_permission(translated.message)
        translated.hint = (
            f"your credentials need {missing}" if missing else "a permission is probably missing"
        )
    return translated


@dataclass
class AgentCoreResources:
    """Reads AgentCore runtimes, datasets and evaluators through one control-plane ``client``."""

    client: Any

    def _call(self, operation: str, **params: Any) -> JsonDict:
        method: Callable[..., JsonDict] | None = getattr(self.client, operation, None)
        if method is None:
            raise UsageError(
                f"the installed botocore has no AgentCore {operation}; upgrade it "
                "(pip install -U boto3, or run ./install again)"
            )
        try:
            response = dict(method(**params))
        except Exception as exc:
            raise _error(exc) from exc
        response.pop("ResponseMetadata", None)
        return response

    def _pages(self, operation: str, key: str, limit: int | None, **params: Any) -> list[JsonDict]:
        found: list[JsonDict] = []
        token: str | None = None
        while True:
            page_size = _PAGE_SIZE if limit is None else min(_PAGE_SIZE, limit - len(found))
            request = {**params, "maxResults": page_size, **({"nextToken": token} if token else {})}
            page = self._call(operation, **request)
            found.extend(page.get(key) or [])
            token = page.get("nextToken")
            if not token or (limit is not None and len(found) >= limit):
                return found[:limit] if limit is not None else found

    def _resolve(
        self,
        reference: str,
        *,
        kind: str,
        get: Callable[[str], JsonDict],
        items: Callable[[], list[JsonDict]],
        id_key: str,
        name_key: str,
    ) -> JsonDict:
        """Get by id; when there is no such id, find the one resource with that name.

        AgentCore answers an id that doesn't exist with ``AccessDeniedException`` for some
        resources (runtimes) rather than not-found, so a denial also tries the name, and is raised
        as it was when no resource has that name.
        """
        try:
            return get(reference)
        except ApiError as exc:
            if exc.code not in (*_NOT_FOUND, "AccessDeniedException"):
                raise
            failed = exc
        try:
            named = [item for item in items() if item.get(name_key) == reference]
        except ApiError:
            raise failed from None
        if len(named) == 1:
            return get(str(named[0][id_key]))
        if len(named) > 1:
            ids = ", ".join(str(item[id_key]) for item in named)
            raise UsageError(f"{len(named)} {kind}s are named {reference!r}; use the id: {ids}")
        if failed.code == "AccessDeniedException":
            # The list worked, so the caller can read these; the id most likely doesn't exist.
            raise UsageError(
                f"no {kind} with the id or name {reference!r} (AgentCore answered "
                f"AccessDeniedException, as it does for an id that doesn't exist: {failed.message})"
            )
        raise UsageError(f"no {kind} with the id or name {reference!r} ({failed.message})")

    # -- runtimes

    def list_runtimes(self, limit: int | None = None) -> list[JsonDict]:
        return self._pages("list_agent_runtimes", "agentRuntimes", limit)

    def get_runtime(self, reference: str) -> JsonDict:
        """The runtime (by id, ARN or name), with its endpoints under ``endpoints``."""
        runtime_id = runtime_id_of(reference)
        runtime = self._resolve(
            runtime_id,
            kind="runtime",
            get=lambda rid: self._call("get_agent_runtime", agentRuntimeId=rid),
            items=self.list_runtimes,
            id_key="agentRuntimeId",
            name_key="agentRuntimeName",
        )
        runtime["endpoints"] = self._pages(
            "list_agent_runtime_endpoints",
            "runtimeEndpoints",
            None,
            agentRuntimeId=runtime["agentRuntimeId"],
        )
        return runtime

    # -- datasets

    def list_datasets(self, limit: int | None = None) -> list[JsonDict]:
        return self._pages("list_datasets", "datasets", limit)

    def get_dataset(self, reference: str, version: str | None = None) -> JsonDict:
        """The dataset (by id, ARN or name; the draft unless ``version``), with ``versions``."""
        dataset_id = reference.rsplit("/", 1)[-1] if reference.startswith("arn:") else reference

        def get(did: str) -> JsonDict:
            params = {"datasetId": did, **({"datasetVersion": version} if version else {})}
            return self._call("get_dataset", **params)

        dataset = self._resolve(
            dataset_id,
            kind="dataset",
            get=get,
            items=self.list_datasets,
            id_key="datasetId",
            name_key="datasetName",
        )
        for secret in _DATASET_SECRETS:
            dataset.pop(secret, None)
        dataset["versions"] = self._pages(
            "list_dataset_versions", "versions", None, datasetId=dataset["datasetId"]
        )
        return dataset

    def dataset_examples(
        self, dataset_id: str, version: str | None = None, limit: int | None = None
    ) -> list[Any]:
        params = {"datasetId": dataset_id, **({"datasetVersion": version} if version else {})}
        return self._pages("list_dataset_examples", "examples", limit, **params)

    # -- evaluators

    def list_evaluators(self, limit: int | None = None, kind: str | None = None) -> list[JsonDict]:
        """Every evaluator the caller can use, built-in and their own; ``kind`` filters by type."""
        if kind is None:
            return self._pages("list_evaluators", "evaluators", limit)
        wanted = kind.lower()
        matching = [
            e
            for e in self._pages("list_evaluators", "evaluators", None)
            if str(e.get("evaluatorType", "")).lower() == wanted
        ]
        return matching[:limit] if limit is not None else matching

    def get_evaluator(self, reference: str) -> JsonDict:
        evaluator_id = reference.rsplit("/", 1)[-1] if reference.startswith("arn:") else reference
        return self._resolve(
            evaluator_id,
            kind="evaluator",
            get=lambda eid: self._call("get_evaluator", evaluatorId=eid),
            items=self.list_evaluators,
            id_key="evaluatorId",
            name_key="evaluatorName",
        )


def runtime_id_of(reference: str) -> str:
    """The runtime id in a runtime or runtime-endpoint ARN; anything else is returned as it is."""
    if not reference.startswith("arn:"):
        return reference
    _, _, path = reference.partition(":runtime/")
    return path.split("/", 1)[0] if path else reference


def latest_version(dataset: JsonDict) -> str | None:
    """The newest published version of a dataset from :meth:`AgentCoreResources.get_dataset`."""
    versions = [str(v["datasetVersion"]) for v in dataset.get("versions") or []]
    numeric = [v for v in versions if v.isdigit()]
    if numeric:
        return max(numeric, key=int)
    return versions[-1] if versions else None


# ------------------------------------------------------------------ text output


def _when(value: Any) -> str:
    iso = getattr(value, "isoformat", None)
    return str(iso(timespec="seconds")) if callable(iso) else str(value or "-")


def runtime_row(runtime: JsonDict) -> str:
    r = safe(runtime)
    return (
        f"{r['agentRuntimeId']:<44} {r.get('agentRuntimeName', '-'):<36} "
        f"{r.get('status', '-'):<14} v{r.get('agentRuntimeVersion', '-'):<5} "
        f"{_when(r.get('lastUpdatedAt'))}"
    )


def runtime_lines(runtime: JsonDict) -> Iterator[str]:
    r = safe(runtime)
    yield f"{r['agentRuntimeName']}  ({r['agentRuntimeId']})"
    yield f"arn {r['agentRuntimeArn']}"
    yield f"status {r['status']}  version {r.get('agentRuntimeVersion', '-')}  updated {_when(r.get('lastUpdatedAt'))}"
    if r.get("failureReason"):
        yield f"failure {r['failureReason']}"
    if r.get("description"):
        yield f"description {r['description']}"
    if r.get("roleArn"):
        yield f"role {r['roleArn']}"
    endpoints = r.get("endpoints") or []
    yield "endpoints:" if endpoints else "endpoints: none"
    for e in endpoints:
        yield f"  {e['name']:<20} {e.get('status', '-'):<14} live version {e.get('liveVersion', '-')}"
    yield "for experiments:"
    yield f"  --agent-endpoint {r['agentRuntimeArn']}"
    for e in endpoints:
        if e["name"] != "DEFAULT":
            yield f"  --agent-qualifier {e['name']}   (the {e['name']} endpoint; DEFAULT without it)"
    names = [e["name"] for e in endpoints] or ["DEFAULT"]
    services = ", ".join(f"{r['agentRuntimeName']}.{n}" for n in names)
    yield f"  --service-name {services}   (usually; `experiments check` confirms it)"


def dataset_row(dataset: JsonDict) -> str:
    d = safe(dataset)
    return (
        f"{d['datasetId']:<44} {d.get('datasetName', '-'):<36} {d.get('status', '-'):<10} "
        f"{d.get('exampleCount', '-')!s:>5} examples  {_when(d.get('updatedAt'))}"
    )


def dataset_lines(dataset: JsonDict, examples: list[Any] | None = None) -> Iterator[str]:
    d = safe(dataset)
    yield f"{d['datasetName']}  ({d['datasetId']})"
    yield f"arn {d['datasetArn']}"
    shown = d.get("datasetVersion") or "DRAFT"
    yield (
        f"status {d['status']}  schema {d.get('schemaType', '-')}  "
        f"{d.get('exampleCount', '-')} examples in {'the draft' if shown == 'DRAFT' else 'version ' + shown}"
    )
    if d.get("failureReason"):
        yield f"failure {d['failureReason']}"
    if d.get("description"):
        yield f"description {d['description']}"
    versions = d.get("versions") or []
    yield (
        "versions:"
        if versions
        else "versions: none published (a hosted run needs a published version)"
    )
    for v in versions:
        yield f"  {v['datasetVersion']:<8} {v.get('exampleCount', '-')!s:>5} examples  created {_when(v.get('createdAt'))}"
    newest = latest_version(dataset)
    yield "for experiments:"
    yield (
        f"  --dataset agentcore:{d['datasetId']}@{newest}"
        if newest
        else ("  publish a version first (a hosted run names agentcore:<datasetId>@<version>)")
    )
    if examples is not None:
        yield f"examples ({len(examples)} shown):"
        for example in safe(examples):
            yield "  " + json.dumps(example, default=str, ensure_ascii=False)


def evaluator_row(evaluator: JsonDict) -> str:
    e = safe(evaluator)
    return (
        f"{e['evaluatorId']:<44} {e.get('evaluatorType', '-'):<8} {e.get('level', '-'):<8} "
        f"{e.get('status', '-'):<8} {e.get('description') or ''}"
    )


def evaluator_lines(evaluator: JsonDict) -> Iterator[str]:
    e = safe(evaluator)
    yield f"{e['evaluatorName']}  ({e['evaluatorId']})"
    yield f"arn {e['evaluatorArn']}"
    yield (
        f"type {e.get('evaluatorType', '-')}  level {e.get('level', '-')}  status {e['status']}  "
        f"provider {e.get('provider', '-')}"
    )
    if e.get("description"):
        yield f"description {e['description']}"
    config = e.get("evaluatorConfig")
    if config:
        yield "config:"
        for line in json.dumps(config, default=str, indent=2, ensure_ascii=False).splitlines():
            yield f"  {line}"
    yield "for experiments:"
    yield f'  --evaluators {e["evaluatorId"]}   or in a rule: {{"evaluatorId": "{e["evaluatorId"]}"}}'
