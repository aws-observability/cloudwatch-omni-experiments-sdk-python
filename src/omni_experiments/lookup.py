# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Find an experiment by id or by name (used by the hosted-run and management commands).

``run`` finds its experiment by a derived key and picks the oldest when several carry it,
because concurrent first runs can each create one. A command that starts, stops or deletes
something must not guess: an ambiguous name is an error that lists the ids.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from omni_experiments.errors import UsageError

if TYPE_CHECKING:
    from omni_experiments.runner import _Api
    from omni_experiments.types import JsonDict

EXPERIMENT_ID = re.compile(r"^exp-[0-9A-Z]{26}$")
_PAGE = 100


def is_experiment_id(value: str) -> bool:
    return EXPERIMENT_ID.match(value) is not None


def list_all(
    client: _Api,
    operation: str,
    key: str = "items",
    *,
    limit: int | None = None,
    **request: object,
) -> list[JsonDict]:
    """Items of a paginated list operation, ``nextToken`` followed to the end or to ``limit``."""
    items: list[JsonDict] = []
    token: str | None = None
    while True:
        size = _PAGE if limit is None else max(1, min(_PAGE, limit - len(items)))
        page_request: JsonDict = {**request, "maxResults": size}
        if token:
            page_request["nextToken"] = token
        page = client.call(operation, **page_request)
        items.extend(page.get(key, []))
        token = page.get("nextToken")
        if limit is not None and len(items) >= limit:
            return items[:limit]
        if not token:
            return items


def resolve_experiment(client: _Api, reference: str, service_name: str | None = None) -> JsonDict:
    """The full experiment named by ``reference``: an experiment id, or a name.

    A name is looked up among the caller's experiments (narrowed to ``service_name`` when
    given), since the API has no name filter. No match, or more than one, is a usage error.
    """
    if is_experiment_id(reference):
        experiment: JsonDict = client.call("get_experiment", experimentId=reference)["experiment"]
        return experiment
    request: JsonDict = {}
    if service_name:
        request["targetServiceName"] = service_name
    matches = [
        e for e in list_all(client, "list_experiments", **request) if e.get("name") == reference
    ]
    if not matches:
        where = f" for service {service_name!r}" if service_name else ""
        raise UsageError(
            f"no experiment named {reference!r}{where}; pass its experiment id "
            "(experiments list shows them)"
        )
    if len(matches) > 1:
        ids = ", ".join(sorted(e["experimentId"] for e in matches))
        raise UsageError(
            f"{len(matches)} experiments are named {reference!r} ({ids}); pass the experiment id"
        )
    found: JsonDict = client.call("get_experiment", experimentId=matches[0]["experimentId"])[
        "experiment"
    ]
    return found
