# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``list_all``: following a paginated list to its end, or to a limit."""

from __future__ import annotations

from typing import Any

from omni_experiments.lookup import list_all


class Pages:
    """A stand-in for the API client: answers each call with the next page."""

    def __init__(self, pages: list[list[str]]) -> None:
        self.pages = pages
        self.requests: list[dict[str, Any]] = []

    def call(self, operation: str, **request: Any) -> dict[str, Any]:
        self.requests.append({"operation": operation, **request})
        index = int(request.get("nextToken", 0))
        page: dict[str, Any] = {"items": self.pages[index]}
        if index + 1 < len(self.pages):
            page["nextToken"] = str(index + 1)
        return page


def names(items: list[Any]) -> list[str]:
    return [str(i) for i in items]


class TestListAll:
    def test_every_page_is_followed_to_the_end(self) -> None:
        client = Pages([["a", "b"], ["c", "d"], ["e"]])
        assert names(list_all(client, "ListThings")) == ["a", "b", "c", "d", "e"]  # type: ignore[arg-type]
        tokens = [r.get("nextToken") for r in client.requests]
        assert tokens == [None, "1", "2"]  # each request carries the previous page's token

    def test_a_limit_ends_the_walk_and_trims_the_last_page(self) -> None:
        client = Pages([["a", "b"], ["c", "d"], ["e"]])
        assert names(list_all(client, "ListThings", limit=3)) == ["a", "b", "c"]  # type: ignore[arg-type]
        assert len(client.requests) == 2  # the third page is never asked for

    def test_the_page_size_asked_for_never_exceeds_what_is_still_needed(self) -> None:
        client = Pages([["a", "b"], ["c", "d"], ["e"]])
        list_all(client, "ListThings", limit=3)  # type: ignore[arg-type]
        assert [r["maxResults"] for r in client.requests] == [3, 1]

    def test_without_a_limit_a_full_page_is_asked_for(self) -> None:
        client = Pages([["a"]])
        list_all(client, "ListThings")  # type: ignore[arg-type]
        assert client.requests[0]["maxResults"] == 100

    def test_the_request_is_passed_through(self) -> None:
        client = Pages([["a"]])
        list_all(client, "ListThings", targetServiceName="svc")  # type: ignore[arg-type]
        assert client.requests[0]["targetServiceName"] == "svc"
        assert client.requests[0]["operation"] == "ListThings"
