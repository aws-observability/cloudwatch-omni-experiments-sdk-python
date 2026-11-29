# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Experiments API surface the SDK calls.

Method names and keyword arguments follow boto3 conventions (snake_case methods, camelCase
parameters, plain-dict responses), so the generated client can satisfy this protocol with a
thin adapter once the operations are public. Errors are
raised as :class:`omni_experiments.errors.ApiError`; the adapter maps ``ClientError`` to it.

``start_experiment_run`` starts a hosted run: the service runs the dataset on AgentCore
BatchEvaluate and the caller polls ``get_experiment_run`` (see :mod:`omni_experiments.hosted`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from omni_experiments.types import JsonDict


class ExperimentsApi(Protocol):
    def create_experiment(self, **kwargs: Any) -> JsonDict: ...

    def get_experiment(self, **kwargs: Any) -> JsonDict: ...

    def delete_experiment(self, **kwargs: Any) -> JsonDict: ...

    def list_experiments(self, **kwargs: Any) -> JsonDict: ...

    def get_experiment_run(self, **kwargs: Any) -> JsonDict: ...

    def list_experiment_runs(self, **kwargs: Any) -> JsonDict: ...

    def put_experiment_run_results(self, **kwargs: Any) -> JsonDict: ...

    def complete_experiment_run(self, **kwargs: Any) -> JsonDict: ...

    def stop_experiment_run(self, **kwargs: Any) -> JsonDict: ...

    def start_experiment_run(self, **kwargs: Any) -> JsonDict: ...

    def delete_experiment_run(self, **kwargs: Any) -> JsonDict: ...

    def update_experiment(self, **kwargs: Any) -> JsonDict: ...
