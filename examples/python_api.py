# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run an experiment from Python instead of the CLI.

Set AGENT_ARN, DATASET, SERVICE_NAME and EXECUTION_ROLE_ARN (and AWS_PROFILE), then:

    python examples/python_api.py
"""

from __future__ import annotations

import os

from omni_experiments import (
    AgentCoreEngine,
    AgentOutput,
    ClientSettings,
    create_client,
    run_experiment,
)
from omni_experiments.agentcore import runtime_event_log_group

REGION = "us-east-1"


class EchoInvoker:
    """A custom invoker: call your agent however you like and return its answer.

    The agent must still send spans to CloudWatch with ``session.id`` set to ``session_id``, and
    should continue the trace ``trace_id``, or AgentCore has nothing to score.
    """

    def invoke(self, turn_input: str, session_id: str, trace_id: str) -> AgentOutput:  # noqa: ARG002
        answer = f"echo: {turn_input}"  # replace with a call to your agent
        return AgentOutput(output_text=answer, trace_id=trace_id)


def main() -> int:
    api = create_client(ClientSettings(region=REGION))
    agent_arn = os.environ["AGENT_ARN"]
    engine = AgentCoreEngine(region=REGION, event_log_group=runtime_event_log_group(agent_arn))

    result = run_experiment(
        # The dataset this run tests, for example agentcore:<datasetId>@1. Each run names its own,
        # so runs of one experiment may test different ones.
        dataset=os.environ["DATASET"],
        agent_endpoint=agent_arn,
        service_name=os.environ["SERVICE_NAME"],
        environment="staging",
        api=api,
        engine=engine,
        rule="examples/rules/pr.json",
        # Creating the experiment needs a role; a run of an existing one can leave it out.
        execution_role_arn=os.environ["EXECUTION_ROLE_ARN"],
        metadata={"promptVersion": "A"},
        # agent_invoker=EchoInvoker(),  # to call the agent yourself
    )
    print(result.verdict, result.verdict_reason)
    for case in result.failed_cases:
        print(f"  {case.case_id}: {case.status}")
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
