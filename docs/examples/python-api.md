# Python API

`run_experiment(...)` does what `experiments run` does, from Python. Installing the package (see
[GETTING-STARTED.md](../../GETTING-STARTED.md)) makes it importable from your own code.
[examples/python_api.py](../../examples/python_api.py) is a complete script:

```python
from omni_experiments import AgentCoreEngine, ClientSettings, create_client, run_experiment
from omni_experiments.agentcore import runtime_event_log_group

api = create_client(ClientSettings(region="us-east-1"))
engine = AgentCoreEngine(region="us-east-1", event_log_group=runtime_event_log_group(AGENT_ARN))

result = run_experiment(
    dataset="agentcore:<datasetId>@1",
    agent_endpoint=AGENT_ARN,
    service_name="support-agent",
    environment="prod",
    api=api,
    engine=engine,
    rule="examples/rules/pr.json",
    execution_role_arn="arn:aws:iam::<account>:role/experiments-role",  # to create the experiment
)
print(result.verdict, result.verdict_reason)
```

`ClientSettings` picks the Experiments API's region differently from the CLI: `region=` if given,
else `AWS_DEFAULT_REGION` or your profile's region, else `us-east-1`. It doesn't read
`OMNI_EXPERIMENTS_REGION`. Pass `region=` to call the same region as the CLI.

`result` is a `RunResult`: `verdict`, `verdict_reason`, `summary`, `checks` (each a gate's
`metric`, `bound`, `observed`, `passed` and `decisive`, as the API returns them), `target` (the
run's target, such as `{"agentCoreRuntime": {"endpointArn": ..., "version": ...}}`),
`failed_cases` and `exit_code` (the same codes as the CLI). `on_note=` receives one-line notices,
such as an experiment with a `custom` target taking the run as custom; by default they go to
stderr as `note: ...`.

The run declares the evaluators it is scored with: the rule's, then `evaluators=[...]` (ids scored
beside the rule's), 1 to 20 in all. A run needs a rule or `evaluators=`.

`start_run(...)` starts a hosted run the same way: `dataset="agentcore:<datasetId>@<version>"`
(required, with a published version) is the dataset the run tests, and `rule=` and `evaluators=` give the run's evaluators
(at most 10). Runs of one experiment may test different datasets. With `create=HostedCreate(...)`, its `evaluators` are added to the run's
too; an experiment has none of its own. Creating an experiment needs `execution_role_arn=` (on
`run_experiment` or `HostedCreate`); without it the call raises `UsageError` before anything is
created.

## Calling the agent yourself

Pass `agent_invoker=` to call the agent your own way. An invoker has one method:

```python
from omni_experiments import AgentOutput


class MyInvoker:
    def invoke(self, turn_input: str, session_id: str, trace_id: str) -> AgentOutput:
        answer = call_my_agent(turn_input, session_id=session_id, trace_id=trace_id)
        return AgentOutput(output_text=answer, trace_id=trace_id)
```

AgentCore still scores the agent's spans, so the agent must set `session.id` to `session_id` and
should continue the trace `trace_id`.

`run_experiment` takes the same datasets as `experiments run` (an AgentCore dataset, or a local
`.jsonl` or `.csv` file). Two hooks are Python only: `dataset_source=`, an object whose `load()`
returns the cases, and `evaluator=`, an object whose `score(case, outputs)` scores each case
in-process instead of with AgentCore Evaluate.
