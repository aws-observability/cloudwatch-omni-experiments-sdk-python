# Examples

One worked example per kind of run. Each assumes the setup in
[GETTING-STARTED.md](../../GETTING-STARTED.md), with the credentials set once:

```bash
export AWS_PROFILE=<profile for your account>
```

Before a first run, `experiments check --agent-endpoint <agent> --dataset <dataset>` confirms the
setup and finds the agent's `service.name`. The run that creates an experiment needs an execution
role (`--execution-role-arn`; see [Permissions](../permissions.md#with-an-execution-role)).

| Example | Command | Agent |
|---|---|---|
| [AgentCore Runtime agent](runtime-agent.md) | `run` | AgentCore Runtime |
| [HTTP agent](http-agent.md) | `run` | HTTPS, with a bearer token, API key or SigV4 |
| [Streamed replies](streaming-agent.md) | `run` | HTTPS, SSE or NDJSON, including AG-UI |
| [Multi-turn cases](multi-turn.md) | `run` | Any |
| [A/B comparison](ab-comparison.md) | `run` | Any |
| [Hosted run](hosted-run.md) | `start` | AgentCore Runtime |
| [Hosted run with an execution role](execution-role.md) | `start` | AgentCore Runtime, an IAM role |
| [CI gate](ci-gate.md) | `start` or `run` | Any |
| [Python API](python-api.md) | `run_experiment(...)` | Any, including your own invoker |

The rule, agent spec and dataset files these examples use are in [examples/](../../examples).
