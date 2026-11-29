# AgentCore runtimes, datasets and evaluators

A run names three AgentCore resources: the agent (`--agent-endpoint`), the dataset
(`--dataset agentcore:<datasetId>@<version>`) and the evaluators (`--evaluators`, or a rule's
`evaluatorId`). These commands find them, so you don't need the AWS CLI or the console as well.
They are read-only: they call AgentCore's control plane with your credentials and change nothing.

| Command | What it shows |
|---|---|
| `experiments agentcore-runtimes list [--limit N]` | Your agent runtimes: id, name, status, version, last update |
| `experiments agentcore-runtimes get <runtime>` | One runtime: ARN, status, role, endpoints, and the `--agent-endpoint`, `--agent-qualifier` and `--service-name` a run takes |
| `experiments agentcore-datasets list [--limit N]` | Your datasets: id, name, status, example count |
| `experiments agentcore-datasets get <dataset> [--version V] [--examples [N]]` | One dataset: status, example count, published versions, the `--dataset` reference for the newest version, and with `--examples` its first N examples (10 by default) |
| `experiments agentcore-evaluators list [--type Builtin\|Custom] [--limit N]` | The evaluators you can use, built-in and your own |
| `experiments agentcore-evaluators get <evaluator>` | One evaluator: type, level, configuration (its judge instructions and rating scale), and how to name it in a run |

- `get` takes an id, an ARN (for a runtime, a runtime-endpoint ARN works too), or a name when only
  one resource has it. A name two resources share is an error that lists their ids.
- Every command takes `--output json` (the AgentCore response as it came, with a runtime's
  endpoints and a dataset's versions and examples added) and `--profile`.
- The region is `--region`, else `OMNI_EXPERIMENTS_REGION`, else your AWS profile's region, else
  us-east-1. AgentCore resources are regional: list in the region the agent runs in.
- A dataset's `get` never prints its presigned download link, so the output is safe in a CI log.
- `agentcore-runtimes get` shows `--service-name <runtime name>.<endpoint name>`. That is the
  `service.name` AgentCore Runtime gives an agent's spans unless the agent sets its own;
  `experiments check` confirms it from the spans.

```text
$ experiments agentcore-runtimes get support_agent
support_agent  (support_agent-AbCdE12345)
arn arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/support_agent-AbCdE12345
status READY  version 7  updated 2026-11-17T01:00:00+00:00
role arn:aws:iam::111122223333:role/agent
endpoints:
  DEFAULT              READY          live version 7
for experiments:
  --agent-endpoint arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/support_agent-AbCdE12345
  --service-name support_agent.DEFAULT   (usually; `experiments check` confirms it)
```

## Permissions

These calls are made with your own credentials. A refused call names the action it needed.

```json
{
  "Sid": "SeeAgentCoreResources",
  "Effect": "Allow",
  "Action": [
    "bedrock-agentcore:ListAgentRuntimes",
    "bedrock-agentcore:GetAgentRuntime",
    "bedrock-agentcore:ListAgentRuntimeEndpoints",
    "bedrock-agentcore:ListDatasets",
    "bedrock-agentcore:GetDataset",
    "bedrock-agentcore:ListDatasetVersions",
    "bedrock-agentcore:ListDatasetExamples",
    "bedrock-agentcore:ListEvaluators",
    "bedrock-agentcore:GetEvaluator"
  ],
  "Resource": "*"
}
```

`ListDatasetExamples` returns the dataset's content; leave it out to allow everything but
`--examples`. AgentCore answers `get` for a runtime id that doesn't exist with
`AccessDeniedException`; when you can list runtimes, the command says the runtime wasn't found
instead.
