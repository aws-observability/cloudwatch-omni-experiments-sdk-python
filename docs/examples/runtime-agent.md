# AgentCore Runtime agent

The simplest run: an agent on AgentCore Runtime, an AgentCore dataset, and a rule.

```bash
experiments run \
  --dataset agentcore:<datasetId>@1 \
  --agent-endpoint arn:aws:bedrock-agentcore:us-east-1:<account>:runtime/<runtimeId> \
  --service-name <service.name> --environment prod \
  --execution-role-arn arn:aws:iam::<account>:role/experiments-role \
  --rule examples/rules/pr.json \
  --evaluators Builtin.Correctness
```

The run takes a few minutes, mostly the 3-minute wait for spans. Output:

```text
PASSED: all checks passed
experiment exp-...  run sdk-...
```

A failed run lists the cases to look at:

```text
FAILED: pass rate 67% (required 90%)
experiment exp-...  run sdk-...
cases to look at:
  - follow-up: FAILED
```

## Variations

| To | Add |
|---|---|
| Send a different payload | `--request-template '{"input": {"prompt": "{{input}}"}}'` |
| Call a non-default endpoint | `--agent-qualifier <name>` |
| Read spans from a different log group | `--event-log-group <name>` |
| Allow slow turns | `--turn-timeout-seconds 600` |
| Get machine-readable output | `--output json` |

See [Client-side runs](../client-side-runs.md) and [Agents](../agents.md).
