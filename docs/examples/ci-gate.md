# CI gate

Block a merge or deployment when the agent regresses. The CLI's exit code is the gate:

| Exit code | CI should |
|---|---|
| `0` | Pass |
| `1` | Fail: the agent didn't clear the rule |
| `2` | Fail or retry: the run didn't finish |
| `3` | Fail: a setup or usage error |

## Hosted run (AgentCore Runtime agents)

[examples/ci-gate.sh](../../examples/ci-gate.sh) starts a hosted run, waits, and exits with the
verdict. It reads its settings from environment variables:

```bash
export EXPERIMENT=support-agent-ci
export AGENT_ARN=arn:aws:bedrock-agentcore:us-east-1:<account>:runtime/<runtimeId>
export DATASET_ID=<datasetId>
export DATASET_VERSION=<version>              # a published version
export SERVICE_NAME=<service.name>
export ENVIRONMENT=prod
export TRACE_LOG_GROUPS="aws/spans /aws/bedrock-agentcore/runtimes/<runtimeId>-DEFAULT"
export RULE=examples/rules/pr.json
export EXECUTION_ROLE_ARN=arn:aws:iam::<account>:role/experiments-role
export GIT_SHA=$(git rev-parse HEAD)          # optional, recorded on the run

examples/ci-gate.sh
```

## Client-side run (any agent)

`experiments run` works the same way in CI. The run id comes from the CI system (GitHub Actions,
CodeBuild, GitLab, or `BUILD_ID`), so a retried build updates the same run:

```bash
experiments run \
  --dataset agentcore:<datasetId>@1 \
  --agent-endpoint examples/agents/bearer-token.json \
  --service-name <service.name> --environment prod \
  --execution-role-arn arn:aws:iam::<account>:role/experiments-role \
  --rule examples/rules/pr.json --agentcore-region us-east-1 \
  --metadata gitCommit="$GIT_SHA"
```

The CI job needs AWS credentials with the permissions in [Permissions](../permissions.md), and any
`ENV:` variable the agent spec names.
