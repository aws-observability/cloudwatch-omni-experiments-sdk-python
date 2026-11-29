# Hosted run

The service runs the evaluation on AgentCore BatchEvaluate, as the experiment's execution role
(set up as in [Hosted run with an execution role](execution-role.md)). Read
[Before your first hosted run](../hosted-runs.md#before-your-first-hosted-run) first: a hosted run
scores every session in the trace log groups, not just the dataset's.

## First run: create the experiment and start

```bash
experiments start --experiment support-agent-release \
  --agent-endpoint arn:aws:bedrock-agentcore:us-east-1:<account>:runtime/<runtimeId> \
  --dataset agentcore:<datasetId>@1 \
  --service-name <service.name> --environment prod \
  --trace-log-group aws/spans \
  --trace-log-group /aws/bedrock-agentcore/runtimes/<runtimeId>-DEFAULT \
  --execution-role-arn arn:aws:iam::<account>:role/experiments-role \
  --rule examples/rules/release.json \
  --wait
```

While it waits, progress goes to stderr. At the end:

```text
PASSED: all checks passed
experiment exp-...  run run-...
```

## Later runs: the experiment exists

```bash
experiments start --experiment support-agent-release \
  --agent-endpoint arn:aws:bedrock-agentcore:us-east-1:<account>:runtime/<runtimeId> \
  --dataset agentcore:<datasetId>@2 --rule examples/rules/release.json --wait
```

Every start names its dataset. Runs of one experiment can test different datasets, a smoke set and
a full set for example:

```bash
experiments start --experiment support-agent-release --agent-endpoint <runtime ARN> \
  --dataset agentcore:<smokeDatasetId>@<version> --rule examples/rules/release.json
```

## Start now, wait later

```bash
experiments start --experiment support-agent-release --agent-endpoint <runtime ARN> \
  --dataset agentcore:<datasetId>@2 --rule examples/rules/release.json
# prints the experiment id and run id

experiments wait <experimentId> <runId> --timeout-seconds 1800
experiments stop <experimentId> <runId> --detail "wrong dataset"   # if needed
```

## If it is refused

A missing permission at start fails with `AccessDeniedException`, and the CLI's `hint:` line names
the permission. Some permissions are only checked during the run; then the run ends
`DID_NOT_FINISH / RUNNER_FAILED` and `experiments get <experimentId> <runId>` shows AgentCore's
error. See [Permissions](../permissions.md).
