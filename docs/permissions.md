# Permissions for hosted runs

A hosted run uses the experiment's execution role (see
[With an execution role](#with-an-execution-role)). Every experiment has one, because creating an
experiment needs one. The service never keeps a copy of your credentials: your own permissions
only authorize the calls you make to the service.

Some permissions are checked when the run starts, and a missing one fails `start` with
`AccessDeniedException`. Others are checked later, so `start` succeeds and the run ends
`DID_NOT_FINISH / RUNNER_FAILED`, with AgentCore's error in the detail. A refused write to the
results log group ends it `RESULTS_WRITE_DENIED`. `wait` and `get` print the detail and add
`Likely cause: a missing permission` when it looks like a denial.

Creating an experiment for an AgentCore Runtime (from `start` or from `run`) checks that the runtime
exists: the service calls `bedrock-agentcore:GetAgentRuntime` on it with the execution role's
permissions. If AgentCore denies the call, the create fails with `AccessDeniedException:
TARGET_RUNTIME_CHECK_DENIED: <the role> was denied bedrock-agentcore:GetAgentRuntime on <ARN>, or
the runtime doesn't exist in this account and Region`, and nothing is created. AgentCore denies a
missing runtime too, so check the ARN first, then the role's permission. If AgentCore reports that
it has no such runtime, or the ID belongs to a runtime with a different ARN, the create fails with
`TARGET_RUNTIME_NOT_FOUND`.

The example policies below name each action and scope it to a resource, and give a reason for
each remaining `*`.

Two principals need permissions: you (the caller), and the experiment's execution role. The
caller needs only the Experiments actions and `iam:PassRole`. The AgentCore and CloudWatch Logs
permissions belong to the execution role, because the service makes those calls as the role.

The execution role needs:

| Permission | Resource | Checked |
|---|---|---|
| `bedrock-agentcore:StartBatchEvaluation` | `batch-evaluate/*` **and** `dataset/<datasetId>`, for each dataset the experiment's runs test (`batch-evaluate/*` alone is denied) | At start |
| `bedrock-agentcore:GetAgentRuntime` | The runtime | At create |
| `bedrock-agentcore:GetAgentRuntime`, `GetAgentRuntimeEndpoint` | The runtime and its endpoint | At start |
| `logs:StartQuery`, `GetQueryResults` | The trace log groups, including `aws/spans` | At start and during the run |
| `logs:CreateLogGroup`, `CreateLogStream`, `PutLogEvents` | `/aws/cloudwatch/evaluations/results/<serviceName>` (AgentCore's output; AgentCore creates the group if it doesn't exist) | At start and during the run |
| `logs:DescribeLogGroups` | `*` | At create and at start |
| `bedrock-agentcore:GetDataset` | `dataset/<datasetId>` | During the run |
| `bedrock-agentcore:InvokeAgentRuntime` | The runtime and its endpoint | During the run |
| `kms:DescribeKey`, `kms:Decrypt` | The dataset's key and custom evaluators' keys, if any | At start (dataset key: during the run) |
| `bedrock-agentcore:GetBatchEvaluation`, `StopBatchEvaluation` | `batch-evaluate/*` | While waiting or stopping |
| `logs:CreateLogGroup` | The experiment's results log group, when it doesn't exist | At create and update |
| `logs:CreateLogStream`, `PutLogEvents` | The experiment's results log group | When results are written |

The caller needs:

| Permission | Resource | Checked |
|---|---|---|
| The Experiments actions (`cloudwatch:CreateExperiment`, `GetExperiment`, and the others below) | The experiment, `experiment/*` (`ListExperiments`: `*`) | Every call |
| `cloudwatch:DeleteExperimentRun` | The experiment | `experiments delete-run` |
| `cloudwatch:UpdateExperiment` | The experiment | `experiments update` |
| `iam:PassRole` | The execution role | Create, and `experiments update --execution-role-arn` for a new role (the role must also be assumable by the service) |

Each run names its own dataset, so runs of one experiment can test different datasets. The role
needs the dataset permissions (and the dataset's key) for every dataset its runs test: list each
`dataset/<datasetId>`, or use `dataset/*`.

For a hosted run, built-in evaluators need nothing more (a client-side run scores with your own
credentials: see [Client-side runs](#client-side-runs)). A custom code evaluator needs
`lambda:InvokeFunction`, and a custom LLM-judge evaluator needs the model's invoke permission. If a run is denied
`bedrock-agentcore:ListDatasetExamples`, add it to the role.

Caller identity policy. Replace the placeholders. The Experiments actions are named after their
operations, in the `cloudwatch` namespace. An experiment's ARN is
`arn:${Partition}:cloudwatch:${Region}:${Account}:experiment/${ExperimentId}`. Runs have no ARN of
their own: every run action is authorized on its experiment's ARN. For the execution role's
trust policy and permissions policy, see [With an execution role](#with-an-execution-role).

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "ExperimentsApi",
      "Effect": "Allow",
      "Action": [
        "cloudwatch:CreateExperiment",
        "cloudwatch:GetExperiment",
        "cloudwatch:UpdateExperiment",
        "cloudwatch:DeleteExperiment",
        "cloudwatch:StartExperimentRun",
        "cloudwatch:GetExperimentRun",
        "cloudwatch:ListExperimentRuns",
        "cloudwatch:PutExperimentRunResults",
        "cloudwatch:CompleteExperimentRun",
        "cloudwatch:StopExperimentRun",
        "cloudwatch:DeleteExperimentRun"
      ],
      "Resource": "arn:aws:cloudwatch:<region>:<account>:experiment/*"
    },
    {
      "Sid": "ListExperiments",
      "Effect": "Allow",
      "Action": "cloudwatch:ListExperiments",
      "Resource": "*"
    },
    {
      "Sid": "PassTheExecutionRole",
      "Effect": "Allow",
      "Action": "iam:PassRole",
      "Resource": "arn:aws:iam::<account>:role/<execution-role-name>"
    }
  ]
}
```

- `ListExperiments` uses `*`: it lists the account's experiments, so it isn't authorized on any one
  experiment ARN.
- To set a different role on an experiment, add that role to `PassTheExecutionRole`.
- You can tag an experiment when you create it, and use `aws:RequestTag/${TagKey}` and
  `aws:TagKeys` on `CreateExperiment`, and `aws:ResourceTag/${TagKey}` on the other actions. Runs
  have no tags: run actions are checked against their experiment's tags.

When `start` is refused, the CLI names the missing permission if IAM's message includes it:

```text
error: AccessDeniedException: User: ... is not authorized to perform: bedrock-agentcore:StartBatchEvaluation on resource: arn:aws:bedrock-agentcore:us-east-1:111122223333:dataset/ds-1
hint: Missing permission: bedrock-agentcore:StartBatchEvaluation on arn:aws:bedrock-agentcore:us-east-1:111122223333:dataset/ds-1. A hosted run uses its experiment's execution role; "Permissions for hosted runs" in docs/permissions.md lists what each needs.
```

Messages from the service and AgentCore are printed as they are.

## With an execution role

An experiment names an IAM role in its own account (`experimentConfig.dataset.executionRoleArn`
in the API). The service assumes the role for that experiment's hosted runs and records, instead
of using your credentials. Creating an experiment needs one, whatever credentials you sign in
with: without `--execution-role-arn` (`execution_role_arn=` in Python) the SDK refuses the create
with exit 3, before calling the service.

- The role must be in the experiment's account. Each session lasts at most 1 hour; the service
  assumes the role again as needed.
- Creating the experiment assumes the role once, so a role the service can't assume fails the
  create. Changing the role with `experiments update` checks the new role the same way. For an
  AgentCore Runtime target the role then checks the runtime (`bedrock-agentcore:GetAgentRuntime`),
  so the role needs that permission too.
- The caller needs `iam:PassRole` on the role each time it sets one: at create, and on
  `experiments update --execution-role-arn` for the new role. With that and the Experiments
  actions, a caller can create an experiment and start hosted runs.
- The trust policy names the CloudWatch service principal, `cloudwatch.amazonaws.com`.
- When you create a space in the CloudWatch console, you can opt in to having it create the role,
  `CloudWatchOmniExperimentsRole-<timestamp>`, with this trust policy and a permissions policy that
  covers every runtime, dataset and results log group in the space's account and Region, plus
  [trace stats](#trace-stats).
- Otherwise, create the role with the trust policy and permissions policy below.

Trust policy:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Principal": { "Service": "cloudwatch.amazonaws.com" },
      "Action": "sts:AssumeRole",
      "Condition": {
        "StringEquals": { "aws:SourceAccount": "<account>" },
        "ArnLike": { "aws:SourceArn": "arn:aws:cloudwatch:<region>:<account>:experiment/*" }
      }
    }
  ]
}
```

Permissions policy:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "StartBatchEvaluation",
      "Effect": "Allow",
      "Action": "bedrock-agentcore:StartBatchEvaluation",
      "Resource": [
        "arn:aws:bedrock-agentcore:<region>:<account>:batch-evaluate/*",
        "arn:aws:bedrock-agentcore:<region>:<account>:dataset/*"
      ]
    },
    {
      "Sid": "BatchEvaluations",
      "Effect": "Allow",
      "Action": ["bedrock-agentcore:GetBatchEvaluation", "bedrock-agentcore:StopBatchEvaluation"],
      "Resource": "arn:aws:bedrock-agentcore:<region>:<account>:batch-evaluate/*"
    },
    {
      "Sid": "DatasetRuns",
      "Effect": "Allow",
      "Action": ["bedrock-agentcore:GetDataset", "bedrock-agentcore:InvokeAgentRuntime"],
      "Resource": [
        "arn:aws:bedrock-agentcore:<region>:<account>:dataset/*",
        "arn:aws:bedrock-agentcore:<region>:<account>:runtime/<runtime-id>",
        "arn:aws:bedrock-agentcore:<region>:<account>:runtime/<runtime-id>/runtime-endpoint/*"
      ]
    },
    {
      "Sid": "ResolveTheRuntime",
      "Effect": "Allow",
      "Action": ["bedrock-agentcore:GetAgentRuntime", "bedrock-agentcore:GetAgentRuntimeEndpoint"],
      "Resource": [
        "arn:aws:bedrock-agentcore:<region>:<account>:runtime/<runtime-id>",
        "arn:aws:bedrock-agentcore:<region>:<account>:runtime/<runtime-id>/runtime-endpoint/*"
      ]
    },
    {
      "Sid": "DescribeLogGroups",
      "Effect": "Allow",
      "Action": "logs:DescribeLogGroups",
      "Resource": "*"
    },
    {
      "Sid": "ResultsLogs",
      "Effect": "Allow",
      "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents", "logs:GetLogEvents"],
      "Resource": [
        "arn:aws:logs:<region>:<account>:log-group:/aws/cloudwatch/evaluations/results/<service-name>",
        "arn:aws:logs:<region>:<account>:log-group:/aws/cloudwatch/evaluations/results/<service-name>:*",
        "arn:aws:logs:<region>:<account>:log-group:/aws/cloudwatch/experiments/results",
        "arn:aws:logs:<region>:<account>:log-group:/aws/cloudwatch/experiments/results:*"
      ]
    },
    {
      "Sid": "ReadAgentSpans",
      "Effect": "Allow",
      "Action": ["logs:StartQuery", "logs:GetQueryResults", "logs:GetLogEvents", "logs:FilterLogEvents"],
      "Resource": [
        "arn:aws:logs:<region>:<account>:log-group:aws/spans",
        "arn:aws:logs:<region>:<account>:log-group:/aws/bedrock-agentcore/runtimes/<runtime-id>-*"
      ]
    }
  ]
}
```

- `<service-name>` is the experiment's service name (`--service-name`, `target.serviceName` in the
  API), as given. For an AgentCore Runtime it is usually `<runtime-name>.<endpoint-name>`, for
  example `my_agent.DEFAULT`, so the group is `/aws/cloudwatch/evaluations/results/my_agent.DEFAULT`.
  The service replaces each character other than letters, digits, `.`, `-`, `_`, `/` and `#` with
  `_`, and uses `default` for an empty name. Add one entry for each service name the role's
  experiments use.
- `<runtime-id>-*` matches the runtime's log groups,
  `/aws/bedrock-agentcore/runtimes/<runtime-id>-<endpoint-name>`, for each of its endpoints.
- Add any trace log group other than `aws/spans` and the runtime's own to `ReadAgentSpans`, and any
  `--results-log-group` you pass to `ResultsLogs` (the example uses
  `/aws/cloudwatch/experiments/results`).
- `StartBatchEvaluation` supports resource-level permissions: it is authorized on the new batch
  evaluation (`batch-evaluate/*`) and on the dataset the run tests; `batch-evaluate/*` alone is
  denied.
- `DescribeLogGroups` uses `*` because it is a list call: the service makes it with the results
  log group's name as a prefix, to check that the group exists.
- `ResolveTheRuntime` covers two checks: the service checks the runtime when you create the
  experiment, and reads the runtime version from its endpoint when a run starts. Without
  `GetAgentRuntimeEndpoint`, `start` fails with `AccessDeniedException: TARGET_ENDPOINT_DENIED`.
  AgentCore denies a missing endpoint too, so check the endpoint ARN first.
- `logs:CreateLogGroup` lets the role create the two results log groups. The service creates the
  experiment's results log group at create and update when it doesn't exist (a denied create is
  `RESULTS_LOG_GROUP_NOT_FOUND`, naming the role and the permission). AgentCore creates
  `/aws/cloudwatch/evaluations/results/<service-name>` on the first run of each service name; when
  the role can't, `start` fails with `HOSTED_RESULTS_LOG_GROUP_MISSING`. If you create both groups
  yourself, the role doesn't need `logs:CreateLogGroup`.
- The results log group's name must start with `/aws/cloudwatch/` (the default is
  `/aws/cloudwatch/experiments/results`); the service refuses another name.
- A custom evaluator that calls a Bedrock model needs `bedrock:InvokeModel` and
  `bedrock:InvokeModelWithResponseStream` on it. One with a customer managed key needs
  `kms:Decrypt` and `kms:DescribeKey`, and the key policy must allow the role.

| Error | Where | Fix |
|---|---|---|
| `EXECUTION_ROLE_NOT_ASSUMABLE` | Create (`ValidationException`); start, stop, reports (`AccessDeniedException`) | The trust policy doesn't let the service assume the role |
| `EXECUTION_ROLE_REQUIRED` | Same | The experiment has no execution role. Create it with `--execution-role-arn`, or give an existing one a role with `experiments update` ([Managing experiments](managing-experiments.md)) |
| `The service couldn't assume the experiment's executionRoleArn right now ...` | `ServiceUnavailableException` | STS was throttled or failed. The SDK retries. |

**Setting the role.** Pass `--execution-role-arn` to `experiments run`, or to `experiments start`
along with the other create flags:

```bash
experiments start --experiment release-gate --agent-endpoint "$RUNTIME_ARN" \
  --dataset agentcore:ds-1@1 --service-name my-agent --environment prod \
  --trace-log-group aws/spans --rule rule.json \
  --execution-role-arn arn:aws:iam::111122223333:role/experiments-role
```

- The role is set when the experiment is created, and changed with `experiments update
  --execution-role-arn` (with `--results-log-group`; you need `iam:PassRole` on the new role, and
  no run may be `RUNNING` or `STOPPING`). On `run` and `start`, naming a role other than the
  experiment's is exit 3: a run can't change it. Leave the flag off to use the experiment's
  existing role. Creating without it is exit 3.
- On `start`, the flag alone (without the create flags) is exit 3. `--dataset` isn't a create
  flag: every `start` names the dataset its run tests.
- The SDK only checks the ARN format. The service checks the role itself when it creates the
  experiment, and when `experiments update` names a new one.
- `get` shows the role; in `--output json` it is `experimentConfig.dataset.executionRoleArn`. An
  API model without `experimentType` and `experimentConfig` (from `--api-model-dir`) fails with
  exit 3.

## Client-side runs

A client-side run (`experiments run`) calls the agent, reads the dataset, collects the spans and
scores them from your machine, so AgentCore and CloudWatch Logs see **your** credentials, not the
execution role's. The execution role is still needed to create the experiment.

Your identity needs, beside the Experiments actions and `iam:PassRole` above:

| Permission | Resource | Why |
|---|---|---|
| `bedrock-agentcore:GetEvaluator`, `Evaluate` | `arn:${Partition}:bedrock-agentcore:${Region}:${Account}:evaluator/<evaluatorId>`, for each evaluator the run declares, built-ins included (`evaluator/Builtin.Helpfulness`) | `GetEvaluator`: AgentCore's runner reads the evaluator's level. `Evaluate`: scoring |
| `bedrock-agentcore:InvokeAgentRuntime` | `runtime/<runtimeId>` and `runtime/<runtimeId>/runtime-endpoint/*` (an AgentCore Runtime agent) | Calling the agent |
| `bedrock-agentcore:GetDataset` | `dataset/<datasetId>` (an AgentCore dataset) | Loading the cases (the content comes from the download link `GetDataset` returns) |
| `logs:StartQuery`, `GetQueryResults` | `aws/spans` and `/aws/bedrock-agentcore/runtimes/<runtimeId>-<endpoint>`, each also with `:*` | Collecting the agent's spans |

Built-in evaluators are named in your own account and Region, so a policy scoped to evaluator ARNs
lists each built-in it scores with. `experiments check` also reads the runtime
(`bedrock-agentcore:GetAgentRuntime` on `runtime/<runtimeId>`) for its `agent` line; a run doesn't.

Before the first turn, the run checks the two scoring permissions: it looks each evaluator up, and
asks `Evaluate` with one empty span, which the service refuses as invalid only after it has
authorized the call (nothing is scored). A denial of either stops the run with exit 3, naming the
permission, and the agent is not called. Without them, every case would be called and then fail to
score. `experiments check --agent-endpoint <arn>` (or `--evaluators <ids>`) runs the same two checks.

## Trace stats

An experiment created with `--collect-trace-stats` (or changed with `experiments update
--collect-trace-stats`) has the service collect statistics from the agent's spans after each run
ends. The service reads the spans with the execution role, through CloudWatch's telemetry query API. Add these two
statements to the execution role's permissions policy:

```json
{
  "Sid": "ReadTelemetry",
  "Effect": "Allow",
  "Action": [
    "cloudwatch:StartTelemetryQuerySession",
    "cloudwatch:ListTelemetryQuerySessions",
    "cloudwatch:StopTelemetryQuerySession",
    "cloudwatch:StartTelemetryQuery",
    "cloudwatch:GetTelemetryQueryResults",
    "cloudwatch:StopTelemetryQuery"
  ],
  "Resource": "*"
},
{
  "Sid": "ReadTelemetryDataset",
  "Effect": "Allow",
  "Action": "cloudwatch:GetRecords",
  "Resource": "arn:aws:cloudwatch:<region>:<account>:dataset/default"
}
```

- The service checks the role when trace stats are turned on (at create, and on `experiments update`
  with trace stats on). A role that can't read the telemetry is refused with a `ValidationException`
  whose message starts `TRACE_STATS_ACCESS_DENIED:` and names the role.
- If the role loses the permission later, the run itself is unaffected; its trace stats end
  `UNAVAILABLE (ACCESS_DENIED)`.
- Your credentials need nothing more: trace stats are read with `experiments get`, like the run.

