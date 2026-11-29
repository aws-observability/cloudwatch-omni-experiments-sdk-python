# Hosted runs (`experiments start`)

`experiments start` asks the service to run the experiment on AgentCore BatchEvaluate. Nothing in
your process calls the agent. `--wait` waits for the verdict and exits with it.

```bash
experiments start --experiment support-agent-release \
  --agent-endpoint arn:aws:bedrock-agentcore:us-east-1:<account>:runtime/<agent> \
  --dataset agentcore:<datasetId>@3 \
  --service-name <service.name> --environment prod \
  --trace-log-group aws/spans \
  --trace-log-group /aws/bedrock-agentcore/runtimes/<runtimeId>-DEFAULT \
  --execution-role-arn arn:aws:iam::<account>:role/experiments-role \
  --rule examples/rules/release.json --wait
```

## How a hosted run works

The SDK starts the run and polls it. Everything else happens in the service and AgentCore, with
the experiment's [execution role](permissions.md#with-an-execution-role).

```
  your machine              Experiments service              AgentCore / CloudWatch
  ────────────              ───────────────────              ──────────────────────
  start ──────────────────► StartExperimentRun
                              └─► StartBatchEvaluation ────► calls the agent once per dataset turn
                                                              the agent writes spans ──► aws/spans
                                                              reads every session for service.name
                                                                in the trace log groups
                                                              scores each one with the run's
                                                                evaluators
                                                              writes results ──► /aws/cloudwatch/
                                                                evaluations/results/<serviceName>
                              reads the results ◄────────────┘
                              applies the rule, decides the verdict,
                              writes the run's records to the results log group
  wait: GetExperimentRun ──► status, sessions done, verdict
```

1. `start` calls `StartExperimentRun` with the run's dataset (`--dataset`) and evaluators (the
   rule's and `--evaluators`). The service checks the experiment and starts an AgentCore batch
   evaluation with the dataset version, agent, the run's evaluators, trace log groups and
   `service.name`.
2. AgentCore calls the agent for each turn of the dataset (`InvokeAgentRuntime`).
3. AgentCore reads the agent's spans from the trace log groups, selecting sessions by
   `service.name`. It doesn't limit itself to the sessions it just created, so **every session
   in the window is scored**, including traffic from before the run.
4. AgentCore scores each session with the run's evaluators and writes the results to its output log
   group, `/aws/cloudwatch/evaluations/results/<serviceName>`.
5. The service reads those results, applies the rule, decides the verdict, and writes the run's
   records to the experiment's results log group.
6. `wait` (or `start --wait`) polls `GetExperimentRun` and prints progress until the run ends,
   then exits with the verdict.

The SDK never reports results for a hosted run; the service refuses `PutExperimentRunResults` and
`CompleteExperimentRun` on one.

## Before your first hosted run

- **It scores the sessions already in CloudWatch, not the dataset's rows.** AgentCore reads every
  session in the experiment's trace log groups, so a small dataset on a busy agent can score
  hundreds of sessions, and each session costs evaluator calls. Try it on an agent with little traffic first.
  `experiments check --agent-endpoint <runtime ARN> --service-name <service.name>` shows how many
  sessions the agent has.
- **`--service-name` must be the `service.name` on the agent's spans.** AgentCore uses it to pick
  sessions. If it's wrong, the run finds nothing and ends `COMPLETED` with a failed verdict
  (`pass rate none`). It isn't always the runtime's name: runtime
  `support_agent-AbCdE12345` uses
  `support_agent.DEFAULT`. `experiments check --agent-endpoint <runtime ARN>`
  finds it.
- **Include `aws/spans` as a trace log group.** The agent's event log group alone doesn't hold the
  spans AgentCore needs to find sessions; without `aws/spans` the run finds none.
- **Runs take minutes**, more the more sessions there are. Sessions AgentCore can't evaluate count
  against the rule's `maxNotScoredRate` (5% by default).
- **A run that ends `DID_NOT_FINISH / INTERNAL_ERROR`**: retry it. If it keeps happening, open a
  GitHub issue or contact AWS Support with the run id.

## The experiment

`--experiment` takes an id (`exp-...`) or a name. Add `--service-name` to narrow a name. A hosted
run needs an experiment with an `agentCoreRuntime` target and 1 to 5 trace log groups. An
experiment with a `custom` target can't be hosted: pass a new `--experiment` name, and `start`
creates one.

`--agent-endpoint` is a runtime endpoint ARN of the experiment's runtime
(`...:runtime/<id>/runtime-endpoint/<name>`). A runtime ARN alone runs its `DEFAULT` endpoint. The
run's target is that endpoint and the request template; the service reads the runtime version the
endpoint points to when the run starts, and `experiments get` shows it.

**The run's dataset.** Every `start` needs `--dataset agentcore:<datasetId>@<version>`, whether
or not it creates the experiment: the run names the dataset it tests, and the experiment doesn't
fix one, so runs of one experiment can test different datasets. The version is required and must be
a published one (`experiments agentcore-datasets get <datasetId>` lists them); nothing picks the
latest for you. Only AgentCore datasets can be hosted, and not `DRAFT`: anything else is
exit 3 before anything is created or started. The service stores the dataset as the start names it
and doesn't look up its name: pass `--dataset-name <name>` to record one on the run (shown by `get`
and `list`), or the run's dataset has only its id. The SDK doesn't look the name up either, since
that would need `bedrock-agentcore:GetDataset` on your credentials.

**Creating it on first use.** If no experiment has that name, pass all of these and `start`
creates it, as a `DATASET` experiment:

| Flag | Notes |
|---|---|
| `--service-name` | The `service.name` on the agent's spans |
| `--environment` | Recorded on the experiment, for example `prod` |
| `--trace-log-group` | 1 to 5; repeat the flag. Include `aws/spans` |
| `--results-log-group` | Optional. Default `/aws/cloudwatch/experiments/results`. Left out, an existing experiment keeps its own |
| `--execution-role-arn` | Required to create it. See [Permissions](permissions.md#with-an-execution-role) |
| `--collect-trace-stats` | Optional. Creates it with trace stats on: after each run ends, the service collects statistics from the agent's spans onto the run, and `experiments get` shows them. The role needs the statements in [Trace stats](permissions.md#trace-stats). An existing experiment must already have them on (exit 3 otherwise); turn them on with `experiments update --collect-trace-stats` |

If the experiment already exists, these values must match it (`--collect-trace-stats` only needs
it to have trace stats on), or `start` exits 3 without starting anything; `--execution-role-arn` can be left out then. Passing only some of them is also exit 3,
and so is creating without `--execution-role-arn`. The service name and environment are fixed once the
experiment is created; to change them, create a new experiment. The execution role and the log
groups can be changed with `experiments update` ([Managing experiments](managing-experiments.md)). Creating it checks that the runtime exists in
your account and Region (`TARGET_RUNTIME_NOT_FOUND`, or `TARGET_RUNTIME_CHECK_DENIED`, which may
mean the runtime is missing; see [Permissions](permissions.md)). A start denied the runtime's
endpoint is `TARGET_ENDPOINT_DENIED`, which may likewise mean the endpoint is missing.

**The run's evaluators.** Every `start` needs `--rule`, `--evaluators`, or both: the run declares
the rule's evaluators, then the `--evaluators` ones, and is scored with those. A hosted run takes at
most 10 (AgentCore's limit); more is exit 3 before anything is created or started. The experiment
doesn't fix them, so each run can use different ones.

## Options

| Flag | Default | Notes |
|---|---|---|
| `--wait` | Off | Wait for the run to end and exit with its verdict |
| `--poll-seconds` | 15 | How often to check while waiting |
| `--timeout-seconds` | No limit | Stop waiting after this long. The run keeps going (exit 2) |
| `--rule` | None | What a run must clear to pass. See [Rules](rules.md) |
| `--evaluators` | None | Evaluator ids to score beside the rule's, comma-separated |
| `--metadata k=v` | None | Stored on the run |
| `--description` | None | What the run is for, in your words: up to 1024 characters, one line. Stored on the run and shown by `experiments get` |
| `--request-template` | `{"prompt":"{{turn.input}}"}` | JSON sent per turn, with exactly one `{{turn.input}}` as a whole string value. Stored on the run's target, and on a live control's. AgentCore checks it. Note: `run` uses `{{input}}` instead |
| `--control latest-passed\|<runId>` | None | Compare with an earlier run. See [Comparing with a control](#comparing-with-a-control) |
| `--control-endpoint` | None | Instead of `--control`: run this endpoint of the runtime alongside, as a live control |
| `--output json` | Text | |

Without `--wait`, `start` prints the run id and returns. Pick it up later with:

```bash
experiments wait <experimentId> <runId>
```

Ctrl-C or `--timeout-seconds` ends the wait, not the run. A run that is `STOPPING` is waited
through to its end.

## Comparing with a control

A rule can judge the run against a control ([Gating on a control](rules.md#gating-on-a-control)).
A hosted run takes one of these, and a rule that gates on the control needs one (exit 3 before
anything starts otherwise):

| Flag | Sent as `control` | The control is |
|---|---|---|
| `--control latest-passed` | `{"latestPassed": {}}` | The newest earlier run of the experiment with verdict `PASSED` on the same dataset (any version, any endpoint), looked up when the run starts (`CONTROL_RUN_NOT_FOUND` if there is none) |
| `--control <runId>` | `{"runId": "<runId>"}` | That run: `COMPLETED`, not a live control's run, on the same dataset (`CONTROL_RUN_INVALID` otherwise) |
| `--control-endpoint <endpoint ARN>` | `{"target": {"agentCoreRuntime": {"endpointArn": ..., "requestTemplate": ...}}}` | A live control: the service runs that endpoint too, over the same dataset, alongside the run |

```bash
experiments start --experiment support-agent-release \
  --agent-endpoint arn:aws:bedrock-agentcore:us-east-1:<account>:runtime/<agent>/runtime-endpoint/candidate \
  --control-endpoint arn:aws:bedrock-agentcore:us-east-1:<account>:runtime/<agent>/runtime-endpoint/prod \
  --dataset agentcore:<datasetId>@3 --rule rules/no-worse-than-prod.json --wait
```

```text
[hosted run] started run-01M7… in experiment exp-01M7…
[hosted run] its live control runs as run-01M7…-control
[hosted run run-01M7…] RUNNING: 12/45 sessions done, 8 in progress
[live control run-01M7…-control] RUNNING: 15/45 sessions done, 8 in progress
…
[hosted run] live control: run run-01M7…-control COMPLETED, pass rate 100%
FAILED: pass rate 93% vs control 100% (change -6.7 pp, required at least +0.0 pp)
```

With `--control-endpoint`:

- The control endpoint is checked as `--agent-endpoint` is (a runtime ARN alone is its `DEFAULT`
  endpoint). It must be another endpoint of the same runtime: the run's own endpoint, or one of
  another runtime, is exit 3 before anything starts.
- The service creates a second run, `<runId>-control` with role `CONTROL`, with the run's dataset
  version, evaluators, rule and `--request-template`, and starts both batch evaluations together.
  It is a second AgentCore batch evaluation (with its own evaluator calls and sessions scored) and
  counts toward the experiment's run quota.
- The run's verdict is against the control's run. A control that didn't finish gives the run
  `DID_NOT_FINISH` (`CONTROL_DID_NOT_FINISH`). The control's run never has a verdict or checks.
- `start` prints the control's run id; `--wait` and `experiments wait` wait on the run and show
  the control's progress beside it, then how it ended, then the run's verdict. `--output json`
  adds the control's run as `control_run`. The exit code is the run's.
- `experiments stop` of either run stops both. `experiments delete-run` of the run deletes its
  control's run too; the control's run can't be deleted on its own.

The Python API is the same: `start_run(..., control="latest-passed" | "<runId>")` or
`start_run(..., control_endpoint="<endpoint ARN>")`, then `wait_for_run(...,
on_control_poll=...)` to see the control's run while waiting. The result has `control_run_id` and
`role`.

## Permissions

A hosted run uses the experiment's execution role. Some permissions are checked at start, others
only during the run. See [Permissions](permissions.md).

## Examples

- [Hosted run](examples/hosted-run.md)
- [Hosted run with an execution role](examples/execution-role.md)
- [CI gate](examples/ci-gate.md)
