# Client-side runs (`experiments run`)

The SDK calls your agent once per turn, waits for its spans, scores them with AgentCore
`Evaluate`, and reports the results. Use it for agents outside AgentCore, or when you want only the
dataset's cases scored.

```bash
experiments run \
  --dataset agentcore:<datasetId>@<version> \
  --agent-endpoint <runtime ARN, https URL, or spec file> \
  --service-name support-agent --environment prod \
  --execution-role-arn arn:aws:iam::<account>:role/experiments-role \
  --rule examples/rules/pr.json
```

## How a run works

Everything below happens in your process, with your credentials. The service only stores what
the SDK reports and decides the verdict.

```
  your machine                                AgentCore / CloudWatch            Experiments API
  ────────────                                ──────────────────────            ───────────────
  1. find or create the experiment  ──────────────────────────────────────────► CreateExperiment
  2. load the dataset               ◄── GetDataset
  3. call the agent, turn by turn   ──► InvokeAgentRuntime (or your HTTPS URL)
                                        the agent writes spans ──► aws/spans
  4. wait 180 s for the spans
  5. read the session's spans       ◄── Logs Insights on aws/spans + event log group
  6. score them                     ──► Evaluate (once per evaluator)
  7. report each case               ──────────────────────────────────────────► PutExperimentRunResults
  8. close the run                  ──────────────────────────────────────────► CompleteExperimentRun
                                                                                 └─► verdict, exit code
```

1. **Find or create the experiment.** By `--experiment`, or by a name built from the service,
   environment, agent and dataset. It is a `DATASET` experiment, and fixes its agent, execution
   role (`--execution-role-arn`, required to create it) and results log group
   (`--results-log-group`, which must be under `/aws/cloudwatch/`). Evaluators and the dataset
   aren't part of it: each run declares its own (the rule's and `--evaluators`, and `--dataset`),
   so runs of one experiment can be scored differently and test different datasets. The derived
   name includes the dataset, so without `--experiment` another dataset is another experiment;
   pass `--experiment` to put a smoke set and a full set in one. Creating an experiment for an AgentCore Runtime ARN checks that the runtime
   exists in your account and Region (`TARGET_RUNTIME_NOT_FOUND`, or `TARGET_RUNTIME_CHECK_DENIED`,
   which may mean the runtime is missing; see [Permissions](permissions.md)).
2. **Load the dataset.** See [Datasets](datasets.md).
3. **Call the agent.** Before the first turn, each evaluator the run declares is looked up
   (`GetEvaluator`). An id the service doesn't find, or says isn't an evaluator id, is exit 3
   with the id, and nothing runs. A denied lookup is exit 3 too, naming the permission, as is a
   denied `Evaluate`, which is asked once per evaluator with an empty span that scores nothing:
   the run scores with your credentials, so it needs `bedrock-agentcore:GetEvaluator` and
   `bedrock-agentcore:Evaluate` (see [Permissions](permissions.md#client-side-runs)). A lookup
   that fails some other way (throttling, a server error) is left to the scoring step. Each case then runs in its own session through AgentCore's
   `OnDemandEvaluationDatasetRunner`. The session id is a hash of the run id and the case id. The
   SDK creates a trace id for each turn and sends it (`traceParent` for Runtime, `traceparent` for
   HTTP), so the agent's spans carry it. The agent's own instrumentation writes its spans, with
   `session.id`, to CloudWatch.
4. **Wait** `--evaluation-delay` seconds (default 180) for the spans to arrive.
5. **Collect the spans.** AgentCore's `CloudWatchAgentSpanCollector` queries `aws/spans` and the
   agent's event log group for each session.
6. **Score.** `Evaluate` runs once per evaluator the run declares, on that session's spans. A
   session-level evaluator returns one result; a trace-level one returns one per turn, and the
   case gets the lowest. See [Scores and case statuses](#scores-and-case-statuses).
7. **Report** each case (its turns, trace ids, outputs and raw scores) with
   `PutExperimentRunResults`, in batches of 25.
8. **Close the run** with `CompleteExperimentRun`. The service applies the rule to the reported
   scores, decides each case's status and the run's verdict ([Rules](rules.md)), writes the run's
   records to the results log group, and returns the verdict. The CLI exits with it.

The SDK never decides pass or fail itself.

## Options

| Flag | Default | Notes |
|---|---|---|
| `--experiment` | Built from service, environment, agent and dataset | Reused if it exists |
| `--rule` | None | A file or inline JSON. See [Rules](rules.md) |
| `--control` | None | Compare with an earlier run of the experiment: `latest-passed` (the newest earlier run that passed on the same dataset) or a run id. Checked before any case runs: no such run is exit 3. Rules can then gate on the control ([Rules](rules.md#gating-on-a-control)). Python: `run_experiment(control=...)`. In local mode, `--control-endpoint` runs a second agent as the control instead ([Local mode](local-mode.md#with-a-control-agent)) |
| `--evaluators` | None | Evaluator ids to score beside the rule's, comma-separated. The run declares the rule's and these, 1 to 20 in all; a run needs `--rule` or `--evaluators` |
| `--run-id` | A CI build id, else `sdk-<random>` | See [Run ids](#run-ids) |
| `--metadata k=v` | None | Stored on the run; repeatable. Use it to label A/B variants |
| `--description` | None | What the run is for, in your words: up to 1024 characters, one line. Stored on the run and shown by `experiments get`. A later `run` with the same `--run-id` must give the same one |
| `--agent-version` | None | Stored on the run as its target's `version`. See [Agents](agents.md#what-the-experiment-records) |
| `--tag k=v` | None | Tags the experiment when this run creates it; a run of an existing experiment doesn't change its tags. Repeatable |
| `--concurrency` | 4 | Cases run at once |
| `--evaluation-delay` | 180 | Seconds to wait for spans before scoring |
| `--span-timeout-seconds` | 300 | After that wait, the most seconds in total to keep looking for spans that haven't shown up. See [Timeouts](#timeouts) |
| `--turn-timeout-seconds` | 300 (Runtime), the spec's `timeoutSeconds` (HTTP, default 60) | See [Timeouts](#timeouts) |
| `--agentcore-region` | The Runtime ARN's region, else `--region` | Region for AgentCore calls |
| `--execution-role-arn` | None | Required to create the experiment; a run of an existing one can leave it out. See [Permissions](permissions.md#with-an-execution-role) |
| `--collect-trace-stats` | Off | Creates the experiment with trace stats on: after each run ends, the service collects statistics from the agent's spans for the run's cases (models, tools, calls, tokens, latency, failures), and `experiments get` shows them. The role needs the statements in [Trace stats](permissions.md#trace-stats). An existing experiment must already have them on, or the run is refused (exit 3) before any case runs: turn them on with `experiments update --collect-trace-stats`. Python: `run_experiment(collect_trace_stats=True)` |
| `--output json` | Text | Prints the full result as JSON |

Agent flags (`--request-template`, `--agent-qualifier`, `--event-log-group`) are in
[Agents](agents.md).

## Scores and case statuses

An evaluator that returns one result per session is reported as is. One that returns a result per
trace or tool call is reduced to the lowest score (or the last label).

| Case status | Meaning |
|---|---|
| Scored | Every evaluator in the rule's case criteria returned a result. The service decides pass or fail from the rule |
| `NOT_SCORED / SPANS_MISSING` | No spans were found for the session. Usually the agent isn't instrumented |
| `NOT_SCORED / SCORING_ERROR` | `Evaluate` failed. `SCORING_THROTTLED` if it was throttled |
| `TARGET_ERROR` | A turn failed. Later turns aren't run or reported, and the case isn't scored |
| `TIMED_OUT` | A turn took longer than the turn timeout |

## Timeouts

`--turn-timeout-seconds` sets how long one turn may take before it is `TIMED_OUT`. A timed-out case
counts as not passing, so a limit set too low gives a `FAILED` verdict (exit 1), not an unfinished
run.

`--span-timeout-seconds` bounds how long the run keeps looking for the spans of sessions that have
none after the `--evaluation-delay` wait. A session whose spans are there never waits. One whose
spans are missing is looked for every 30 seconds, and all such sessions share this one budget, so
an agent that emits no spans costs the run at most this long, not this long per group of
`--concurrency` sessions. Once it is spent, each remaining session is looked for once. A session
still without spans is `NOT_SCORED / SPANS_MISSING`. `0` looks once and never polls. Raise it if
your spans reach CloudWatch late (more than about 7 minutes after the last turn).

## Run ids

Without `--run-id`, the run id comes from the CI system when one is detected, so a retried build
reuses it:

| CI | Run id |
|---|---|
| GitHub Actions | `ci-<GITHUB_RUN_ID>-<GITHUB_RUN_ATTEMPT>` |
| AWS CodeBuild | `ci-<CODEBUILD_BUILD_ID>` |
| Any CI setting `BUILD_ID` | `ci-<BUILD_ID>` |
| GitLab | `ci-<CI_PIPELINE_ID>-<CI_JOB_ID>` |
| Anything else | `sdk-<random>` |

## Throttling and retries

The Experiments API limits each AWS account's request rate, and every caller in the account shares
the limit: many CI jobs reporting at once in one account can be throttled. A throttled call
(`ThrottlingException` or HTTP 429) is retried up to 8 times in all. Before each retry the SDK
sleeps a random time between 0 and a ceiling that starts at 0.5 seconds, doubles, and stops at 10
seconds, so it sleeps at most about 35 seconds (about 18 on average) and jobs throttled together
don't retry together. A server error or lost connection is retried up to 5 times, after 0.25, 0.5,
1 and 2 seconds.

Every retry sends the same request with the same `clientToken`, so a retry never reports a
result twice or starts a second run. A call still throttled after its last attempt fails the
command with exit 3; run fewer jobs at once in the account, or ask for a higher limit.

## Stopping

Ctrl-C or SIGTERM stops the run, even during the wait for spans. A turn already in flight gets up
to 30 seconds to finish. AgentCore scores the whole dataset before the SDK reports anything, so
stopping before then creates no run (exit 3); after it, the run is stopped (exit 2). A second
Ctrl-C exits at once, with exit 130. After SIGKILL, a run that was already created stays
`RUNNING` until someone stops it with `experiments stop`.

## Examples

- [AgentCore Runtime agent](examples/runtime-agent.md)
- [HTTP agent](examples/http-agent.md)
- [Streamed replies](examples/streaming-agent.md)
- [Multi-turn cases](examples/multi-turn.md)
- [A/B comparison](examples/ab-comparison.md)
