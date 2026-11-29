# Local mode (`--local`)

Run a dataset against an agent on your machine, score it with your own code evaluators, AgentCore
evaluators, or both, and keep the run in your workspace's `.omni` folder, where the
[Amazon CloudWatch Omni extension for VS Code](https://marketplace.visualstudio.com/items?itemName=AmazonWebServices.amazon-cloudwatch-omni)'s
local mode reads it. The Experiments service is never called: the SDK computes the verdict, with the same
rules as the service. With code evaluators only, nothing is sent anywhere and no AWS credentials are
needed; AgentCore evaluators call AgentCore `Evaluate` with yours.

```bash
cd ~/src/refund-agent            # the workspace root: the folder with .omni
experiments run --local \
  --dataset cases.jsonl \
  --agent-endpoint http://localhost:8080/invoke \
  --evaluator evals/correctness.py:Correctness \
  --rule rules/pr.json \
  --experiment refund-agent
```

```text
[local] workspace /Users/you/src/refund-agent
[local] dataset /Users/you/src/refund-agent/cases.jsonl
[local] evaluator correctness: evals/correctness.py:Correctness (code) ready
[local] 1/5 cases done
...
[local] run written to /Users/you/src/refund-agent/.omni/experiments/exp-8QC1…/runs/sdk-3f2a…
FAILED: pass rate 60% (required 80%) (local)
experiment exp-8QC1…  run sdk-3f2a…
cases to look at:
  - c-planet: FAILED
```

With only code evaluators, local mode makes no AWS call. `OMNI_EXPERIMENTS_MODE=local` turns it on for every command, like `--local`. The exit codes are the
same as for any run: `0` passed (or no rule), `1` failed, `2` did not finish, `3` usage or setup
error.

## The workspace root

Run from your workspace root: the folder that has `.omni` in it (the CloudWatch Omni VS Code extension creates it when you
open the folder). The SDK doesn't look in parent folders and doesn't create `.omni`; in CI, run
`mkdir .omni` first.

A dataset the CloudWatch Omni VS Code extension wrote can be passed as it is:
`--dataset .omni/dataset-versions/<datasetId>/<version>/examples.jsonl`. Its examples' `scenario_id`
is the case id ([Datasets](datasets.md#local-files)).

Every path you pass (the dataset, the rule, an evaluator file, an HTTP-agent spec) is read
relative to the workspace root, and a path outside it is refused. The run records each one's
absolute path and content hash, so the CloudWatch Omni VS Code extension can open the files and tell you when two runs used
different ones.

## Code evaluators

An evaluator is a Python class with a `score(case, outputs)` method that returns a list of
`EvaluatorResult`. Name it `path/to/file.py:Class` (a file in the workspace) or `module:Class`
(importable from the workspace root). Repeat `--evaluator` for more than one.

```python
from omni_experiments.types import EvaluatorResult

class Correctness:
    evaluator_id = "correctness"   # the id the rule uses; defaults to the class name

    def score(self, case, outputs):
        want = case.turns[-1].expected_response
        got = outputs[-1].output_text
        ok = want is not None and want.lower() in got.lower()
        return [EvaluatorResult("correctness", score=1.0 if ok else 0.0,
                                explanation=f"expected {want!r}, got {got!r}")]
```

The class is created with no arguments. An evaluator that raises scores that case as
`SCORING_ERROR`, and the case is `NOT_SCORED` if a case criterion names it. Return a `score` for a
numeric threshold (`minScore`) or a `label` for a categorical one (`passLabels`).

Before any case runs, the SDK loads every evaluator, checks that every evaluator the rule names is
one of them, and checks that the agent is listening. Any problem stops the run (exit 3) before
anything is written.

## AgentCore evaluators

Name an AgentCore evaluator by its id or ARN: `--evaluator Builtin.Helpfulness` (or the
comma-separated `--evaluators`), beside code evaluators or on its own. AgentCore scores the agent's
spans, so the agent must be instrumented (OpenTelemetry, OpenInference, Strands) and send its spans
to the CloudWatch Omni VS Code extension's local collector, the OTEL settings in `.env.omni`. The SDK reads them from
`.omni/traces.jsonl` (and `.omni/logs.jsonl`) instead of CloudWatch and sends them to `Evaluate`, in
the same ADOT form AgentCore reads from `aws/spans`.

```bash
experiments run --local --dataset cases.jsonl --agent-endpoint http://localhost:8080/invoke \
  --evaluator Builtin.Helpfulness --evaluator evals/correctness.py:Correctness \
  --rule rules/pr.json --agentcore-region us-east-1
```

- A case's spans are the traces its turns started (each turn's `traceparent` has a new trace id,
  which an instrumented agent continues), and any span with `session.id` set to the case's session
  id. The SDK waits for each turn's root span: the span whose parent is the `traceparent`'s.
- `--evaluation-delay` (default 5 s here, 180 s with CloudWatch) is how long it waits after the last
  turn before scoring, and `--span-timeout-seconds` (default 30 s) how long it then looks for each
  session's spans. An agent whose exporter batches spans for longer needs a longer wait.
- `Evaluate` needs your AWS credentials (`--profile`, or the usual environment) and
  `bedrock-agentcore:GetEvaluator` and `bedrock-agentcore:Evaluate`. Before the agent is called,
  the SDK checks the credentials work (with `sts:GetCallerIdentity`), that each evaluator exists,
  and that you may call `Evaluate`; any failure is exit 3.
- The region is `--agentcore-region`, else your AWS session's as boto3 finds it (`AWS_DEFAULT_REGION`, or the profile's `region`), else `us-east-1`.
- The spans you send are your agent's inputs and outputs: they go to AgentCore for scoring, as
  they do from CloudWatch.

## Checking first

`experiments check --local` (or with `OMNI_EXPERIMENTS_MODE=local`) checks a local run from the
workspace root without starting one: that the agent is listening (nothing is sent), that the
dataset file loads, and what `.omni/traces.jsonl` holds. CloudWatch and the Experiments service
aren't called. With AgentCore evaluators (`--evaluators Builtin.Helpfulness`) it also checks your
credentials and that you may score, and no spans in `.omni/traces.jsonl` is a `FAIL`: the agent's
spans aren't reaching the CloudWatch Omni VS Code extension's collector, so start it with the OTEL settings in `.env.omni`.
With code evaluators only, it is a `note`.

```text
$ experiments check --local --agent-endpoint http://localhost:8080/invoke --dataset cases.jsonl
ok    workspace  /Users/you/src/refund-agent (runs are kept in .omni)
ok    agent      http://localhost:8080/invoke is listening (nothing was sent)
ok    dataset    cases.jsonl: 5 cases
ok    spans      .omni/traces.jsonl: 212 spans in 14 traces, 9 sessions; service.name refund-agent
ready
```

## The agent

`--agent-endpoint` is an `http://localhost` URL, any `https://` URL, or an HTTP-agent spec file
([Agents](agents.md#http-agents)). Each turn gets a W3C `traceparent` with a new trace id, which is
recorded on the case, so a case links to the agent's trace in the CloudWatch Omni VS Code extension when the agent sends
its spans to the CloudWatch Omni VS Code extension's collector. AgentCore Runtime ARNs need AWS and aren't taken.

## Comparing with an earlier run

`--control` works as it does with the service, over the runs in `.omni`: `latest-passed` is the
newest earlier local run of the experiment that passed, or name a run id. Rules can then use
`vsControl`, `regressedCases`, `fixedCases` and `unpairedCaseRate` ([Rules](rules.md#gating-on-a-control)).
A live control's run (below) is never one: `latest-passed` skips it, and naming it is
`CONTROL_RUN_INVALID`, as is naming a run that hasn't completed.

### With a control agent

`--control-endpoint` (instead of `--control`) runs a second agent, the control, over the same
dataset, and compares the run with it: your change against the version it replaces, both running
on your machine. It takes what `--agent-endpoint` does: an `http://localhost` URL, an `https://`
URL, or an HTTP-agent spec file in the workspace, of the same kind as the agent.

```bash
experiments run --local --dataset cases.jsonl \
  --agent-endpoint http://localhost:8080/invoke \
  --control-endpoint http://localhost:8081/invoke \
  --evaluator evals/correctness.py:Correctness --rule rules/vs-control.json --experiment refund-agent
```

```text
[local] control: running http://localhost:8081/invoke as run sdk-3f2a…-control
[local] control: 3/3 cases done
[local] target: running http://localhost:8080/invoke as run sdk-3f2a…
[local] target: 3/3 cases done
[local] control: run sdk-3f2a…-control COMPLETED, pass rate 100%
FAILED: pass rate 67% vs control 100% (change -33.3 pp, required at least +0.0 pp) (local)
```

- The control agent is checked before anything is written, as the agent is: it must be listening,
  and its spec valid and in the workspace.
- The run is created first, with `control` `{"target": ...}` (the control agent, as the run's
  `target` records an agent) and `controlRunId` `<runId>-control`. Then the control agent runs
  every case, with the run's evaluators, rule, concurrency and timeouts, as that run; then your
  agent runs them. The two run one after the other, not case by case.
- The control's run has `role` `CONTROL` and `targetRunId`, and its summary, metrics and cases as
  any run. It keeps the run's rule but never has a verdict or checks. Every other run has `role`
  `TARGET` (a `run.json` without one is a `TARGET` run).
- The run's verdict is against the control's run, as with `--control <runId>`. When the
  control's run didn't finish (it was stopped with `experiments stop --local`, say), your agent
  still runs, and the verdict is `DID_NOT_FINISH` (`CONTROL_DID_NOT_FINISH`). Ctrl-C while the control runs stops both runs (`DID_NOT_FINISH`,
  `STOPPED`) without calling your agent.
- With AgentCore evaluators each agent's turns have their own sessions and trace ids, so each
  run is scored with its own agent's spans, though both export to `.omni/traces.jsonl`.
- `--junit` and the exit code are the run's, not the control's.
- `delete-run --local` of the run deletes its control's run too; the control's run can't be
  deleted on its own (`RUN_REFERENCED`), as on the service.

The service runs a live control for hosted runs only; without `--local`, `run --control-endpoint`
is refused (`CONTROL_TARGET_UNSUPPORTED`, exit 3). For an agent deployed to AgentCore Runtime, use
`experiments start --control-endpoint <endpoint ARN>`: the service runs both endpoints
([Hosted runs](hosted-runs.md#comparing-with-a-control)).

## In CI

```bash
mkdir -p .omni
experiments run --local --dataset cases.jsonl --agent-endpoint http://localhost:8080 \
  --evaluator evals/correctness.py:Correctness --rule rules/pr.json \
  --experiment refund-agent --control latest-passed --junit reports/experiments.xml
```

`--junit` writes one test case per dataset case; a case that didn't pass is a failure. Keep
`.omni/experiments/` as a build artifact if you want the runs, and to use `--control` across jobs.

## Reading runs

`experiments list --local`, `get --local`, `delete-run --local` and `delete --local` work on the
runs in `.omni`, as they do on the service's. `start` and `wait` are hosted runs: they need the
service.

## What is in `.omni`

```text
.omni/experiments/<experimentId>/experiment.json
.omni/experiments/<experimentId>/runs/<runId>/run.json
.omni/experiments/<experimentId>/runs/<runId>/cases.jsonl
```

- `experiment.json` and `run.json` have the API's fields (`GetExperiment`, `GetExperimentRun`),
  plus `schemaVersion` (1). A run's `source` is `LOCAL`, and its `local` member holds what only
  local mode knows: the workspace root, the process id, the git commit, and the dataset's, rule's
  and evaluators' paths and hashes.
- `cases.jsonl` has one line per reported case: the API's `ExperimentCaseResult`, with its
  `status`, `attempt`, `revision` and each evaluator's `passed`. The last line for a `caseId` is
  the current one. Lines are added as each case ends, so a run can be watched while it runs.
- `run.json` is written when the run starts (`status` `RUNNING`), after each case and when it
  ends. Both JSON files are replaced whole, never half-written. A `RUNNING` run whose process
  (`local.pid`) has exited was interrupted.

`.omni` holds your agent's inputs and outputs as they are. The CloudWatch Omni VS Code extension adds it to `.gitignore`;
keep it out of version control.

## The verdict

The verdict, the checks and the summary are computed by `omni_experiments.verdict`, a port of the
service's rules ([How the verdict is decided](rules.md#how-the-verdict-is-decided)). They are pinned
to the service's behavior by the golden cases in `tests/golden/verdict`, which come from the
service's own tests. Every verdict local mode prints ends in `(local)`.
