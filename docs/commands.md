# Command reference

Every `experiments` command, with what it does, the flags you'll use, and an example with the
output it prints. The examples use account `111122223333`, the AgentCore agent `support_agent`
and the AgentCore dataset `smoke`; swap in your own (the [AgentCore commands](#agentcore-commands)
find them).

`pip install` also adds the same command as `omni-experiments`, for when another tool already
uses the name `experiments`.

- [Install](#install)
- [Options every command takes](#options-every-command-takes)
- Find what a run needs: [`agentcore-runtimes`](#experiments-agentcore-runtimes),
  [`agentcore-datasets`](#experiments-agentcore-datasets),
  [`agentcore-evaluators`](#experiments-agentcore-evaluators), [`check`](#experiments-check)
- Run: [`run`](#experiments-run), [`start`](#experiments-start), [`wait`](#experiments-wait),
  [`stop`](#experiments-stop)
- Look and change: [`get`](#experiments-get), [`list`](#experiments-list),
  [`update`](#experiments-update), [`delete-run`](#experiments-delete-run),
  [`delete`](#experiments-delete)

## Install

```bash
git clone https://github.com/aws-observability/cloudwatch-omni-experiments-sdk-python.git
cloudwatch-omni-experiments-sdk-python/install   # puts `experiments` in ~/.local/bin
experiments --version
```

No build step. It needs Python 3.10 or newer on the machine; see
[GETTING-STARTED.md](../GETTING-STARTED.md#setup) for getting one, updating and uninstalling.

## Options every command takes

| Option | Default | |
|---|---|---|
| `--profile P` | The default credential chain | The AWS profile to call as. Or `export AWS_PROFILE=P` |
| `--endpoint-url URL` | `https://cloudwatch-omni.<region>.api.aws` | The Experiments API endpoint. Or `OMNI_EXPERIMENTS_ENDPOINT_URL`. Not on the AgentCore commands |
| `--region R` | `us-east-1` | Or `OMNI_EXPERIMENTS_REGION`. The AgentCore commands fall back to your profile's region |
| `--output text\|json` | `text` | `json` prints what the service returned, for scripts |

Credentials come from the usual AWS chain. `UnrecognizedClientException: The security token
included in the request is invalid` means the command used stale credentials: pass the profile you
refreshed (`--profile`), and check that no old `AWS_ACCESS_KEY_ID` / `AWS_SESSION_TOKEN` is set in
your shell, since those win over a profile.

Exit codes: `0` passed (or no rule), `1` failed, `2` did not finish, `3` usage or setup error,
`130` interrupted. A CI job can gate on them. Ctrl-C during `run` stops the run (exit `2`, or `3` if
no run was created yet) and during `wait` or `start --wait` stops waiting (exit `2`; the run carries
on); a second Ctrl-C exits `130` at once. Ctrl-C during any other command exits `130`.

The command comes first and, for the AgentCore commands, the verb (`list`, `get`) second:
`experiments agentcore-runtimes list`, not `experiments list agentcore-runtimes`.

---

## AgentCore commands

Read-only. They call AgentCore's control plane with your credentials, so you can find the ids a
run takes without the AWS CLI or the console. `get` takes an id, an ARN, or a name when only one
resource has it. See [AgentCore resources](agentcore-resources.md) for the permissions they need.

### `experiments agentcore-runtimes`

Your AgentCore agent runtimes, and the flags a run takes to call one.

```bash
experiments agentcore-runtimes list [--limit N]
experiments agentcore-runtimes get <runtime id, ARN or name>
```

```text
$ experiments agentcore-runtimes list --limit 2
support_agent-AbCdE12345                     support_agent                        READY          v7     2026-11-10T04:09:19+00:00
billing_agent-FgHiJ67890                     billing_agent                        READY          v3     2026-11-10T04:37:58+00:00

$ experiments agentcore-runtimes get support_agent
support_agent  (support_agent-AbCdE12345)
arn arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/support_agent-AbCdE12345
status READY  version 7  updated 2026-11-10T04:09:19+00:00
role arn:aws:iam::111122223333:role/support-agent-runtime
endpoints:
  DEFAULT              READY          live version 7
for experiments:
  --agent-endpoint arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/support_agent-AbCdE12345
  --service-name support_agent.DEFAULT   (usually; `experiments check` confirms it)
```

Copy the `for experiments:` lines into `run`, `start` or `check`. A runtime with more endpoints
also shows `--agent-qualifier <endpoint>` for each.

### `experiments agentcore-datasets`

Your AgentCore datasets, their published versions, and their examples.

```bash
experiments agentcore-datasets list [--limit N]
experiments agentcore-datasets get <dataset id, ARN or name> [--version V] [--examples [N]]
```

```text
$ experiments agentcore-datasets list --limit 2
smoke-AbCdE12345                             smoke                                ACTIVE         3 examples  2026-10-29T06:00:00+00:00
regressions-FgHiJ67890                       regressions                          ACTIVE        60 examples  2026-11-07T05:18:12+00:00

$ experiments agentcore-datasets get smoke --examples 2
smoke  (smoke-AbCdE12345)
arn arn:aws:bedrock-agentcore:us-east-1:111122223333:dataset/smoke-AbCdE12345
status ACTIVE  schema -  3 examples in the draft
versions:
  1            3 examples  created 2026-10-29T06:00:00+00:00
for experiments:
  --dataset agentcore:smoke-AbCdE12345@1
examples (2 shown):
  {"scenario_id": "math-mult", "turns": [{"input": "What is 12 times 7? Answer briefly.", "expected_response": "84"}]}
  {"scenario_id": "capital-fr", "assertions": ["The answer names Paris as the capital of France."], "turns": [{"input": "What is the capital of France? Answer in one word.", "expected_response": "Paris"}]}
```

- `--version V` shows a published version instead of the draft. `--examples` alone shows 10.
- The `--dataset` line names the newest published version. A hosted run (`start`) needs a
  published version; a dataset with none says to publish one. `run` also takes the draft.
- The dataset's download link is never printed, so the output is safe in a CI log.

### `experiments agentcore-evaluators`

The evaluators you can score with: AgentCore's built-in ones and your own.

```bash
experiments agentcore-evaluators list [--type Builtin|Custom] [--limit N]
experiments agentcore-evaluators get <evaluator id, ARN or name>
```

```text
$ experiments agentcore-evaluators list --type builtin --limit 3
Builtin.Correctness                          Builtin  TRACE    ACTIVE   Response Quality Metric. Evaluates whether the information in the agent's response is factually accurate
Builtin.Faithfulness                         Builtin  TRACE    ACTIVE   Response Quality Metric. Evaluates whether information in the response is supported by provided context/sources
Builtin.Helpfulness                          Builtin  TRACE    ACTIVE   Response Quality Metric. Evaluates from user's perspective how useful and valuable the agent's response is

$ experiments agentcore-evaluators get Builtin.Helpfulness
Builtin.Helpfulness  (Builtin.Helpfulness)
arn arn:aws:bedrock-agentcore:::evaluator/Builtin.Helpfulness
type Builtin  level TRACE  status ACTIVE  provider AWS
description Response Quality Metric. Evaluates from user's perspective how useful and valuable the agent's response is
config:
  {
    "llmAsAJudge": {
      "ratingScale": { ... }
    }
  }
for experiments:
  --evaluators Builtin.Helpfulness   or in a rule: {"evaluatorId": "Builtin.Helpfulness"}
```

`level` is what the evaluator scores: `TRACE` (each turn), `SESSION` (the whole conversation) or
`TOOL_CALL`.

---

## `experiments check`

Checks that a run has what it needs: credentials, the Experiments API, the agent, the dataset,
whether you can score (a client-side run scores with your credentials), and the `service.name`
on the agent's spans. Read-only; the agent isn't called and nothing is scored.

```bash
experiments check [--agent-endpoint E] [--dataset D] [--service-name S] [--evaluators IDS]
```

```text
$ experiments check \
    --agent-endpoint arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/support_agent-AbCdE12345 \
    --dataset agentcore:smoke-AbCdE12345@1 --service-name support_agent.DEFAULT
ok    credentials                  arn:aws:sts::111122223333:assumed-role/Dev/you
ok    Experiments API              https://cloudwatch-omni.us-east-1.api.aws answered
ok    agent                        support_agent-AbCdE12345 is READY
ok    dataset                      smoke, version 1
ok    scoring Builtin.Helpfulness  bedrock-agentcore:GetEvaluator and Evaluate are allowed
ok    spans                        support_agent.DEFAULT: 1687 sessions in aws/spans in the last 7 days. A hosted run scores every session in its trace log groups, so expect about that many
ready

next, with your rule file:

  experiments run \
  --dataset agentcore:smoke-AbCdE12345@1 \
  --agent-endpoint arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/support_agent-AbCdE12345 \
  --service-name support_agent.DEFAULT --environment <environment> \
  --rule <rule.json> \
  --execution-role-arn <role-arn>
```

Exit `0` when ready, `3` when a line says `FAIL`; the line says what to fix (a missing permission
is named). Leave out `--service-name` and the `spans` line suggests the names it found. The
`scoring` lines check `bedrock-agentcore:GetEvaluator` and `Evaluate` for each of `--evaluators`
(comma-separated), or for `Builtin.Helpfulness` when only `--agent-endpoint` is given (pass
`--evaluators` if your policy grants scoring only for particular evaluators); a hosted run scores as
its execution role and doesn't need them (see
[Permissions](permissions.md#client-side-runs)). With no flags it checks only credentials and the
API.

With `--local` (or `OMNI_EXPERIMENTS_MODE=local`) it checks a local run instead, from the workspace
root: the agent listening, the dataset file, and the agent's spans in `.omni/traces.jsonl` rather
than in `aws/spans`. Credentials and scoring are checked only for AgentCore evaluators. See
[Local mode](local-mode.md#checking-first).

## `experiments run`

A client-side run: this process calls your agent once per turn of each case, AgentCore scores the
agent's spans, and the run is reported to the Experiments API, which gives the verdict. The exit
code is the verdict. See [Client-side runs](client-side-runs.md).

```bash
# --dataset can also be cases.jsonl or cases.csv; --evaluators id1,id2 can replace --rule.
# The role is needed to create the experiment.
experiments run \
  --dataset agentcore:<datasetId>@<version> \
  --agent-endpoint <runtime ARN | https URL | spec.json> \
  --service-name <service.name> --environment <env> \
  --rule rule.json \
  [--experiment NAME] [--execution-role-arn ARN]
```

| Flag | |
|---|---|
| `--dataset` | An AgentCore dataset, or a local `.jsonl` / `.csv` file ([Datasets](datasets.md)) |
| `--agent-endpoint` | A runtime ARN, an `https://` URL, or an HTTP agent spec file ([Agents](agents.md)) |
| `--service-name`, `--environment` | The agent's `service.name` and a label for where it runs (`staging`, `prod`); they key the experiment. With `--collect-trace-stats`, `--environment` must be the spans' `deployment.environment.name` (see [Trace stats](trace-stats.md#turning-them-on)) |
| `--rule` | What passes ([Rules](rules.md)). `--evaluators` adds evaluators beside the rule's |
| `--experiment` | The experiment to add the run to, created if it doesn't exist. Default: `<service>-<environment>-<hash>`, one experiment per agent and dataset; name it to keep runs of different datasets together |
| `--execution-role-arn` | The role the service assumes for the experiment ([Permissions](permissions.md#with-an-execution-role)). Required when the run creates the experiment |
| `--collect-trace-stats` | Create the experiment with [trace stats](trace-stats.md) on. An existing experiment must already have them on |
| `--control latest-passed\|<runId>` | Compare with an earlier run; rules can gate on it |
| `--control-endpoint` | With `--local`, instead of `--control`: run a second agent over the same dataset as the control, and compare with it ([Local mode](local-mode.md#with-a-control-agent)). For a deployed AgentCore Runtime, use `experiments start --control-endpoint` ([Hosted runs](hosted-runs.md#comparing-with-a-control)) |
| `--concurrency`, `--turn-timeout-seconds`, `--evaluation-delay` | Tuning; see [Client-side runs](client-side-runs.md#options) |

```text
$ experiments run \
    --dataset agentcore:smoke-AbCdE12345@1 \
    --agent-endpoint arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/support_agent-AbCdE12345 \
    --service-name support_agent.DEFAULT --environment prod \
    --experiment support-agent-pr \
    --execution-role-arn arn:aws:iam::111122223333:role/experiments-role \
    --rule examples/rules/pr.json
[agentcore] running the cases through AgentCore; their spans are scored with AgentCore Evaluate 180s after the last turn
[agentcore] calling the agent: 4/4 turns answered
[agentcore] 4/4 turns answered; waiting for the agent's spans to reach CloudWatch (2:57 left)
[agentcore] collecting the spans and scoring them with AgentCore Evaluate
FAILED: pass rate 67% (required 90%)
experiment exp-0123ABCDEFGHJKMNPQRSTVWXYZ  run sdk-0123456789abcdef
cases to look at:
  - two-turn-recipe: FAILED
$ echo $?
1
```

With an HTTP agent and a local file, nothing else changes:

```bash
experiments run --dataset cases.jsonl --agent-endpoint examples/agents/bearer-token.json \
  --service-name my-agent --environment ci --rule rule.json
```

## `experiments start`

A hosted run: the service runs an AgentCore dataset against an AgentCore Runtime agent on
AgentCore BatchEvaluate. Nothing here calls the agent. See [Hosted runs](hosted-runs.md).

```bash
experiments start --experiment <id or name> \
  --agent-endpoint <runtime or runtime-endpoint ARN> \
  --dataset agentcore:<datasetId>@<version> \
  --rule rule.json [--wait]
```

- `--wait` waits for the verdict and exits on it, like `run`. Without it, `start` returns once
  the run is `RUNNING`; follow it with `experiments wait`.
- To create the experiment as it starts, add `--service-name`, `--environment`,
  `--trace-log-group` (1 to 5; `aws/spans` and the agent's event log group) and
  `--execution-role-arn`. Add `--collect-trace-stats` to create it with
  [trace stats](trace-stats.md) on.
- A hosted run scores every session in the trace log groups, not only the dataset's.
  `experiments check` says how many there are.
- `--control latest-passed|<runId>` compares the run with an earlier run of the experiment on the
  same dataset; `--control-endpoint <endpoint ARN>` (instead) has the service run another endpoint
  of the agent's runtime alongside it as a live control. A rule that gates on the control needs
  one of them. See [Hosted runs](hosted-runs.md#comparing-with-a-control).

```text
$ experiments start --experiment support-agent-pr \
    --agent-endpoint arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/support_agent-AbCdE12345 \
    --dataset agentcore:smoke-AbCdE12345@1 --rule examples/rules/pr.json
[hosted run] started run-0789ABCDEFGHJKMNPQRSTVWXYZ in experiment exp-0123ABCDEFGHJKMNPQRSTVWXYZ
started run run-0789ABCDEFGHJKMNPQRSTVWXYZ in experiment exp-0123ABCDEFGHJKMNPQRSTVWXYZ (RUNNING)
wait for it:  experiments wait exp-0123ABCDEFGHJKMNPQRSTVWXYZ run-0789ABCDEFGHJKMNPQRSTVWXYZ
stop it:      experiments stop exp-0123ABCDEFGHJKMNPQRSTVWXYZ run-0789ABCDEFGHJKMNPQRSTVWXYZ
```

The `[hosted run]` line goes to stderr; the rest to stdout.

## `experiments wait`

Waits for a run to end and exits on its verdict. Use it after `start`, or in another CI step.

```bash
experiments wait <experimentId> <runId> [--poll-seconds 15] [--timeout-seconds S]
```

```text
$ experiments wait exp-0123ABCDEFGHJKMNPQRSTVWXYZ run-0789ABCDEFGHJKMNPQRSTVWXYZ
[hosted run run-0789ABCDEFGHJKMNPQRSTVWXYZ] RUNNING: 12/45 sessions done, 8 in progress
[hosted run run-0789ABCDEFGHJKMNPQRSTVWXYZ] COMPLETED: 45/45 sessions done, 0 in progress
PASSED: all checks passed
...
```

`--timeout-seconds` stops waiting (exit `2`); the run carries on. A stopped run is exit `2`.

A run started with `--control-endpoint` is waited on as one run: its live control's progress is
shown beside it (`[live control <runId>-control] ...`), then how the control ended, then the run's
verdict against it. `--output json` adds the control's run as `control_run`. Waiting on the
control's run itself shows it unjudged and names the run whose verdict it feeds.

## `experiments stop`

Stops a run. A hosted run goes through `STOPPING` while AgentCore stops, then `STOPPED`.

```bash
experiments stop <experimentId> <runId> [--detail "why"]
experiments stop --experiment <name> --run-id <runId>
```

```text
$ experiments stop exp-0123ABCDEFGHJKMNPQRSTVWXYZ run-0789ABCDEFGHJKMNPQRSTVWXYZ
run run-0789ABCDEFGHJKMNPQRSTVWXYZ is STOPPING
AgentCore has to stop first; follow it with `experiments wait exp-0123ABCDEFGHJKMNPQRSTVWXYZ run-0789ABCDEFGHJKMNPQRSTVWXYZ`
```

## `experiments get`

Shows an experiment, or one of its runs with its verdict, per-evaluator scores and the rule's
checks.

```bash
experiments get <experiment id or name> [runId] [--service-name S]
```

```text
$ experiments get support-agent-pr
support-agent-pr  (exp-0123ABCDEFGHJKMNPQRSTVWXYZ)
target agentCoreRuntime arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/support_agent-AbCdE12345 support_agent.DEFAULT/prod
results log group /aws/cloudwatch/experiments/results
execution role arn:aws:iam::111122223333:role/experiments-role
runs 1  created 2026-11-17T01:27:29+00:00
latest run sdk-0123456789abcdef  COMPLETED      FAILED 67%         REPORTED -            smoke-AbCdE12345@1 2026-11-17T01:30:44+00:00

$ experiments get exp-0123ABCDEFGHJKMNPQRSTVWXYZ sdk-0123456789abcdef
FAILED: pass rate 67% (required 90%)
experiment exp-0123ABCDEFGHJKMNPQRSTVWXYZ  run sdk-0123456789abcdef
status COMPLETED  source REPORTED
target agentCoreRuntime arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/support_agent-AbCdE12345/runtime-endpoint/DEFAULT
dataset AGENTCORE smoke-AbCdE12345, 3 cases, version 1
evaluators Builtin.Helpfulness (NUMERIC)
started 2026-11-17T01:27:29+00:00  completed 2026-11-17T01:30:45+00:00
cases: 3 total, 2 passed, 1 failed
pass rate 67%
  Builtin.Helpfulness: avg 0.61, min 0.17, max 0.83, 3 scored
checks:
  pass notScoredRate 0% (max 5%)
  FAIL passRate 67% (min 90%), decisive
```

A run with a control has a `control run <runId>` line (`(live control)` for one started with
`--control-endpoint`), and for a live control, how its run stands (`live control: run <runId>
COMPLETED, pass rate 100%`). A live control's own run says `live control of run <runId> (no
verdict)`.

For an experiment with [trace stats](trace-stats.md) on, a run's output ends with them (models,
tools, and per-case calls, tokens and latency), or with `trace stats PENDING` for a few minutes
after the run ends. `--output json` gives the run's `traceStats` as the service returns it.

A name that matches several experiments is an error listing their ids; narrow it with
`--service-name`.

## `experiments list`

Lists your experiments, newest first, or the runs of one experiment.

```bash
experiments list [--service-name S] [--limit N]
experiments list <experimentId> [--limit N]
```

```text
$ experiments list --limit 2
exp-0123ABCDEFGHJKMNPQRSTVWXYZ  support-agent-pr             support_agent.DEFAULT/prod               runs 1    latest FAILED
exp-0456ABCDEFGHJKMNPQRSTVWXYZ  billing-nightly              billing_agent.DEFAULT/prod               runs 12   latest PASSED

$ experiments list exp-0123ABCDEFGHJKMNPQRSTVWXYZ
sdk-0123456789abcdef  COMPLETED      FAILED 67%         REPORTED -            smoke-AbCdE12345@1 2026-11-17T01:30:44+00:00
```

`list <experimentId>` takes an id (`exp-...`); `experiments list` shows them.

## `experiments update`

Changes an experiment's name, description or configuration, and shows the result.

```bash
experiments update <experiment> [--name N] [--description D]
experiments update <experiment> --execution-role-arn R --results-log-group G \
  [--trace-log-group T]...
experiments update <experiment> --collect-trace-stats      # or --no-collect-trace-stats
```

```text
$ experiments update support-agent-pr --description "PR gate for support_agent"
support-agent-pr  (exp-0123ABCDEFGHJKMNPQRSTVWXYZ)
...
```

The configuration is **replaced in full**: pass `--execution-role-arn` and `--results-log-group`
together, and every `--trace-log-group` you want kept. Leaving out `--trace-log-group` clears
them. `--description ""` clears the description. `--collect-trace-stats` on its own keeps the rest
of the configuration, and a configuration change without it keeps the experiment's setting; see
[Trace stats](trace-stats.md). See [Managing experiments](managing-experiments.md).

## `experiments delete-run`

Deletes one ended run with its stored results. Ids only; asks first unless `--yes`.

```bash
experiments delete-run <experimentId> <runId> [--yes]
```

```text
$ experiments delete-run exp-0123ABCDEFGHJKMNPQRSTVWXYZ run-0789ABCDEFGHJKMNPQRSTVWXYZ --yes
deleted run run-0789ABCDEFGHJKMNPQRSTVWXYZ of experiment exp-0123ABCDEFGHJKMNPQRSTVWXYZ
```

Refused while the run is `RUNNING` or `STOPPING`: stop it first. The records in your results log
group are kept.

## `experiments delete`

Deletes an experiment and all its runs. An id only, since it can't be undone; asks first unless
`--yes` (required without a terminal).

```bash
experiments delete <experimentId> [--yes]
```

```text
$ experiments delete exp-0123ABCDEFGHJKMNPQRSTVWXYZ --yes
deleted experiment exp-0123ABCDEFGHJKMNPQRSTVWXYZ
```

Refused while a run is `RUNNING` or `STOPPING`. The records in your results log group are kept.

---

## Putting it together

From nothing to a gated run:

```bash
export AWS_PROFILE=<profile>

experiments agentcore-runtimes list                    # find your agent
experiments agentcore-runtimes get support_agent       # copy --agent-endpoint and --service-name
experiments agentcore-datasets get smoke               # copy --dataset
experiments agentcore-evaluators list --type builtin   # pick evaluators for rule.json

experiments check --agent-endpoint <ARN> --dataset agentcore:<id>@<v> --service-name <name>

experiments run --agent-endpoint <ARN> --dataset agentcore:<id>@<v> \
  --service-name <name> --environment prod --rule rule.json \
  --execution-role-arn arn:aws:iam::<account>:role/experiments-role
echo "verdict exit code: $?"

experiments list                                       # see it
experiments get <experiment> <runId>                   # see why
```
