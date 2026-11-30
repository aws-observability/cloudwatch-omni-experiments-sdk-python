# Getting started

This guide takes you from setup to a scored run of your agent in about 15 minutes. For the full
reference, see [README.md](README.md).

## Which command

| | `experiments run` | `experiments start` (hosted) |
|---|---|---|
| Who calls the agent | The SDK, from your machine or CI host | The service |
| Agent | AgentCore Runtime or any HTTPS endpoint | AgentCore Runtime only |
| What gets scored | The dataset's cases | Every session already in the agent's logs |

Start with `run`. It scores only your dataset, so you know what a run will cost.

## Setup

1. **Instrument your agent.** It must send OpenTelemetry/ADOT or OpenInference spans to CloudWatch,
   with `session.id` set. [2. Check your setup](#2-check-your-setup) checks this for you.
2. **Install the CLI.** From PyPI, into a virtualenv or any Python 3.10+ environment:

   ```bash
   pip install omni-experiments
   experiments --version
   ```

   That also installs the Python package (`import omni_experiments`, for the Python API).
   **Update:** `pip install -U omni-experiments`. **Uninstall:** `pip uninstall omni-experiments`.

   Or, without managing an environment, clone the repo and run its installer, as you would
   `aws/install` for the AWS CLI:

   ```bash
   git clone https://github.com/aws-observability/cloudwatch-omni-experiments-sdk-python.git
   cloudwatch-omni-experiments-sdk-python/install
   ```

   The installer puts `experiments` in `~/.local/bin` (and tells you if that isn't on your PATH)
   and gives it its own Python environment in `~/.local/share/omni-experiments`, so nothing goes
   into your system Python and there is no pip or venv step. It needs a Python 3.10 or newer on
   the machine and finds one on PATH or in a mise, uv, pyenv or Homebrew install. Without one,
   get it first: `mise use -g python@3.12`, `brew install python@3.12` on a Mac (which ships
   3.9), or `uv python install 3.12`.

   - **Update (installer):**
     `git -C cloudwatch-omni-experiments-sdk-python pull && cloudwatch-omni-experiments-sdk-python/install`.
     The old install keeps working until the new one is ready.
   - **Uninstall (installer):** `cloudwatch-omni-experiments-sdk-python/install --uninstall`.
   - **Elsewhere:** `--bin-dir DIR` and `--install-dir DIR` (for example
     `sudo cloudwatch-omni-experiments-sdk-python/install --bin-dir /usr/local/bin --install-dir /opt/omni-experiments`
     for every user on a CI host), `--python PATH` to pick the interpreter.
   - **The latest unreleased code:**
     `pip install "omni-experiments @ git+https://github.com/aws-observability/cloudwatch-omni-experiments-sdk-python.git"`.

3. **Set your credentials.** They come from the usual AWS chain, so a profile is enough:

   ```bash
   export AWS_PROFILE=<profile for your account>
   ```

   The API model comes with botocore, which pip installs with the package. You don't need `--endpoint-url` or `--api-model-dir`.

4. **Create an execution role.** Creating an experiment needs an IAM role in your account that the
   service assumes for the experiment. Create it once, with the trust and permissions policies in
   [Permissions](docs/permissions.md#with-an-execution-role), and pass it as
   `--execution-role-arn` to the run that creates the experiment.

## 1. Write a rule

Save this as `rule.json`, or use [examples/rules/pr.json](examples/rules/pr.json). See
[docs/rules.md](docs/rules.md) for every field.

```json
{
  "name": "pr",
  "minPassRate": 0.9,
  "evaluators": [{"evaluatorId": "Builtin.Helpfulness", "minScore": 0.7}]
}
```

## 2. Check your setup

Don't know your runtime ARN or dataset id? `experiments agentcore-runtimes list` and
`experiments agentcore-datasets list` show them, and `get` on one prints the exact
`--agent-endpoint`, `--service-name` and `--dataset` to pass. `experiments agentcore-evaluators
list` shows the evaluators a rule can name. See [AgentCore resources](docs/agentcore-resources.md).

`experiments check` is read-only. It checks your credentials, the API, the agent and the dataset,
and finds the `service.name` your agent's spans carry:

```bash
experiments check \
  --agent-endpoint arn:aws:bedrock-agentcore:us-east-1:<account>:runtime/<runtimeId> \
  --dataset agentcore:<datasetId>@<version>
```

```text
ok    credentials                  arn:aws:sts::<account>:assumed-role/<role>/<you>
ok    Experiments API              https://cloudwatch-omni.us-east-1.api.aws answered
ok    agent                        <runtimeId> is READY
ok    dataset                      <name>, version 1
ok    scoring Builtin.Helpfulness  bedrock-agentcore:GetEvaluator and Evaluate are allowed
note  spans                        --service-name not given; spans in aws/spans in the last 7 days that match the runtime: <runtime>.DEFAULT (45 sessions)
ready

next, with your rule file:

  experiments run \
  --dataset agentcore:<datasetId>@1 \
  --agent-endpoint arn:aws:bedrock-agentcore:us-east-1:<account>:runtime/<runtimeId> \
  --service-name <runtime>.DEFAULT --environment <environment> \
  --rule <rule.json> \
  --execution-role-arn <role-arn>
```

When everything is in place, `check` prints the `run` command for step 3 with your values filled
in; replace `<environment>`, `<rule.json>` and `<role-arn>` with yours. The `spans` line names the agent's `service.name`, which is often the runtime's name plus
`.DEFAULT`, not the runtime's name itself. If a line says `FAIL`, its `->` line says what to do.

## 3. First run

```bash
experiments run \
  --dataset agentcore:<datasetId>@<version> \
  --agent-endpoint arn:aws:bedrock-agentcore:us-east-1:<account>:runtime/<runtimeId> \
  --service-name <service.name> --environment prod \
  --rule rule.json \
  --execution-role-arn arn:aws:iam::<account>:role/experiments-role
```

Paste the command `check` printed, with your rule file and role. A run takes about 4 minutes, mostly a
3-minute wait for the agent's spans to reach CloudWatch. It shows where it is while it waits:

```text
[agentcore] calling the agent: 4/4 turns answered
[agentcore] 4/4 turns answered; waiting for the agent's spans to reach CloudWatch (2:27 left)
[agentcore] collecting the spans and scoring them with AgentCore Evaluate
FAILED: pass rate 67% (required 90%)
experiment exp-...  run sdk-...
cases to look at:
  - two-turn-recipe: FAILED
```

It exits `0` if passed, `1` if failed, `2` if it didn't finish, and `3` on a setup error. To look
closer:

```bash
experiments get <experiment> <runId>      # verdict, case counts, per-evaluator scores
experiments list                          # your experiments
experiments update <experiment> --name N  # rename (or change the description or configuration)
experiments delete-run <experimentId> <runId>   # delete an ended run and its results
```

For an agent behind HTTPS, see [HTTP agent](docs/examples/http-agent.md). To compare two versions
of your agent, see [A/B comparison](docs/examples/ab-comparison.md).

## 4. Hosted runs

```bash
experiments start --experiment my-agent-release \
  --agent-endpoint <runtime ARN> --dataset agentcore:<datasetId>@<version> \
  --service-name <service.name> --environment prod \
  --trace-log-group aws/spans \
  --trace-log-group /aws/bedrock-agentcore/runtimes/<runtimeId>-DEFAULT \
  --execution-role-arn arn:aws:iam::<account>:role/experiments-role \
  --rule rule.json --wait
```

Every `start` names its dataset and a published version of it
(`--dataset agentcore:<datasetId>@<version>`; without a version it is exit 3), so later runs of the
same experiment can test another dataset or version. A hosted
run scores every session in the trace log groups, not just your dataset. The `spans` line
of `experiments check --service-name <service.name>` shows how many that is. See
[Hosted runs](docs/hosted-runs.md) before your first one.

## Troubleshooting

| You see | Cause | Fix |
|---|---|---|
| `install: needs Python 3.10 or newer` | Only an older Python on the machine | `mise use -g python@3.12`, `brew install python@3.12` (Mac) or `uv python install 3.12`, then run `install` again |
| `experiments: command not found` after installing | `~/.local/bin` isn't on your PATH | Add `export PATH="$HOME/.local/bin:$PATH"` to `~/.zshrc` or `~/.bashrc` |
| `credentials` fails in `check` | Expired or missing credentials | Refresh them, or pass `--profile` |
| Every case `SPANS_MISSING` | The agent isn't instrumented, or its spans lack `session.id` | `experiments check` shows what spans exist |
| `spans` fails in `check` with "use one of" | Wrong `--service-name` | Use the name it suggests |
| `NOT_SCORED (SCORING_THROTTLED)` | AgentCore throttled the scoring | Run again, or lower `--concurrency` |
| Cases `TIMED_OUT` | A turn took longer than the limit (300 s for Runtime, 60 s for HTTP) | Raise `--turn-timeout-seconds` |
| `AccessDeniedException` | A missing permission | The `hint:` line names it; see [docs/permissions.md](docs/permissions.md) |
| Exit 3 on an existing experiment | The agent differs from the experiment's (another dataset is fine) | Use a new `--experiment` name |
| `creating it needs an execution role` | The run creates the experiment, and `--execution-role-arn` is missing | Pass the role from setup step 4 |
| `TARGET_RUNTIME_NOT_FOUND` | The runtime ARN isn't a runtime in your account and Region | Check the ARN, the account and `--region` |

## Setting it up with a coding agent

This guide works as instructions for a coding agent (Claude Code, Kiro, Amazon Q Developer). Tell it:

- Install as in setup step 2.
- Stop and ask you for anything interactive: AWS credentials and installing a newer Python.
- Run `experiments check` before any run, and fix every `FAIL` line first.
- Start with `experiments run`. Ask before a hosted run (`experiments start`): it scores every
  session in the agent's logs, not just the dataset.

## Next

- [Examples](docs/examples/README.md): one worked example per kind of run.
- [Client-side runs](docs/client-side-runs.md): what a run does, step by step, and how scores
  become a verdict.
