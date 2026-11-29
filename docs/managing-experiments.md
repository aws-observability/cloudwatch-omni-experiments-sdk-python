# Managing experiments

| Command | What it does |
|---|---|
| `experiments get <experiment>` | Shows the experiment: target, execution role, latest run |
| `experiments get <experiment> <runId>` | Shows a run: verdict, its target and version, its dataset, its evaluators, counts, per-evaluator scores, the rule's checks, and for a hosted run its AgentCore progress |
| `experiments list [--service-name S] [--limit N]` | Lists your experiments, newest first |
| `experiments list <experimentId> [--limit N]` | Lists that experiment's runs, newest first, with each run's target version and dataset (`<id>@<version>`) |
| `experiments stop <experimentId> <runId> [--detail "..."]` | Stops a run. A hosted run goes through `STOPPING` first |
| `experiments stop --experiment NAME --run-id ID` | The same, by experiment name |
| `experiments delete <experimentId> [--yes]` | Deletes the experiment and its runs. The records in your results log group are kept |
| `experiments delete-run <experimentId> <runId> [--yes]` | Deletes one ended run with its stored results and cases. The records in your results log group are kept |
| `experiments update <experiment> [--name N] [--description D] [--execution-role-arn R --results-log-group G [--trace-log-group T]...] [--collect-trace-stats \| --no-collect-trace-stats]` | Changes the experiment's name, description or configuration, and shows the result |

- `get`, `start` and `stop` take an experiment id or name. Add `--service-name` to narrow a name.
  An unknown or ambiguous name is an error that lists the matching ids.
- `delete` takes an id only, because it can't be undone. It asks first unless you pass `--yes`
  (without a terminal, `--yes` is required). It is refused while a run is `RUNNING` or `STOPPING`.
  Deleting an experiment that doesn't exist succeeds.
- `delete-run` takes ids only, and asks first unless you pass `--yes`, like `delete`. It is
  refused while the run is `RUNNING` or `STOPPING` (stop it first). A run that doesn't exist, or
  was already deleted, succeeds ("nothing to delete", exit 0); an experiment that doesn't exist
  is an error. A very large run may need the command repeated: the error says
  `DELETE_IN_PROGRESS`, and running it again continues. A deleted run's id is never reused.
  With `--output json` it prints `{"deleted": true|false, "experiment_id", "run_id"}`.
- `update` takes an experiment id or name (add `--service-name` to narrow a name) and needs at
  least one of `--name`, `--description` and the configuration flags. What you leave out is
  unchanged, and `--description ""` clears the description. The configuration is **replaced in
  full**, not merged: pass `--execution-role-arn` and `--results-log-group` together, and
  `--trace-log-group` (repeat it for several) for the trace log groups you want. **Leaving out
  `--trace-log-group` clears them.** The role must be in your account and assumable by the
  service, and the results log group must be under `/aws/cloudwatch/` and in the
  Standard log class. If the group doesn't exist, the service creates it with the role. You need
  `iam:PassRole` on a new execution role ([Permissions](permissions.md)). Changing the
  configuration while a run is `RUNNING` or `STOPPING` is refused (`EXPERIMENT_HAS_ACTIVE_RUNS`);
  list the runs with `experiments list <experimentId>` and stop them. A rename or a new
  description is allowed at any time.
  `--collect-trace-stats` turns trace stats on for the experiment's next runs, and
  `--no-collect-trace-stats` turns them off. Alone, either keeps the rest of the configuration as it
  is. With the configuration flags, it applies to the new configuration; left out, a configuration
  change keeps the experiment's setting. Turning them on checks the execution role
  ([Trace stats](permissions.md#trace-stats)). Runs that already ended don't get them.
  From Python: `omni_experiments.manage.update_experiment(api, experiment, ...)` and
  `manage.delete_run(api, experiment_id, run_id)`.
- Every command takes `--output json`. It prints the API's own shapes: an experiment's `target`
  (`serviceName`, `environment`, `definition`), a run's `target` and `evaluators`, and each check's
  `metric` and `bound` (see [Rules](rules.md#checks)). An experiment has no `evaluators` and no
  dataset: each run declares its own, so runs of one experiment may test different datasets. An
  experiment's `experimentType` is `DATASET`, and its `experimentConfig.dataset` holds its
  `executionRoleArn`, `resultsLogGroup` and `traceLogGroups`. A run's `dataset` has its `source`,
  `id` or `name`, `version` and `caseCount`; a run in `list` has `datasetSource`, `datasetId`,
  `datasetName` and `datasetVersion`.

A run shown by `get`:

```text
PASSED: all checks passed
status COMPLETED  source HOSTED
target agentCoreRuntime arn:aws:bedrock-agentcore:us-east-1:<account>:runtime/<id>/runtime-endpoint/DEFAULT version 3
dataset AGENTCORE <datasetId>, 20 cases, version 2
evaluators Builtin.Correctness (NUMERIC)
started 2026-11-05T10:00:00+00:00  completed 2026-11-05T10:06:12+00:00
cases: 20 total, 19 passed, 1 failed
pass rate 95%
  Builtin.Correctness: avg 0.91, min 0.40, max 1.00, 20 scored
checks:
  pass notScoredRate 0% (max 5%)
  pass passRate 95% (min 95%)
  pass evaluatorAverage(Builtin.Correctness) 0.910 (min 0.850)
```

## Checking your setup

`experiments check` is read-only. Nothing is created and the agent is not called.

```bash
experiments check --agent-endpoint <runtime ARN> --service-name <service.name> \
  --dataset agentcore:<datasetId>@<version>
```

| Check | Runs when | Looks at |
|---|---|---|
| `credentials` | Always | `sts:GetCallerIdentity` |
| `Experiments API` | Always | `ListExperiments`: the endpoint, the model, access to the API |
| `agent` | `--agent-endpoint` is a Runtime ARN | `GetAgentRuntime`: the runtime is `READY` |
| `dataset` | `--dataset` | `GetDataset`, of the pinned version if there is one; a local file is loaded |
| `spans` | `--service-name` or a Runtime ARN | Sessions per `service.name` in `aws/spans` over the last 7 days |

The `spans` check suggests the right `--service-name` when the one given has no spans, and shows
how many sessions a hosted run would score. It exits `0` when ready and `3` when a line says
`FAIL`. `--output json` prints the checks as JSON.

## API flags

Every command takes the same flags for reaching the API. Each has an environment variable, so you
can set it once:

| Flag | Environment variable | Default |
|---|---|---|
| `--endpoint-url` | `OMNI_EXPERIMENTS_ENDPOINT_URL` | `https://cloudwatch-omni.<region>.api.aws` |
| `--region` | `OMNI_EXPERIMENTS_REGION` | `us-east-1` unless `--endpoint-url` is given. `AWS_REGION` is not used |
| `--profile` | `AWS_PROFILE` | The default credential chain. Applies to the AgentCore calls too |
| `--api-model-dir` | `OMNI_EXPERIMENTS_MODEL_DIR` | botocore's model |
| `--api-service` | | `cloudwatchomni` |

A flag on the command line wins over its environment variable.

## The API model

The CloudWatch Omni model, with the Experiments operations, comes with botocore 1.44.14 and newer,
which pip installs with the package, so you don't need to do anything. If botocore is older, the
CLI says so: upgrade it with `pip install -U botocore`.

To use another model (say, a newer one botocore doesn't ship yet), point `--api-model-dir` at a
directory laid out for botocore: `<dir>/cloudwatchomni/<version>/service-2.json`. It is read
before botocore's own models.

The client (`omni_experiments.client`) uses service `cloudwatchomni`, signing name `cloudwatch`
and protocol `smithy-rpc-v2-cbor`. The CLI always talks to the real API; there is no dry-run mode.
