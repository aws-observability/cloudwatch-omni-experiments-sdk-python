# Trace stats

With trace stats on, the service reads the agent's spans for each run's cases after the run ends,
and stores statistics on the run:

- the models and tools the agent used, and how many distinct system prompts it had;
- per case: model calls, tool calls, input and output tokens, and turn latency (mean, p50, p90);
- the share of cases with a failure.

Compare two runs' trace stats to see what changed between them, for example a new model or a
tool that stopped being called. Trace stats are informational: they never change a run's verdict
and aren't used for access control.

## Turning them on

Trace stats are a setting of the experiment, and apply to runs that end while it's on.

```bash
experiments run   --experiment my-exp ... --collect-trace-stats         # creates the experiment with them on
experiments start --experiment my-exp ... --collect-trace-stats --wait  # the same, for a hosted run
experiments update <experiment> --collect-trace-stats                   # an existing experiment
experiments update <experiment> --no-collect-trace-stats                # off again
```

From Python, pass `collect_trace_stats=True` to `run_experiment` or `start_run`.

- **The execution role** reads the spans, so it needs the two statements in
  [Permissions](permissions.md#trace-stats). The service checks the role when trace stats are
  turned on, and refuses with `TRACE_STATS_ACCESS_DENIED` if the role can't read the telemetry.
- **An existing experiment** must already have trace stats on for `run` or `start` with
  `--collect-trace-stats`. Otherwise they exit 3 before anything runs, naming the `update` command
  to run. Leaving the flag out on an experiment that has them on is fine; its runs still get them.
- **`update --collect-trace-stats` on its own** keeps the rest of the configuration. A
  configuration change without the flag keeps the experiment's setting.
- **Runs that ended before trace stats were turned on** don't get them.
- **For a run reported with `experiments run`,** only spans that carry the experiment's
  `--service-name` and `--environment` count. Give `--environment` exactly as the agent's spans
  have it in `deployment.environment.name`: for an AgentCore agent instrumented with ADOT, usually
  `bedrock-agentcore:default`, not a label such as `prod`. The environment is fixed when the
  experiment is created, so for another one use another experiment (`--experiment NAME`). Spans
  without an environment don't match, so such an agent's reported runs end `SPANS_NOT_FOUND`.
  Hosted runs (`start`) read the agent's spans by service name only.
- **Traces from more than 7 days before the run** aren't read: their cases count as having no
  spans, so a run of only such traces ends `SPANS_NOT_FOUND`, and a mix ends `AVAILABLE` with
  partial coverage.

## Reading them

```bash
experiments get <experiment> <runId>
```

`run --collect-trace-stats` and `start --wait` end before the trace stats exist, so they print
`trace stats: collected after the run ends, usually within a few minutes; see them with:
experiments get <experiment> <runId>`. The run's output from `get` ends with its trace stats:

```text
trace stats AVAILABLE: 16 of 16 cases had spans
  models: us.anthropic.claude-sonnet-4-6 (16)
  tools: search_catalog (14), get_price (9), and 1 more
  prompts: 1 distinct
  model calls: mean 3.2, p50 3, p90 5 (per case)
  tool calls: mean 1.6, p50 2, p90 3 (per case)
  input tokens: mean 4,210, p50 4,100, p90 5,300 (per case)
  output tokens: mean 380, p50 350, p90 520 (per case)
  turn latency: mean 6.40 s, p50 5.90 s, p90 9.10 s (per case)
  cases with a failure: 6%
```

- **The first line** is the coverage: how many of the cases read had the agent's spans. `(partial:
  the rest had none)` means some cases had no spans; every number below is over the cases that
  did. `a sample of the run's cases` means the run had more than 1,000 traced cases, and 1,000 of
  them were read.
- **Models, tools:** the most common values, with the number of cases each appeared in. `and N
  more` counts the values not listed.
- **Prompts:** the number of distinct system prompts. The spans carry hashes of the prompts, not
  their text, so only the count is shown. It appears only when the agent's instrumentation records
  system prompts.
- **Per-case metrics:** each case's value (over all its turns; latency is the mean per turn), then
  the mean, p50 and p90 across cases.
- **Cases with a failure:** the share of cases where a turn failed.

`experiments get <experiment>` shows `trace stats on` when the experiment has them on.

### States

| Line | Meaning |
|---|---|
| `trace stats PENDING: collected after the run ends, usually within a few minutes` | The service is reading the spans. Usually a minute or two, up to about 15 minutes while the spans are still arriving. Run `get` again |
| `trace stats AVAILABLE: ...` | Done, as above |
| `trace stats UNAVAILABLE (NO_TRACES)` | No case of the run had a traced turn |
| `trace stats UNAVAILABLE (SPANS_NOT_FOUND)` | None of the agent's spans were found for the cases read. Check that the agent sends its spans to CloudWatch; that the experiment's `--service-name` and, for a reported run, `--environment` are exactly what the spans carry (see [Turning them on](#turning-them-on)); and that the traces are from no more than 7 days before the run. `get` prints these causes under the line |
| `trace stats UNAVAILABLE (ACCESS_DENIED)` | The execution role was denied a telemetry query; see [Permissions](permissions.md#trace-stats). The run itself is unaffected |
| `trace stats UNAVAILABLE (SCAN_LIMIT)` | Reading the spans would scan more than the run's budget |
| `trace stats UNAVAILABLE (QUERY_FAILED)` | The telemetry queries kept failing |
| `trace stats UNAVAILABLE (INTERNAL_ERROR)` | The service couldn't compute them |

A run with no trace stats line ended before trace stats were turned on, or belongs to an
experiment without them.

## As JSON

```bash
experiments get <experiment> <runId> --output json
```

The run's `traceStats` member, as the service returns it:

| Field | |
|---|---|
| `status`, `statusReason` | The state and, for `UNAVAILABLE`, why |
| `casesRead`, `casesWithSpans`, `sampled` | The coverage |
| `attributes[]` | `name` (`MODEL`, `TOOL_NAME`, `SYSTEM_INSTRUCTIONS`), `version`, `distinct`, `valuesHash`, and `values[]` (up to 10, each `value` and `cases`) |
| `metrics[]` | `name` (`MODEL_CALLS`, `TOOL_CALLS`, `INPUT_TOKENS`, `OUTPUT_TOKENS`, `TURN_LATENCY_MS`, `FAILED`), `version`, `count`, `mean`, `p50`, `p90` |
| `computedAt` | When they were computed |

- **Comparing runs:** two runs used the same set of values for an attribute when their
  `valuesHash` is equal, even if `values` lists only the top 10. Compare an attribute or metric only
  between runs where its `version` is the same.
- **`experiments list <experimentId> --output json`** gives each run's `traceStats` with its
  `status` and `computedAt` only; `get` has the rest.

## From Python

```python
from omni_experiments import ClientSettings, create_client

api = create_client(ClientSettings(region="us-east-1"))  # the CLI's default region
run = api.get_experiment_run(experimentId=experiment_id, runId=run_id)["run"]
stats = run.get("traceStats")  # None for a run without trace stats
if stats and stats["status"] == "AVAILABLE":
    by_name = {m["name"]: m for m in stats.get("metrics", [])}
    print(by_name["MODEL_CALLS"]["mean"])
```
