# Rules

A rule is the bar a run must clear. Pass it with `--rule`, as a file (JSON, or YAML with the `yaml`
extra) or inline JSON. The SDK sends it with the run, and the service applies it.

The service's rule has two parts:

- **case criteria**: what a case must meet to pass, such as a minimum score on an evaluator;
- **gates**: what the run must meet, such as a minimum pass rate.

A rule file can be written in either of two forms. Both are sent as case criteria and gates.

## The evaluator form

```json
{
  "name": "release",
  "minPassRate": 0.95,
  "maxNotScoredRate": 0.02,
  "evaluators": [
    {"evaluatorId": "Builtin.Correctness", "minScore": 0.8, "minAverage": 0.85},
    {"evaluatorId": "Builtin.GoalSuccessRate", "passLabels": ["Yes"]}
  ]
}
```

| Field | Required | Meaning |
|---|---|---|
| `name` | No | Defaults to the file name |
| `minPassRate` | Yes | Share of cases that must pass, 0 to 1 |
| `maxNotScoredRate` | No | Share of cases allowed to go unscored, 0 to 1. Default 0.05 |
| `evaluators` | Yes | At least one. Each evaluator appears once |
| `evaluators[].evaluatorId` | Yes | For example `Builtin.Helpfulness`, or a custom evaluator's id |
| `evaluators[].minScore` | One of these three | A case passes this evaluator if its score is at least this |
| `evaluators[].maxScore` | One of these three | A case passes this evaluator if its score is at most this. For an evaluator where a lower score is better (see [Lower-is-better evaluators](#lower-is-better-evaluators)) |
| `evaluators[].passLabels` | One of these three | A case passes this evaluator if its label is one of these. For label-based evaluators |
| `evaluators[].minAverage` | No | The run also needs this evaluator's average score to be at least this. Only with `minScore` |
| `evaluators[].maxAverage` | No | The run also needs this evaluator's average score to be at most this. Only with `maxScore` |
| `evaluators[].scoreDirection` | No | `HIGHER_IS_BETTER` or `LOWER_IS_BETTER`. Optional: `maxScore` already makes it `LOWER_IS_BETTER`, and it must agree with the thresholds |

The SDK translates it the same way every time:

| Evaluator form | Sent as |
|---|---|
| Each of `evaluators`, in order | A case criterion: `{"evaluator": {"evaluatorId", "threshold": {"minScore"}, {"maxScore"} or {"passLabels"}}}` |
| `maxNotScoredRate` | First gate: `notScoredRate`, `max`. Left out when it is missing or 0.05, the service's default |
| `minPassRate` | Next gate: `passRate`, `min` |
| Each `minAverage` or `maxAverage`, in evaluator order | Last gates: `evaluatorAverage` of that evaluator, `min` or `max` |

## The API form

Write the case criteria and gates yourself, as the API takes them. This form can gate on run
metrics alone (no case criteria), average an evaluator without a per-case threshold, or put the
gates in your own order.

```json
{
  "name": "release-gates",
  "caseCriteria": [
    {"evaluator": {"evaluatorId": "Builtin.Correctness", "threshold": {"minScore": 0.8}}},
    {"evaluator": {"evaluatorId": "Builtin.GoalSuccessRate", "threshold": {"passLabels": ["Yes"]}}}
  ],
  "gates": [
    {"metric": {"notScoredRate": {}}, "bound": {"max": 0.02}},
    {"metric": {"passRate": {}}, "bound": {"min": 0.95}},
    {"metric": {"evaluatorAverage": {"evaluatorId": "Builtin.Helpfulness"}}, "bound": {"min": 0.7}}
  ]
}
```

| Field | Required | Meaning |
|---|---|---|
| `name` | No | Defaults to the file name |
| `caseCriteria` | No | 0 to 20. Each is `{"evaluator": {"evaluatorId", "threshold"}}`, `threshold` one of `{"minScore": n}`, `{"maxScore": n}` or `{"passLabels": [...]}`. Each evaluator appears once |
| `gates` | Yes | 1 to 20. Each is `{"metric": ..., "bound": ...}`, and each metric appears once, or twice when one of its gates is `vsControl` |
| `metric` | | `{"passRate": {}}`, `{"notScoredRate": {}}` or `{"evaluatorAverage": {"evaluatorId": "..."}}` |
| `bound` | | `{"min": n}` for `passRate` and `evaluatorAverage`, `{"max": n}` for `notScoredRate` and for the `evaluatorAverage` of a lower-is-better evaluator. Rates are 0 to 1 |
| `scoreDirections` | No | `{"<evaluatorId>": "LOWER_IS_BETTER"}`: the direction of an evaluator the rule has no threshold or average gate for, such as one only `regressedScores` compares. It must agree with the rest of the rule, and the evaluator is added to the run's |

### Gating on a control

A run with a control can use these gates: an earlier run (`--control latest-passed|<runId>`, on
`run` and `start`), or a live control run alongside it (`--control-endpoint`: for a hosted run,
another endpoint of the agent's runtime, [Hosted runs](hosted-runs.md#comparing-with-a-control);
in local mode, a control agent, [Local mode](local-mode.md#with-a-control-agent)). Without a
control the rule is rejected (`RULE_CONTROL_REQUIRED`, exit 3 before anything starts).

| Gate | Meaning |
|---|---|
| `{"metric": {"passRate": {}}, "bound": {"vsControl": {"minDelta": -0.02, "mode": "ABSOLUTE"}}}` | The metric may be at most 0.02 worse than the control's. `passRate`, `notScoredRate` and `evaluatorAverage` take `vsControl`; `mode` is `ABSOLUTE` or `RATIO` |
| `{"metric": {"regressedCases": {}}, "bound": {"max": 3}}` | At most 3 cases pass on the control and fail on this run |
| `{"metric": {"fixedCases": {}}, "bound": {"min": 1}}` | At least 1 case fails on the control and passes on this run |
| `{"metric": {"regressedScores": {}}}` | No score is worse than the control's, on any case both runs have and any evaluator both declare, by any amount. It takes no bound |
| `{"metric": {"unpairedCaseRate": {}}, "bound": {"max": 0.1}}` | The share of cases not judged on both sides, 0 to 1. Checked only when the rule has this gate |

The control-relative checks compare only what both runs have: the cases both have (by case id), the
evaluators both declare, and results neither side is missing or errored. `passRate` and
`notScoredRate` `vsControl` are each run's rate over those cases, judged on the shared evaluators'
case criteria; an `evaluatorAverage` `vsControl` is each run's average over the cases both scored;
`regressedCases` and `fixedCases` judge the cases on the shared evaluators' criteria. A `vsControl`
check with nothing to compare (no case both runs have, or an evaluator the control lacks) is left
out of the checks rather than failed.

`regressedScores` compares each case's scores with the control's: lower is worse, or higher for a
[lower-is-better](#lower-is-better-evaluators) evaluator (the run's direction counts, not the
control's). An evaluator with a `passLabels` criterion compares labels instead: a label that passes
on the control and fails here is worse. A categorical evaluator without one isn't compared. Its
check carries the count for each evaluator with a worse score (`observedByEvaluator`, a list of
`{evaluatorId, count}`, shown in `experiments get` as `regressedScores 3 (must be 0;
Builtin.Correctness 2, Builtin.Helpfulness 1)`); the verdict's reason is `3 scores were worse than
the control's`.

A rule with only absolute gates (no `vsControl`, no paired metric) doesn't need a control. If you
give it one anyway, the control is information only: nothing is checked against it. A check's
`delta` is left out when it isn't finite, which happens in `RATIO` mode against a control value of
0.

A control from an earlier run (`--control latest-passed|<runId>`) must match the run, or its cases
can't be compared case by case: the same dataset at the same version (no version matches only no
version), the same evaluators in any order, and each evaluator both declare on the same rating
scale (a scale missing on either side matches any). A run id that doesn't match is rejected
(`CONTROL_RUN_INVALID`, naming what differs); `latest-passed` takes the newest run that passed and
matches, and is `CONTROL_RUN_NOT_FOUND` when none does. A live control is created with the run's
own dataset and evaluators.

The service looks the control up only when the run's first batch of results arrives, after the
agent has answered those cases (every case, for a dataset of 25 or fewer). So `experiments run`
(and `run_experiment()`) checks first, before it creates the experiment or invokes the agent: a run
id must be a `COMPLETED` run of the experiment that isn't a control run and matches as above, and
`latest-passed` must find a run like that with verdict `PASSED`. Otherwise it is exit 3 with the
service's reason, and no run is created. On the first run of a new experiment there is nothing to
compare with: run it once without `--control`. It prints the control it found (`control: run
<id>`) and, with the verdict, the control the service compared with.

The API's `latestPassed` also takes an optional `endpointArn`, which keeps only the runs whose
target is that endpoint of the experiment's AgentCore runtime. The SDK doesn't set it:
`--control latest-passed` sends `{"latestPassed": {}}`, the newest passing run on any endpoint, for
reported and hosted runs alike.

`evaluatorAverage` needs a numeric evaluator. In YAML, `passRate:` with no value is the same as
`passRate: {}`. A file can't mix the two forms. The SDK checks all of this before it calls the
service (exit 3).

## Lower-is-better evaluators

For an evaluator whose lower scores are better, such as latency, cost or toxicity, give it a
`maxScore` (a case passes at or below it) and, for its average, a `maxAverage` (in the API form, an
`evaluatorAverage` gate with `max`):

```json
{
  "name": "latency-gate",
  "minPassRate": 0.9,
  "evaluators": [
    {"evaluatorId": "Builtin.Correctness", "minScore": 0.7},
    {"evaluatorId": "LatencySeconds", "maxScore": 2.0, "maxAverage": 1.2}
  ]
}
```

The run then declares the evaluator with `scoreDirection` `LOWER_IS_BETTER`, and the service judges
it that way: a `vsControl` change in its average is positive when the average falls, and
`regressedScores` counts a rise in its score as worse. An evaluator is higher-is-better otherwise,
and is declared without a direction. A rule that says both (a `minScore` with a
`maxAverage`, say) is exit 3. To compare a lower-is-better evaluator that has no threshold, name it
in the API form's `scoreDirections`:

```json
{
  "scoreDirections": {"LatencySeconds": "LOWER_IS_BETTER"},
  "gates": [{"metric": {"regressedScores": {}}}]
}
```

A categorical evaluator (`passLabels`) has no direction. `experiments get` shows a lower-is-better
evaluator as `LatencySeconds (NUMERIC, lower is better)`, and a failed `maxAverage` as reason code
`AVERAGE_ABOVE_MAX`.

## How the verdict is decided

1. **Each case** passes if it meets every case criterion. A case missing a result (or the score
   or label its threshold needs) from a case criterion's evaluator is not scored. Evaluators that
   aren't in the case criteria never decide a case. With no case criteria, every case that ran
   passes. A case whose agent call failed or timed out counts as not passing.
2. **The run** is checked against each gate, in order. When no `min` or `max` gate names
   `notScoredRate` (a `vsControl` gate on it doesn't count), the service checks `notScoredRate`
   max 0.05 first. Every gate is checked and reported; the run
   passes if all of them hold.

The verdict's reason names the first gate that failed, for example
`pass rate 60% (required 90%)`. `pass rate none` means no case was scored at all. The pass rate is
reported whenever there is a rule, with or without a `passRate` gate.

A run with no rule has no verdict, and the CLI exits 0.

## Checks

`experiments get <experimentId> <runId>` lists each gate's check:

```text
checks:
  pass notScoredRate 0% (max 2%)
  FAIL passRate 60% (min 95%), decisive
  pass evaluatorAverage(Builtin.Helpfulness) 0.812 (min 0.700)
```

`--output json` and `RunResult.checks` carry the API's shape: the gate's `metric` and `bound`, with
`observed`, `passed` and `decisive`.

## Evaluators beside the rule

`--evaluators` adds evaluators that have no threshold. Their scores are recorded, and they don't
decide whether a case passes or is scored.

A run declares the evaluators it is scored with: the rule's, in order, then the `--evaluators`
ones (1 to 20, at most 10 for a hosted run). The rule can only name the run's own, which the SDK
ensures by sending the rule's. Each evaluator the rule names is declared with the rating scale its
threshold needs: `NUMERIC` for `minScore`, `maxScore` and an `evaluatorAverage` gate, `CATEGORICAL`
for `passLabels`; and, when the rule makes it lower-is-better, `scoreDirection` `LOWER_IS_BETTER`.

## Samples

| File | Shows |
|---|---|
| [pr.json](../examples/rules/pr.json) | A simple PR gate on one evaluator |
| [release.json](../examples/rules/release.json) | A stricter gate with `maxNotScoredRate` and `minAverage` |
| [labels.json](../examples/rules/labels.json) | A label-based evaluator with `passLabels` |
| [gates.json](../examples/rules/gates.json) | The API form: case criteria and gates |
| [lower-is-better.json](../examples/rules/lower-is-better.json) | A lower-is-better evaluator with `maxScore` and `maxAverage` |
| [regressed-scores.json](../examples/rules/regressed-scores.json) | The API form: no score worse than the control's, with a lower-is-better evaluator named in `scoreDirections` |
