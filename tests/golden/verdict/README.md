# Verdict golden cases

`verdicts.json` pins how a run's case statuses, summary, metrics, checks and verdict are computed.
Each case's `source` states the verdict rule it checks, and its `expected` values follow from that
rule, not from this SDK's output.

The SDK computes verdicts only in local mode (`omni_experiments.verdict`); everywhere else the
service does. Both must give the same answers, so a change to the verdict rules changes these cases
first, then both implementations. `tests/test_verdict_golden.py` runs them against the SDK.

## Format

Each case has a `kind`:

- `case`: `case` is one reported `ExperimentCaseResult`; `expected` is its `status` and
  `statusReason` under `rule`.
- `run`: `cases` are a run's reported cases under `rule`, with `declared` evaluators,
  `declaredCaseCount` and `runStatus` (and `statusReason`). A `declared` entry is an evaluator id,
  or an evaluator as a run declares it (`evaluatorId`, `ratingScale`, `scoreDirection`). `control`
  gives a control run's cases, and its own `declared` when it differs from the run's.
  A case may carry `status`, the status it was stored with; otherwise it is derived under `rule`.
  `controlDidNotFinish` means the run's control ended without completing.
- `pair`: `target` and `control` cases paired under `rule`.
- `delta`: the vsControl delta of `metric` between `target` and `control` in `mode`, with
  `lowerIsBetter` naming the run's LOWER_IS_BETTER evaluators.
- `holds`: whether `gate` holds for `observed` (`null`: no value, such as no scored case).

`cases` may be `{"series": {"count": n, "passing": p}}`: cases `c1`..`cn`, the first `p` scoring
correctness 0.9 and the rest 0.5, each with tone label `polite`.

`expected` lists only what the case asserts. Numbers compare to within 1e-12. Besides the API's own
field names it uses `noDecisive`, `checkCount`, `decisiveMetric`, `decisiveCheck`, `summaryAbsent`,
`metricsAbsent`, `controlPassRate` (the control's pass rate under the run's rule), and, inside an
expected check, `boundAbsent` (regressedScores), `observedAbsent`, `controlObservedAbsent` and
`deltaAbsent`.
