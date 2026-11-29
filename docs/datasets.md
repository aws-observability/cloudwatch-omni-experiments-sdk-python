# Datasets

## AgentCore datasets

```bash
--dataset agentcore:<datasetId>@<version>   # a published version
--dataset agentcore:<datasetId>             # the draft
```

Only predefined scenarios are supported. AgentCore calls use the Runtime ARN's region, or
`--agentcore-region`.

Hosted runs (`start`) take `--dataset agentcore:<datasetId>@<version>` on every start, with a
published version: a start without one is refused, and so is `@DRAFT`.
`--dataset-name` records the dataset's name on the run (nothing looks it up).

Each run names the dataset it tests; the experiment doesn't fix one. Runs of one experiment can
test different datasets, and `experiments list <experimentId>` shows each run's.

## Local files

`experiments run` also reads local `.jsonl` and `.csv` files, for runs reported to the service and
for local mode (`--local`, which reads only files). Hosted runs (`experiments start`) need an
AgentCore dataset.

**JSONL**, one case per line:

```json
{"case_id": "capital", "input": "What is the capital of France?", "expected_response": "Paris"}
{"case_id": "refund-policy", "input": "Can I return an opened item?", "assertions": ["Mentions the 30-day return window"]}
{"case_id": "weather-tool", "input": "What's the weather in Paris?", "expected_trajectory": ["get_weather"]}
{"case_id": "follow-up", "turns": [{"input": "My order number is 1234."}, {"input": "What was my order number?", "expected_response": "1234"}]}
```

| Field | Required | Meaning |
|---|---|---|
| `case_id` | Yes | 1 to 256 characters from letters, digits and `_ . : / -`. Unique in the file. Without it, `scenario_id` is used, then `exampleId` |
| `input` | Yes, or `turns` | A single-turn case |
| `turns` | Yes, or `input` | A multi-turn case: a list of `{"input", "expected_response"}`, run in one session |
| `expected_response` | No | The expected answer, for evaluators that compare against one |
| `assertions` | No | Statements the answer should satisfy, for evaluators that check them |
| `expected_trajectory` | No | Tool names the agent should call, in order |

**CSV**, with `case_id` and `input` columns, and optionally `expected_response`. Each row is a
single-turn case, and only those three columns are read; others are ignored. For `assertions`,
`expected_trajectory` or multi-turn cases, use JSONL.

```csv
case_id,input,expected_response
capital,What is the capital of France?,Paris
greeting,Say hello in Spanish.,Hola
```

The dataset id is the file name without its extension. Runs of the same file compare case by case
only when the id matches.

Bad or duplicate case ids fail with exit 3 before anything runs.

The CloudWatch Omni VS Code extension's dataset examples (`.omni/dataset-versions/<datasetId>/<version>/examples.jsonl`,
schema `AGENTCORE_EVALUATION_PREDEFINED_V1`) load as they are: their id is `scenario_id` (or
`exampleId`), and keys the SDK doesn't use, such as `schema_type` or `metadata`, are ignored.

Samples: [cases.jsonl](../examples/datasets/cases.jsonl), [cases.csv](../examples/datasets/cases.csv).
