# Testing

## Unit tests

```bash
hatch test
hatch test --cover --parallel
```

Without Hatch, from a virtualenv with the package installed (see [DEVELOPMENT.md](DEVELOPMENT.md)):

```bash
python -m pytest -n auto
```

CI runs the tests and the formatter on every pull request.

They need no AWS account: the Experiments API is replaced by an in-memory fake
(`tests/fake_api.py`) that enforces the API's validation, idempotency and verdict rules. The build
fails below 90% line coverage.

The fake's `known_runtimes` stands in for service state the SDK can't create: the AgentCore
Runtimes that exist, for CreateExperiment's `TARGET_RUNTIME_NOT_FOUND` check (`None`, the default,
means every well-formed ARN).

`tests/test_examples.py` loads every file under `examples/` and checks every relative link in the
docs, so an example can't drift from the code.

## Conformance with the real API model

`tests/test_model_conformance.py` checks every request the SDK sends, and every response the fake
returns, against botocore's own CloudWatch Omni model (`cloudwatchomni`). It runs with the unit
tests. To check another model against the SDK, set `OMNI_EXPERIMENTS_MODEL_DIR` (optional) to a
directory laid out for botocore, `<dir>/cloudwatchomni/<version>/service-2.json`, read first:

```bash
OMNI_EXPERIMENTS_MODEL_DIR=<dir> hatch test tests/test_model_conformance.py
```

## Live tests

`tests_integ/` runs real experiments against the Experiments API and AgentCore. Every test skips
unless these are set:

```bash
export AWS_PROFILE=<profile for the test account>
export OMNI_INTEG_ENDPOINT_URL=https://cloudwatch-omni.us-east-1.api.aws
export OMNI_INTEG_REGION=us-east-1                      # optional, default us-east-1
export OMNI_INTEG_MODEL_DIR=<dir>                       # optional: else botocore's model
export OMNI_INTEG_RUNTIME_ARN=arn:aws:bedrock-agentcore:us-east-1:<account>:runtime/<runtimeId>
export OMNI_INTEG_DATASET=agentcore:<datasetId>@<version>
export OMNI_INTEG_SERVICE_NAME=<service.name on the agent's spans>
export OMNI_INTEG_EXECUTION_ROLE_ARN=arn:aws:iam::<account>:role/<role the service assumes>

hatch test tests_integ
```

| Test file | Covers | Also needs |
|---|---|---|
| `test_client_side_runs.py` | API access, `run` against the Runtime agent, `get`, refusing `delete` by name | |
| `test_client_side_runs.py` | `run` against an HTTP agent | `OMNI_INTEG_HTTP_SPEC=<spec file>` |
| `test_hosted_runs.py` | `start --wait`, creating the experiment | `OMNI_INTEG_HOSTED=1` |

`OMNI_INTEG_DATASET` is the dataset every run names, `run` and `start` alike (the run, not the
experiment, has the dataset); give it a published `@<version>` so a hosted run can use it.

Hosted runs score every session in the agent's trace log groups, so point them at an agent with
little traffic.

Each test creates its own experiment with a unique `integ-...` name and deletes it at the end. A
test that is killed partway can leave one behind. Find leftovers with `experiments list` and
delete them by id.

## Conventions

- One unit test file per source module where possible (`runner.py` → `tests/test_runner.py`).
- Test what the code does through its public entry points (the CLI, `run_experiment`,
  `start_run`); the fake API is the only stand-in for the service.
- Live tests clean up everything they create.
