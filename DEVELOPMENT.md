# Development

Hatch for environments and tasks, Ruff for formatting and linting, Pyrefly for type checking.

## Setup and build

Work from a virtualenv:

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[aws,agentcore,yaml]' pytest pytest-xdist pytest-cov
.venv/bin/python -m pytest -n auto
```

Or let Hatch manage the environments (`pip install hatch`):

| Command | Does |
|---|---|
| `hatch test` | Runs the tests |
| `hatch test --cover --parallel` | Runs tests with coverage, in parallel |
| `hatch fmt` | Formats and lints (Ruff) |
| `hatch run typing` | Type checks (Pyrefly, strict) |

CI runs the tests on Python 3.10 to 3.13 and `hatch fmt --check` on every pull request.

The build backend is plain hatchling, so `pip install` works from git or a local checkout (see
GETTING-STARTED.md).

Testing, including the live suite, is in [TESTING.md](TESTING.md).

### Optional: pre-commit hooks

```bash
pip install pre-commit
pre-commit install --hook-type pre-commit --hook-type pre-push
```

On commit they format and lint. On push they type check and run the tests with the coverage floor.

## Layout

| Path | What's there |
|---|---|
| `src/omni_experiments/cli.py` | The `experiments` command |
| `runner.py` | Client-side runs (`run_experiment`) |
| `hosted.py` | Hosted runs (`start`, `wait`) |
| `local.py`, `local_run.py`, `omni_spans.py` | Local mode (`--local`): the API on the files in `.omni`, code evaluators, JUnit, and the agent's spans from `.omni` for AgentCore evaluators |
| `verdict.py` | Case status, summary and verdict, by the service's verdict rules; used by local mode only |
| `check.py` | `experiments check` |
| `manage.py`, `lookup.py` | `get`, `list`, `stop`, `delete`, and resolving names to ids |
| `agentcore.py` | AgentCore datasets, runner and `Evaluate` |
| `http_invoker.py` | HTTP agents and their spec |
| `client.py`, `wire.py` | The real API over botocore |
| `rules.py`, `datasets.py` | Rule files (both forms, translated to case criteria and gates) and local datasets |
| `targets.py` | The experiment's target definition and each run's target, derived from `--agent-endpoint` |
| `render.py` | Text output for `get`, `list`, `start`, `wait` |
| `permissions.py` | The `hint:` lines printed for permission errors |
| `tests/golden/verdict/` | The verdict golden cases, which the service must also agree with; see its README |
| `tests/` | Unit tests. `fake_api.py` and `_scoring.py` are an in-memory fake of the API, with the service's verdict logic; test code only, not shipped |
| `tests_integ/` | Live tests against the Experiments API. Opt-in; see [TESTING.md](TESTING.md) |
| `examples/` | Rule files, HTTP agent specs, datasets, `ci-gate.sh` and `python_api.py`. `tests/test_examples.py` loads them all |
| `docs/` | User docs. `docs/examples/` has one worked example per kind of run |

botocore, boto3, the AgentCore SDK and PyYAML are regular dependencies, imported only when a
command needs them.

## Rules to keep

- **The service decides pass or fail.** The SDK reports scores and exits with the verdict it is
  given.
- **The SDK never reports results for a hosted run.** The service refuses
  `PutExperimentRunResults` and `CompleteExperimentRun` on them.
- **The fake matches the real API.** A change to the API goes into `tests/fake_api.py` too. The
  conformance test (`tests/test_model_conformance.py`) checks the SDK and the fake against the
  botocore's own CloudWatch Omni model (`cloudwatchomni`), and runs with the unit tests. To check
  another model, set `OMNI_EXPERIMENTS_MODEL_DIR` to a directory laid out for botocore
  (`<dir>/cloudwatchomni/<version>/service-2.json`), read before botocore's own data:

  ```bash
  OMNI_EXPERIMENTS_MODEL_DIR=<dir> hatch test tests/test_model_conformance.py
  ```

- **`docs/permissions.md` is referenced by name** in CLI hints (`permissions.py`). If you move it
  or rename "Permissions for hosted runs" or "With an execution role", update both. A test checks
  that the doc's sample `hint:` line is what the CLI prints.
- **Comments stand on their own:** don't point to documents a reader can't open. Put longer
  decisions in `docs/`.
- **Examples stay runnable.** A new rule, spec or dataset feature gets a file in `examples/` and a
  mention in `docs/`.
- **Credentials never appear in output.** A spec names a credential source (`ENV:`, `SIGV4:`) and
  never contains the secret.

## Dependencies

Add third-party packages to `dependencies` in `pyproject.toml`, and to
`[tool.hatch.envs.hatch-test]` if the tests need them. Keep the list short.
