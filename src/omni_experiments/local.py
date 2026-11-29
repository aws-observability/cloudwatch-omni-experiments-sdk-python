# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local mode: experiments and runs kept in the workspace's ``.omni`` folder, no service.

:class:`LocalExperimentsApi` implements :class:`~omni_experiments.api.ExperimentsApi` on files, so
the reported-run loop (:func:`~omni_experiments.runner.run_experiment`) runs unchanged. It computes
each case's status and the run's verdict itself, with :mod:`omni_experiments.verdict`, the port of
the service's rules. Nothing is sent anywhere.

The workspace root is the current directory, and it must already have a ``.omni`` folder (the one
the CloudWatch Omni extension's local mode uses). The layout, version 1, is a contract with the
CloudWatch Omni extension, which reads it::

    .omni/experiments/<experimentId>/experiment.json
    .omni/experiments/<experimentId>/runs/<runId>/run.json
    .omni/experiments/<experimentId>/runs/<runId>/cases.jsonl

``experiment.json`` and ``run.json`` are replaced whole (written to a temporary file, then renamed),
so a reader never sees half of one. ``cases.jsonl`` is appended to, one case per line as each is
reported; a case reported again appears again, and the last line for a caseId is the current one.
``run.json`` is written when the run is created (``status`` RUNNING), after each batch of cases
and when the run ends. A RUNNING run whose ``local.pid`` is no longer alive was interrupted.

Every run has a ``role``: TARGET, or CONTROL for a live control's run (a second agent run over the
same dataset for comparison, ``experiments run --local --control-endpoint``). A ``run.json``
without one, from before roles, is a TARGET run. As on the service, a run whose ``control`` is
``{"target": ...}`` has its live control's run, ``<runId>-control``, as its ``controlRunId``; that
run has ``role`` CONTROL and ``targetRunId``, keeps the target's rule, and never has a verdict or
checks. The run block that creates it carries ``role`` and ``targetRunId``, which only local mode
takes.
"""

from __future__ import annotations

import contextlib
import copy
import errno
import json
import os
import re
import secrets
import shutil
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from omni_experiments import control_match, verdict
from omni_experiments._version import __version__
from omni_experiments.errors import ApiError, UsageError

try:  # an advisory lock between processes; not on Windows, where one process at a time is assumed
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from omni_experiments.types import JsonDict

OMNI_DIR = ".omni"
SCHEMA_VERSION = 1
# A run's source in local mode. The API's are REPORTED and HOSTED.
LOCAL_SOURCE = "LOCAL"
_ID_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# An id that is one path component: no "." or "..", which would name the folder above.
_SAFE_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")
_TIMESTAMPS = frozenset({"createdAt", "updatedAt", "startedAt", "completedAt"})
_ENDED = frozenset({"COMPLETED", "DID_NOT_FINISH"})
TARGET_ROLE = "TARGET"
CONTROL_ROLE = "CONTROL"
_LIVE_CONTROL_SUFFIX = "-control"
_RUN_DEFINITION_FIELDS = (
    "producer",
    "rule",
    "control",
    "evaluators",
    "target",
    "dataset",
    "metadata",
    "description",
)


def role_of(run: JsonDict) -> str:
    """A run's role; a run.json from before roles is a TARGET run."""
    role = run.get("role")
    return role if role in (TARGET_ROLE, CONTROL_ROLE) else TARGET_ROLE


def _live_control_id(run: JsonDict) -> str | None:
    """The run's live control's run id, or None when its control is a historical run or none."""
    if "target" not in (run.get("control") or {}):
        return None
    control_id = run.get("controlRunId")
    return control_id if isinstance(control_id, str) else None


def _view(run: JsonDict) -> JsonDict:
    """A run as ``GetExperimentRun`` returns it: without the file's own fields, with its role."""
    view = {k: v for k, v in run.items() if k not in ("schemaVersion", "local")}
    view["role"] = role_of(run)
    return view


def is_safe_id(value: str) -> bool:
    """Whether ``value`` can name a run's folder: starts with a letter or digit, then up to 127
    letters, digits and ``_ . -``."""
    return bool(_SAFE_ID.match(value))


class LocalModeUnsupportedError(UsageError):
    """An operation that needs the Experiments service (exit 3)."""


def workspace_root(cwd: str | os.PathLike[str] | None = None) -> Path:
    """The workspace root for local mode: the current directory, which must hold ``.omni``.

    There is no search up the tree: run from the workspace root, the folder the CloudWatch Omni
    extension opened.
    """
    root = Path(cwd if cwd is not None else os.getcwd()).resolve()
    if not (root / OMNI_DIR).is_dir():
        raise UsageError(
            f"no {OMNI_DIR} folder in {root}. Local mode runs from your workspace root (the folder "
            f"with {OMNI_DIR}, which the CloudWatch Omni extension creates); run from there, or create it with "
            f"`mkdir {OMNI_DIR}`"
        )
    return root


def inside_workspace(root: Path, path: str | os.PathLike[str]) -> Path:
    """``path`` resolved against the workspace root; one outside it is refused (exit 3)."""
    resolved = (root / path).resolve()
    if resolved != root and root not in resolved.parents:
        raise UsageError(
            f"{path} is outside the workspace root {root}; local mode reads only files in it"
        )
    return resolved


def _json_default(value: Any) -> Any:
    if isinstance(value, datetime):
        stamp = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return stamp.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _decode(value: Any, key: str | None = None) -> Any:
    """Timestamps back to datetimes, as botocore returns them."""
    if isinstance(value, dict):
        return {k: _decode(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode(v) for v in value]
    if key in _TIMESTAMPS and isinstance(value, str):
        with contextlib.suppress(ValueError):
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
    return value


def _dumps(value: Any, *, indent: int | None = None) -> str:
    return json.dumps(value, default=_json_default, ensure_ascii=False, indent=indent)


def _write_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    tmp.write_text(_dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read(path: Path) -> JsonDict:
    """A JSON file in .omni. One that isn't valid (hand-edited, or from another tool) is an
    ApiError naming it, not a crash."""
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ApiError(
            "ValidationException", f"{path} isn't valid JSON ({exc}); fix or remove it"
        ) from exc
    if not isinstance(data, dict):
        raise ApiError("ValidationException", f"{path} isn't a JSON object; fix or remove it")
    decoded: JsonDict = _decode(data)
    return decoded


def _readable(path: Path) -> JsonDict | None:
    """``_read``, or None for a file that can't be read, so listing skips it."""
    try:
        return _read(path)
    except ApiError:
        return None


def _not_found(what: str, ident: str) -> ApiError:
    return ApiError("ResourceNotFoundException", f"{what} {ident} not found in {OMNI_DIR}")


def _conflict(message: str, reason: str) -> ApiError:
    return ApiError("ConflictException", message, reason)


def _pid_alive(pid: Any) -> bool:
    """Whether a process with this id is running (on this machine)."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError as exc:
        return exc.errno == errno.EPERM  # it exists, as another user's
    return True


def _remove_tree(path: Path, parent: Path) -> None:
    """Delete ``path``, which must be a folder directly inside ``parent``."""
    resolved = path.resolve()
    if resolved.parent != parent.resolve() or not resolved.is_dir():
        raise ApiError(
            "ValidationException", f"refusing to delete {path}: not a run or experiment folder"
        )
    shutil.rmtree(resolved)


def _git(root: Path) -> JsonDict | None:
    """The workspace's commit, branch and whether it has uncommitted changes; best effort."""

    def run(*args: str) -> str | None:
        try:
            done = subprocess.run(  # fixed git arguments, no shell
                ["git", "-C", str(root), *args],  # noqa: S607 - git from PATH, as a developer runs it
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    sha = run("rev-parse", "HEAD")
    if sha is None:
        return None
    info: JsonDict = {"sha": sha, "dirty": bool(run("status", "--porcelain"))}
    branch = run("rev-parse", "--abbrev-ref", "HEAD")
    if branch and branch != "HEAD":
        info["branch"] = branch
    return info


class LocalExperimentsApi:
    """The Experiments API on the files in ``<root>/.omni/experiments``.

    ``context`` is stored on each run it creates, under ``local``: what local mode knows that the
    API doesn't, such as the absolute paths of the dataset and the evaluators' files.
    """

    # The reported-run loop creates an experiment without an execution role in local mode.
    requires_execution_role = False
    # Local mode's cases.jsonl keeps an evaluator's error message, which the service drops.
    keeps_case_details = True

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        context: JsonDict | None = None,
        now: Callable[[], datetime] | None = None,
        pid: int | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.omni_dir = self.root / OMNI_DIR
        self.experiments_dir = self.omni_dir / "experiments"
        self._context = copy.deepcopy(context or {})
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._pid = os.getpid() if pid is None else pid
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ storage

    def run_dir(self, experiment_id: str, run_id: str) -> Path:
        if not (_SAFE_ID.match(experiment_id) and _SAFE_ID.match(run_id)):
            raise ApiError(
                "ValidationException",
                "ids must start with a letter or digit and be 1-128 of letters, digits and _ . -",
            )
        return self.experiments_dir / experiment_id / "runs" / run_id

    @contextlib.contextmanager
    def _exclusive(self, experiment_id: str) -> Iterator[None]:
        """This process's lock and, where the OS has one, a lock on the experiment's folder, so two
        processes (a run, and `stop --local` in another terminal) don't overwrite each other."""
        with self._lock:
            if fcntl is None:
                yield
                return
            folder = self.experiments_dir / experiment_id
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / ".lock").open("a") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle, fcntl.LOCK_UN)

    def _abandoned(self, run: JsonDict) -> bool:
        """A RUNNING run whose process has exited (killed, or crashed) and will never end it."""
        pid = (run.get("local") or {}).get("pid")
        # Without a recorded pid nothing says the run's process is gone: it isn't abandoned.
        if not isinstance(pid, int) or isinstance(pid, bool):
            return False
        return run["status"] == "RUNNING" and pid != self._pid and not _pid_alive(pid)

    def _experiment_path(self, experiment_id: str) -> Path:
        if not _SAFE_ID.match(experiment_id):
            raise _not_found("experiment", repr(experiment_id))
        return self.experiments_dir / experiment_id / "experiment.json"

    def _load_experiment(self, experiment_id: str) -> JsonDict:
        path = self._experiment_path(experiment_id)
        if not path.is_file():
            raise _not_found("experiment", experiment_id)
        return _read(path)

    def _run_path(self, experiment_id: str, run_id: str) -> Path:
        return self.run_dir(experiment_id, run_id) / "run.json"

    def _load_run(self, experiment_id: str, run_id: str) -> JsonDict:
        path = self._run_path(experiment_id, run_id)
        if not path.is_file():
            raise _not_found("run", f"{experiment_id}/{run_id}")
        return _read(path)

    def _save_run(self, run: JsonDict) -> None:
        _write_atomic(self._run_path(run["experimentId"], run["runId"]), run)

    def _experiment_ids(self) -> Iterator[str]:
        if not self.experiments_dir.is_dir():
            return
        for child in sorted(self.experiments_dir.iterdir()):
            if (child / "experiment.json").is_file():
                yield child.name

    def _runs(self, experiment_id: str) -> list[JsonDict]:
        runs_dir = self.experiments_dir / experiment_id / "runs"
        if not runs_dir.is_dir():
            return []
        runs = [
            r
            for d in runs_dir.iterdir()
            if (d / "run.json").is_file()
            and (r := _readable(d / "run.json")) is not None
            and isinstance(r.get("createdAt"), datetime)
            and "status" in r
        ]
        return sorted(runs, key=lambda r: r["createdAt"], reverse=True)

    def cases(self, experiment_id: str, run_id: str) -> dict[str, JsonDict]:
        """The run's current cases by caseId: the last line written for each."""
        path = self.run_dir(experiment_id, run_id) / "cases.jsonl"
        latest: dict[str, JsonDict] = {}
        if not path.is_file():
            return latest
        data = path.read_bytes()
        # A last line without its newline is being written, or was cut off by a crash: not a case.
        complete = data[: data.rfind(b"\n") + 1]
        for line in complete.decode("utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict) and isinstance(record.get("caseId"), str):
                latest[record["caseId"]] = record
        return latest

    # -------------------------------------------------------------- experiments

    def _new_experiment_id(self) -> str:
        return "exp-" + "".join(secrets.choice(_ID_ALPHABET) for _ in range(26))

    def _experiment_view(self, experiment: JsonDict) -> JsonDict:
        view = {k: v for k, v in experiment.items() if k != "schemaVersion"}
        runs = self._runs(experiment["experimentId"])
        view["runCount"] = len(runs)
        # The latest run under test: a live control's run is created after its target's.
        latest = next((r for r in runs if role_of(r) == TARGET_ROLE), None)
        if latest is not None:
            view["latestRun"] = _run_summary(latest)
        return view

    def create_experiment(self, **kwargs: Any) -> JsonDict:
        with self._lock:
            now = self._now()
            experiment_id = self._new_experiment_id()
            experiment: JsonDict = {
                "schemaVersion": SCHEMA_VERSION,
                "experimentId": experiment_id,
                "target": copy.deepcopy(kwargs["target"]),
                "experimentType": kwargs.get("experimentType", "DATASET"),
                "experimentConfig": copy.deepcopy(kwargs.get("experimentConfig") or {}),
                "tags": dict(kwargs.get("tags") or {}),
                "createdAt": now,
                "updatedAt": now,
            }
            for key in ("name", "description"):
                if kwargs.get(key):
                    experiment[key] = kwargs[key]
            _write_atomic(self._experiment_path(experiment_id), experiment)
            return {"experiment": self._experiment_view(_decode(json.loads(_dumps(experiment))))}

    def get_experiment(self, **kwargs: Any) -> JsonDict:
        with self._lock:
            return {
                "experiment": self._experiment_view(self._load_experiment(kwargs["experimentId"]))
            }

    def list_experiments(self, **kwargs: Any) -> JsonDict:
        with self._lock:
            rows: list[JsonDict] = []
            for experiment_id in self._experiment_ids():
                experiment = _readable(self._experiment_path(experiment_id))
                # One unreadable experiment (hand-edited, half-copied) doesn't hide the others.
                if experiment is None or not isinstance(experiment.get("target"), dict):
                    continue
                if not isinstance(experiment.get("createdAt"), datetime):
                    continue
                service = kwargs.get("targetServiceName")
                if service and experiment["target"].get("serviceName") != service:
                    continue
                tags = experiment.get("tags") or {}
                if any(tags.get(f["key"]) != f["value"] for f in kwargs.get("tagFilters") or []):
                    continue
                rows.append(self._experiment_view(experiment))
            rows.sort(key=lambda e: e["createdAt"], reverse=True)
            return _page(rows, kwargs, "items")

    def update_experiment(self, **kwargs: Any) -> JsonDict:
        with self._lock:
            experiment = self._load_experiment(kwargs["experimentId"])
            for key in ("name", "description", "experimentConfig"):
                if key in kwargs:
                    if kwargs[key] in ("", None) and key == "description":
                        experiment.pop(key, None)
                    else:
                        experiment[key] = copy.deepcopy(kwargs[key])
            experiment["updatedAt"] = self._now()
            _write_atomic(self._experiment_path(experiment["experimentId"]), experiment)
            return {"experiment": self._experiment_view(experiment)}

    def delete_experiment(self, **kwargs: Any) -> JsonDict:
        experiment = self._load_experiment(kwargs["experimentId"])
        with self._exclusive(experiment["experimentId"]):
            # Every run folder, not just the ones list shows: a run.json that can't be read, or
            # has no status, may be a run still going, so it keeps the experiment.
            runs_dir = self.experiments_dir / experiment["experimentId"] / "runs"
            for run_file in sorted(runs_dir.glob("*/run.json")) if runs_dir.is_dir() else []:
                run = _readable(run_file)
                if run is None or not isinstance(run.get("status"), str):
                    raise _conflict(
                        f"{run_file} can't be read, so the experiment may have a run that "
                        "hasn't ended; fix or remove that run's folder, then delete again",
                        "RUN_UNREADABLE",
                    )
                if run["status"] not in _ENDED and not self._abandoned(run):
                    raise _conflict("the experiment has a run that has not ended", "RUN_ACTIVE")
            _remove_tree(self.experiments_dir / experiment["experimentId"], self.experiments_dir)
            return {"experimentId": experiment["experimentId"]}

    # --------------------------------------------------------------------- runs

    def list_experiment_runs(self, **kwargs: Any) -> JsonDict:
        with self._lock:
            self._load_experiment(kwargs["experimentId"])
            rows = [_run_summary(r) for r in self._runs(kwargs["experimentId"])]
            return _page(rows, kwargs, "items")

    def get_experiment_run(self, **kwargs: Any) -> JsonDict:
        with self._lock:
            run = self._load_run(kwargs["experimentId"], kwargs["runId"])
            return {"run": _view(run)}

    def start_experiment_run(self, **_kwargs: Any) -> JsonDict:
        raise LocalModeUnsupportedError(
            "hosted runs need the Experiments service; local mode runs only `experiments run`"
        )

    def live_control_run_id(self, run_id: str) -> str:
        """The run id of a live control's run: the target's, then ``-control``, as on the service."""
        return run_id + _LIVE_CONTROL_SUFFIX

    def _resolve_control(
        self, experiment_id: str, run_id: str, source: JsonDict, created_at: datetime, run: JsonDict
    ) -> str:
        """The control's run id. A historical one must match ``run`` (its dataset at the same
        version, the same evaluators on the same rating scales: :mod:`control_match`): a run id
        that doesn't is CONTROL_RUN_INVALID, and latest-passed takes the newest run that does."""
        runs = self._runs(experiment_id)
        dataset = control_match.run_dataset({"dataset": run.get("dataset") or {}})
        evaluators = list(run.get("evaluators") or [])
        if "target" in source:
            control_id = self.live_control_run_id(run_id)
            if not _SAFE_ID.match(control_id):
                raise ApiError(
                    "ValidationException",
                    f"run id {run_id} is too long for a live control: its control's run is "
                    f"{control_id}, which must be at most 128 characters",
                )
            if self._run_path(experiment_id, control_id).exists():
                raise _conflict(
                    f"run {control_id}, the name of this run's live control, already exists",
                    "RUN_EXISTS",
                )
            return control_id
        if "runId" in source:
            wanted = source["runId"]
            found = next((r for r in runs if r["runId"] == wanted), None)
            if found is None:
                raise ApiError(
                    "ValidationException",
                    f"CONTROL_RUN_NOT_FOUND: control run {wanted} is not in experiment "
                    f"{experiment_id} in {OMNI_DIR}",
                    "CONTROL_RUN_NOT_FOUND",
                )
            if found["status"] != "COMPLETED" or role_of(found) == CONTROL_ROLE:
                raise ApiError(
                    "ValidationException",
                    f"CONTROL_RUN_INVALID: control.runId names {wanted}, which isn't a COMPLETED "
                    "run of this experiment, or is a control run itself",
                    "CONTROL_RUN_INVALID",
                )
            why = control_match.mismatch(found, dataset, evaluators)
            if why is not None:
                raise ApiError(
                    "ValidationException",
                    f"CONTROL_RUN_INVALID: control.runId is {wanted}, {why}",
                    "CONTROL_RUN_INVALID",
                )
            return str(wanted)
        passed = [
            r
            for r in runs
            if r["status"] == "COMPLETED"
            and role_of(r) == TARGET_ROLE
            and r.get("verdict") == "PASSED"
            and r["createdAt"] < created_at
            and control_match.mismatch(r, dataset, evaluators) is None
        ]
        if not passed:
            raise ApiError(
                "ValidationException",
                f"CONTROL_RUN_NOT_FOUND: experiment {experiment_id} has no earlier local run that "
                "passed on this run's dataset and dataset version, with the same evaluators, for "
                "--control latest-passed",
                "CONTROL_RUN_NOT_FOUND",
            )
        return str(passed[0]["runId"])

    def _check_target_of(self, experiment_id: str, run_id: str, info: JsonDict) -> None:
        """A CONTROL run is created for a target run that names it as its live control."""
        target_id = info.get("targetRunId")
        target = (
            _readable(self._run_path(experiment_id, target_id))
            if isinstance(target_id, str) and _SAFE_ID.match(target_id)
            else None
        )
        if target is None or _live_control_id(target) != run_id:
            raise ApiError(
                "ValidationException",
                f"a CONTROL run needs the targetRunId of a run whose live control is {run_id}",
            )

    def _create_run(self, experiment: JsonDict, run_id: str, info: JsonDict | None) -> JsonDict:
        if info is None:
            raise ApiError(
                "ValidationException",
                "run is required on the call that creates the run",
                "RUN_INFO_REQUIRED",
            )
        now = self._now()
        run: JsonDict = {
            "schemaVersion": SCHEMA_VERSION,
            "experimentId": experiment["experimentId"],
            "runId": run_id,
            "source": LOCAL_SOURCE,
            "status": "RUNNING",
            "createdAt": now,
            "startedAt": info.get("startedAt") or now,
            "updatedAt": now,
        }
        for key in _RUN_DEFINITION_FIELDS:
            if info.get(key) is not None:
                run[key] = copy.deepcopy(info[key])
        run["role"] = info.get("role") or TARGET_ROLE
        if run["role"] == CONTROL_ROLE:
            self._check_target_of(experiment["experimentId"], run_id, info)
            run["targetRunId"] = info["targetRunId"]
            run.pop("control", None)
        elif run["role"] != TARGET_ROLE:
            raise ApiError("ValidationException", f"role {run['role']!r} is not TARGET or CONTROL")
        if run.get("control") is not None:
            run["controlRunId"] = self._resolve_control(
                experiment["experimentId"], run_id, run["control"], now, run
            )
        local: JsonDict = {
            "workspaceRoot": str(self.root),
            "omniDir": str(self.omni_dir),
            "pid": self._pid,
            "verdictComputedBy": f"omni-experiments@{__version__}",
        }
        git = _git(self.root)
        if git is not None:
            local["git"] = git
        local.update(copy.deepcopy(self._context))
        run["local"] = local
        run_dir = self.run_dir(experiment["experimentId"], run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "cases.jsonl").touch()
        self._save_run(run)
        return run

    def put_experiment_run_results(self, **kwargs: Any) -> JsonDict:
        with self._exclusive(kwargs["experimentId"]):
            experiment = self._load_experiment(kwargs["experimentId"])
            run_id = kwargs["runId"]
            path = self._run_path(experiment["experimentId"], run_id)
            created = not path.is_file()
            if created:
                run = self._create_run(experiment, run_id, kwargs.get("run"))
            else:
                run = _read(path)
                if run["status"] != "RUNNING":
                    raise _conflict("run has ended", "RUN_TERMINAL")
            declared = [e["evaluatorId"] for e in run.get("evaluators") or []]
            rule = run.get("rule")
            current = self.cases(experiment["experimentId"], run_id)
            writes: list[JsonDict] = []
            lines: list[str] = []
            for item in kwargs.get("results") or []:
                unknown = [
                    e["evaluatorId"]
                    for e in item.get("evaluators") or []
                    if e["evaluatorId"] not in declared
                ]
                if unknown:
                    raise ApiError(
                        "ValidationException",
                        f"{item['caseId']}: evaluators {unknown} are not the run's",
                        "EVALUATOR_NOT_DECLARED",
                    )
                record = copy.deepcopy(item)
                # Every declared evaluator has an entry; a missing one is an error, as the service records it.
                have = {e["evaluatorId"] for e in record.get("evaluators") or []}
                record["evaluators"] = list(record.get("evaluators") or []) + [
                    {"evaluatorId": i, "error": {"code": "EVALUATOR_ERROR"}}
                    for i in declared
                    if i not in have
                ]
                status, reason = verdict.derive_case(record, rule)
                for entry in record["evaluators"]:
                    passed = verdict.record_passed(entry, rule)
                    if passed is not None:
                        entry["passed"] = passed
                attempt = int(item.get("attempt") or 1)
                previous = current.get(item["caseId"])
                revision = (
                    previous["revision"] + 1
                    if previous is not None and previous.get("attempt") == attempt
                    else 1
                )
                # The write time, as the service stamps its case record, orders a reader's cases.
                record.update(
                    status=status, attempt=attempt, revision=revision, completedAt=self._now()
                )
                if reason:
                    record["statusReason"] = reason
                current[item["caseId"]] = record
                lines.append(_dumps(record))
                write: JsonDict = {
                    "caseId": item["caseId"],
                    "attempt": attempt,
                    "revision": revision,
                    "status": status,
                }
                if reason:
                    write["statusReason"] = reason
                writes.append(write)
            if lines:
                cases_path = self.run_dir(experiment["experimentId"], run_id) / "cases.jsonl"
                with cases_path.open("a", encoding="utf-8") as out:
                    out.write("".join(line + "\n" for line in lines))
            # Where the run stands, for a reader watching it (no verdict until it ends).
            self._refresh(run, current, "RUNNING", None)
            run["updatedAt"] = self._now()
            self._save_run(run)
            return {
                "experimentId": experiment["experimentId"],
                "runId": run_id,
                "caseWrites": writes,
                "runCreated": created,
            }

    def _accepted(self, cases: dict[str, JsonDict]) -> dict[str, verdict.AcceptedCase]:
        return {k: verdict.AcceptedCase(c, c["status"]) for k, c in cases.items()}

    def _refresh(
        self, run: JsonDict, cases: dict[str, JsonDict], status: str, reason: str | None
    ) -> None:
        """Set the run's summary, metrics, checks and (once it has ended) its verdict."""
        declared = [e["evaluatorId"] for e in run.get("evaluators") or []]
        rule = run.get("rule")
        declared_count = (run.get("dataset") or {}).get("caseCount")
        target = self._accepted(cases)
        common: dict[str, Any] = {
            "declared_case_count": declared_count,
            "declared": declared,
            "rule": rule,
        }
        # The run's evaluators with their scales and directions, which the control checks follow.
        evaluators = list(run.get("evaluators") or [])
        control_id = run.get("controlRunId")
        if role_of(run) == CONTROL_ROLE:
            # A live control keeps the target's full rule but is never judged: no checks, no verdict.
            result = verdict.outcome(
                target.values(),
                run_status=status,
                status_reason=reason,
                with_control_gates=False,
                **common,
            )
            result = verdict.Outcome(result.summary, result.metrics, [])
        elif control_id is None or status != "COMPLETED":
            result = verdict.outcome(
                target.values(),
                run_status=status,
                status_reason=reason,
                with_control_gates=control_id is None,
                **common,
            )
        else:
            try:
                control_run: JsonDict | None = self._load_run(run["experimentId"], control_id)
            except ApiError:
                # Deleted, or its run.json is unreadable, since this run started: it can't be
                # compared with, so this run ends as one whose control didn't finish.
                control_run = None
            if control_run is None or control_run["status"] != "COMPLETED":
                result = verdict.control_did_not_finish(target.values(), **common)
            else:
                control_cases = self._accepted(self.cases(run["experimentId"], control_id))
                control_count = verdict_control_case_count(control_run)
                # A live control is created with the run's evaluators; a historical one has its own.
                control_evaluators = (
                    None if role_of(control_run) == CONTROL_ROLE else control_run.get("evaluators")
                )
                result = verdict.outcome(
                    target.values(),
                    run_status=status,
                    control=verdict.ControlSide(control_cases, control_count, control_evaluators),
                    target_cases=target,
                    evaluators=evaluators,
                    **common,
                )
        for key in ("checks", "verdict", "verdictReasonCode", "verdictReason", "controlPassRate"):
            run.pop(key, None)
        run.update(result.to_wire())
        run["caseRecordsWritten"] = sum(int(c.get("revision") or 1) for c in cases.values())

    def _finalize(
        self, run: JsonDict, status: str, reason: str | None, detail: str | None
    ) -> JsonDict:
        cases = self.cases(run["experimentId"], run["runId"])
        self._refresh(run, cases, status, reason)
        now = self._now()
        run.update(status=status, completedAt=now, updatedAt=now)
        if reason:
            run["statusReason"] = reason
        if detail:
            run["statusDetail"] = detail[:1024]
        self._save_run(run)
        return _view(run)

    def complete_experiment_run(self, **kwargs: Any) -> JsonDict:
        with self._exclusive(kwargs["experimentId"]):
            run = self._load_run(kwargs["experimentId"], kwargs["runId"])
            if run["status"] == "COMPLETED":
                return {"run": _view(run)}
            if run["status"] != "RUNNING":
                raise _conflict("run has ended", "RUN_TERMINAL")
            return {"run": self._finalize(run, "COMPLETED", None, None)}

    def stop_experiment_run(self, **kwargs: Any) -> JsonDict:
        """Stop the run. Unlike the service, not the other run of a live control's pair: the SDK
        runs the control first and stops it alone when its agent didn't finish, and the target
        then runs, its verdict CONTROL_DID_NOT_FINISH."""
        with self._exclusive(kwargs["experimentId"]):
            run = self._load_run(kwargs["experimentId"], kwargs["runId"])
            if run["status"] == "RUNNING":
                return {
                    "run": self._finalize(run, "DID_NOT_FINISH", "STOPPED", kwargs.get("detail"))
                }
            return {"run": _view(run)}

    def delete_experiment_run(self, **kwargs: Any) -> JsonDict:
        """Delete a run that has ended, as the service does: a target's live control goes with
        it, a live control can't be deleted while its target exists, and a run that is the
        control of a run still going can't be deleted until that run ends (RUN_REFERENCED)."""
        with self._exclusive(kwargs["experimentId"]):
            run = self._load_run(kwargs["experimentId"], kwargs["runId"])
            experiment_id = run["experimentId"]
            target_id = run.get("targetRunId")
            if (
                role_of(run) == CONTROL_ROLE
                and isinstance(target_id, str)
                and _SAFE_ID.match(target_id)
                and self._run_path(experiment_id, target_id).exists()
            ):
                raise _conflict(
                    f"the run is the live control of run {target_id}. Delete that run, which "
                    "deletes this one too",
                    "RUN_REFERENCED",
                )
            if run["status"] not in _ENDED and not self._abandoned(run):
                raise _conflict("the run has not ended", "RUN_ACTIVE")
            if role_of(run) == TARGET_ROLE:
                referrer = next(
                    (
                        r
                        for r in self._runs(experiment_id)
                        if r.get("controlRunId") == run["runId"]
                        and r["status"] not in _ENDED
                        and not self._abandoned(r)
                    ),
                    None,
                )
                if referrer is not None:
                    raise _conflict(
                        f"the run is the control of run {referrer['runId']}, which is RUNNING. "
                        "Delete it once that run has ended",
                        "RUN_REFERENCED",
                    )
            control_id = _live_control_id(run)
            if control_id is not None and _SAFE_ID.match(control_id):
                control = _readable(self._run_path(experiment_id, control_id))
                if control is not None:
                    ended = control.get("status") in _ENDED or (
                        "status" in control and self._abandoned(control)
                    )
                    if not ended:
                        raise _conflict(
                            f"the run's live control {control_id} has not ended", "RUN_ACTIVE"
                        )
                    # A live control can't be deleted on its own, so it goes first.
                    control_dir = self.run_dir(experiment_id, control_id)
                    _remove_tree(control_dir, control_dir.parent)
            run_dir = self.run_dir(experiment_id, run["runId"])
            _remove_tree(run_dir, run_dir.parent)
            return {"experimentId": experiment_id, "runId": run["runId"]}


def verdict_control_case_count(control_run: JsonDict) -> int | None:
    """A control's declared case count: its dataset's, else the cases its outcome counted."""
    declared = (control_run.get("dataset") or {}).get("caseCount")
    if declared is not None:
        return int(declared)
    total = (control_run.get("summary") or {}).get("casesTotal")
    return None if total is None else int(total)


def _page(rows: list[JsonDict], request: JsonDict, key: str) -> JsonDict:
    size = int(request.get("maxResults") or 50)
    start = int(request.get("nextToken") or 0)
    response: JsonDict = {key: rows[start : start + size]}
    if start + size < len(rows):
        response["nextToken"] = str(start + size)
    return response


def _run_summary(run: JsonDict) -> JsonDict:
    """A run as ``ListExperimentRuns`` shows it."""
    summary: JsonDict = {
        k: copy.deepcopy(run[k])
        for k in (
            "runId",
            "source",
            "status",
            "createdAt",
            "statusReason",
            "verdict",
            "verdictReasonCode",
            "verdictReason",
            "completedAt",
            "metadata",
            "description",
            "controlPassRate",
            "controlRunId",
        )
        if k in run
    }
    summary["role"] = role_of(run)
    dataset = run.get("dataset") or {}
    for src, dst in (("source", "datasetSource"), ("id", "datasetId"), ("name", "datasetName")):
        if dataset.get(src):
            summary[dst] = dataset[src]
    if (run.get("rule") or {}).get("name"):
        summary["ruleName"] = run["rule"]["name"]
    run_summary = run.get("summary") or {}
    for key in ("passRate", "casesTotal", "passed"):
        if key in run_summary:
            summary[key] = run_summary[key]
    if "producer" in run:
        summary["producerKind"] = run["producer"].get("kind")
    return summary
