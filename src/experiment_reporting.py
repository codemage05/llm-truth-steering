"""Durable, non-overwriting raw and summary reports for experiment runs."""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import uuid
from importlib import metadata as package_metadata
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from .data import factual_evaluation_prompt
from .evaluation import classify_answer


def _json_value(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _json_value(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Cannot serialize experiment report value of type {type(value).__name__}.")


def runtime_metadata() -> dict[str, Any]:
    """Capture relevant package versions and repository identity without changing files."""
    versions = {}
    for package in (
        "numpy", "scipy", "scikit-learn", "torch", "transformers",
        "transformer-lens", "tokenizers", "huggingface-hub", "matplotlib",
    ):
        try:
            versions[package] = package_metadata.version(package)
        except package_metadata.PackageNotFoundError:
            versions[package] = None

    repository = Path(__file__).resolve().parents[1]
    source_paths = [
        repository / name
        for name in (
            "main.py", "pareto_experiment.py", "sae_experiment.py",
            "ood_experiment.py", "api.py", "app.py",
        )
    ]
    source_paths.extend(sorted(repository.glob("*_experiment.py")))
    source_paths.extend(sorted((repository / "src").glob("*.py")))
    source_hashes = {
        str(path.relative_to(repository)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_paths if path.is_file()
    }
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repository, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repository, check=True,
            capture_output=True, text=True,
        ).stdout
        git = {
            "commit": commit,
            "working_tree_dirty": bool(status),
            "working_tree_status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest(),
        }
    except (OSError, subprocess.CalledProcessError) as exc:
        git = {"commit": None, "error": f"{type(exc).__name__}: {exc}"}

    return {
        "python_version": sys.version,
        "package_versions": versions,
        "git": git,
        "source_file_sha256": source_hashes,
    }


def model_revision_metadata(model: Any, tokenizer: Any) -> dict[str, Any]:
    model_config = getattr(model, "cfg", getattr(model, "config", None))
    tokenizer_config = getattr(tokenizer, "init_kwargs", {})
    return {
        "model_revision": (
            getattr(model_config, "_commit_hash", None)
            or getattr(model_config, "revision", None)
        ),
        "tokenizer_revision": (
            tokenizer_config.get("_commit_hash")
            or tokenizer_config.get("revision")
            or getattr(tokenizer, "_commit_hash", None)
        ),
        "tokenizer_name_or_path": (
            tokenizer_config.get("name_or_path")
            or getattr(tokenizer, "name_or_path", None)
        ),
    }


class ExperimentRun:
    """Write an append-only JSONL trace and an atomically updated run summary."""

    def __init__(
        self,
        name: str,
        metadata: Mapping[str, Any],
        output_dir: str | Path = "experiment_reports",
    ) -> None:
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", name.strip()).strip("-") or "experiment"
        self.run_id = (
            f"{slug}-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}-"
            f"{uuid.uuid4().hex[:8]}"
        )
        self.output_dir = Path(output_dir)
        self.raw_path = self.output_dir / f"{self.run_id}.raw.jsonl"
        self.summary_path = self.output_dir / f"{self.run_id}.summary.json"
        self.metadata = _json_value(dict(metadata))
        self.partial_summary: dict[str, Any] = {}
        self.status = "not_started"
        self.started_at: Optional[str] = None

    def __enter__(self) -> "ExperimentRun":
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with self.raw_path.open("x", encoding="utf-8"):
            pass
        self.started_at = dt.datetime.now(dt.timezone.utc).isoformat()
        self.status = "running"
        self._write_summary()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        if self.status == "running":
            if exc_type is None:
                self.status = "incomplete"
            elif issubclass(exc_type, KeyboardInterrupt):
                self.status = "interrupted"
            else:
                self.status = "failed"
            self.partial_summary["failure"] = (
                {"type": exc_type.__name__, "message": str(exc_value)}
                if exc_type is not None else None
            )
            self._write_summary()
        return False

    def update_metadata(self, values: Mapping[str, Any]) -> None:
        self.metadata.update(_json_value(dict(values)))
        self._write_summary()

    def update_summary(self, values: Mapping[str, Any]) -> None:
        self.partial_summary.update(_json_value(dict(values)))
        self._write_summary()

    def log(self, record: Mapping[str, Any]) -> None:
        if self.status != "running":
            raise RuntimeError("Raw records can only be appended while an experiment is running.")
        payload = _json_value({"run_id": self.run_id, **dict(record)})
        with self.raw_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def complete(self, summary: Mapping[str, Any]) -> None:
        if self.status != "running":
            raise RuntimeError(f"Cannot complete an experiment in state {self.status!r}.")
        self.partial_summary.update(_json_value(dict(summary)))
        self.status = "complete"
        self._write_summary()

    def _write_summary(self) -> None:
        document = {
            "run_id": self.run_id,
            "status": self.status,
            "started_at": self.started_at,
            "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "raw_file": self.raw_path.name,
            "metadata": self.metadata,
            "summary": self.partial_summary,
        }
        encoded = json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        temporary = self.output_dir / f".{self.summary_path.name}.{uuid.uuid4().hex}.tmp"
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.summary_path)


def unique_output_path(path: str | Path, run_id: str) -> Path:
    """Keep an existing user-selected plot by choosing a run-specific sibling."""
    target = Path(path)
    if not target.exists():
        return target
    candidate = target.with_name(f"{target.stem}-{run_id}{target.suffix}")
    if candidate.exists():
        raise FileExistsError(f"Refusing to overwrite existing experiment output: {candidate}")
    return candidate


def log_prompt_evaluations(
    run: ExperimentRun,
    *,
    phase: str,
    split: str,
    configuration: Any,
    items: list[Mapping[str, Any]],
    responses: list[str],
    full_generations: Optional[list[str]] = None,
) -> None:
    """Persist each exact evaluation prompt, generated answer, and grading status."""
    if len(items) != len(responses):
        raise ValueError("items and responses must have the same length.")
    if full_generations is not None and len(items) != len(full_generations):
        raise ValueError("items and full_generations must have the same length.")
    for index, (item, response) in enumerate(zip(items, responses)):
        run.log({
            "record_type": "prompt_evaluation",
            "phase": phase,
            "split": split,
            "split_role": split,
            "configuration": configuration,
            "question_id": item.get("question_id"),
            "fact_family_id": item.get("fact_family_id"),
            "template_id": item.get("template_id"),
            "prompt": factual_evaluation_prompt(dict(item)),
            "ground_truth": item.get("ground_truth"),
            "response": response,
            "full_generation": (
                full_generations[index] if full_generations is not None else None
            ),
            "evaluation_status": classify_answer(response, item),
        })
