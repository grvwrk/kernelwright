"""TRL GRPO training entry point for the selected Triton task set."""

from __future__ import annotations

import argparse
import hashlib
import html
import importlib.metadata
import json
import math
import multiprocessing
import queue
import random
import statistics
import subprocess
import sys
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
for import_path in (ROOT, ROOT / "src"):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from kernelwright.taskset import load_taskset  # noqa: E402

from kernel_bakeoff2 import (  # noqa: E402
    ONESHOT,
    ONESHOT_ROW,
    PROMPT,
    build_prompt,
    extract_code,
    static_check,
)


STAGES = (
    "no_code",
    "static_fail",
    "error",
    "timeout",
    "evaluator_crash",
    "wrong",
    "correct",
    "fast",
)


def _resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).resolve()
    with config_path.open(encoding="utf-8") as stream:
        config = json.load(stream)
    validate_config(config)
    return config, config_path


def validate_config(config: dict[str, Any]) -> None:
    required = {
        "model",
        "trl_version",
        "taskset",
        "output_dir",
        "run_name",
        "seed",
        "train_task_count",
        "validation_task_count",
        "max_steps",
        "num_generations",
        "temperature",
        "max_completion_length",
        "beta",
        "learning_rate",
        "timing_margin",
        "evaluator_workers",
        "evaluator_timeout_seconds",
        "timing_timeout_seconds",
        "calibration_repeats",
        "calibration_timeout_seconds",
        "eval_steps",
        "save_steps",
        "save_total_limit",
        "review_every_steps",
        "review_top_count",
        "review_failure_count",
        "schedule",
        "lora",
        "stopping",
    }
    missing = required - config.keys()
    if missing:
        raise ValueError(f"GRPO config is missing fields: {', '.join(sorted(missing))}")
    if config["num_generations"] != 8:
        raise ValueError("the bake-off-compatible starting config requires num_generations=8")
    if config["temperature"] != 0.8:
        raise ValueError("the bake-off-compatible starting config requires temperature=0.8")
    if config["train_task_count"] < 1 or config["validation_task_count"] < 1:
        raise ValueError("train_task_count and validation_task_count must be positive")
    if config["max_steps"] < 1 or config["max_completion_length"] < 1:
        raise ValueError("max_steps and max_completion_length must be positive")
    if config["beta"] <= 0:
        raise ValueError("beta must be nonzero so KL is tracked")
    if config["timing_margin"] is not None and (
        not isinstance(config["timing_margin"], (int, float))
        or not math.isfinite(config["timing_margin"])
        or config["timing_margin"] < 0
    ):
        raise ValueError("timing_margin must be nonnegative or null")
    if config["evaluator_workers"] < 1:
        raise ValueError("evaluator_workers must be positive")
    for name in (
        "evaluator_timeout_seconds",
        "timing_timeout_seconds",
        "calibration_repeats",
        "calibration_timeout_seconds",
        "eval_steps",
        "save_steps",
        "save_total_limit",
        "review_every_steps",
        "review_top_count",
        "review_failure_count",
    ):
        if config[name] < 1:
            raise ValueError(f"{name} must be positive")
    if config["eval_steps"] != config["save_steps"]:
        raise ValueError("eval_steps and save_steps must match to track the best checkpoint")
    for section, keys in (
        (
            "schedule",
            (
                "rolling_steps",
                "speed_correct_threshold",
                "speed_ramp_steps",
                "ran_threshold",
                "partial_decay_steps",
            ),
        ),
        ("lora", ("r", "alpha", "dropout", "target_modules")),
        (
            "stopping",
            (
                "max_kl",
                "max_clipped_ratio",
                "max_zero_std_fraction",
                "max_evaluator_timeout_rate",
                "min_completion_length",
            ),
        ),
    ):
        missing_section_keys = set(keys) - config[section].keys()
        if missing_section_keys:
            raise ValueError(
                f"GRPO config {section} is missing fields: "
                f"{', '.join(sorted(missing_section_keys))}"
            )
    if config["schedule"]["rolling_steps"] < 1:
        raise ValueError("schedule.rolling_steps must be positive")
    if config["schedule"]["speed_ramp_steps"] < 1:
        raise ValueError("schedule.speed_ramp_steps must be positive")
    if config["schedule"]["partial_decay_steps"] < 1:
        raise ValueError("schedule.partial_decay_steps must be positive")


def _task_splits(config: dict[str, Any]) -> tuple[list[dict[str, Any]], ...]:
    taskset = load_taskset(_resolve_path(config["taskset"]))
    tasks = taskset["tasks"]
    train = sorted((task for task in tasks if task["split"] == "train"), key=lambda t: t["id"])
    validation = sorted(
        (task for task in tasks if task["split"] == "heldout_structure"),
        key=lambda t: t["id"],
    )
    test = sorted((task for task in tasks if task["split"] == "heldout"), key=lambda t: t["id"])
    if config["train_task_count"] > len(train):
        raise ValueError(
            f"requested {config['train_task_count']} train tasks, but only {len(train)} exist"
        )
    if config["validation_task_count"] > len(validation):
        raise ValueError(
            f"requested {config['validation_task_count']} validation tasks, "
            f"but only {len(validation)} exist"
        )

    rng = random.Random(config["seed"])
    rng.shuffle(train)
    rng.shuffle(validation)
    train = train[: config["train_task_count"]]
    validation = validation[: config["validation_task_count"]]
    if not train:
        raise ValueError("taskset contains no training tasks")
    if not validation:
        raise ValueError("taskset contains no validation tasks")
    if not test:
        raise ValueError("taskset contains no held-out-family test tasks")
    return train, validation, test


def _row_for_task(task: dict[str, Any], split: str) -> dict[str, Any]:
    rowwise = task["family"] in ("row_reduction", "multi_pass_row")
    prompt = build_prompt(task, oneshot=True, rowwise=rowwise)
    return {
        "prompt": [{"role": "user", "content": prompt}],
        "task_id": task["id"],
        "family": task["family"],
        "split": split,
        "task_json": json.dumps(task, separators=(",", ":")),
    }


def _completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        content = completion.get("content")
        return content if isinstance(content, str) else ""
    if isinstance(completion, list):
        parts = [
            item.get("content", "")
            for item in completion
            if isinstance(item, dict) and isinstance(item.get("content", ""), str)
        ]
        return "\n".join(parts)
    raise TypeError(f"unsupported completion format: {type(completion).__name__}")


def evaluator_worker(
    requests: multiprocessing.queues.Queue,
    responses: multiprocessing.queues.Queue,
) -> None:
    from kernel_bakeoff2 import calibrate_timing_margin, evaluate_candidate

    while True:
        request = requests.get()
        if request is None:
            return
        try:
            if request["action"] == "calibrate":
                result = {
                    "timing_margin": calibrate_timing_margin(
                        request["task"], request["repeats"]
                    )
                }
            else:
                result = evaluate_candidate(
                    request["code_path"],
                    request["task"],
                    request["timing_margin"],
                    request["mode"],
                )
            responses.put({"request_id": request["request_id"], "result": result})
        except Exception as error:
            responses.put(
                {
                    "request_id": request["request_id"],
                    "result": {
                        "stage": "error",
                        "msg": f"evaluator worker: {type(error).__name__}: {error}",
                        "speedup": None,
                    },
                }
            )


class GrpoEvaluatorPool:
    """Persistent evaluator subprocesses, restarted after a crash or timeout."""

    def __init__(self, workers: int = 1) -> None:
        if workers < 1:
            raise ValueError("workers must be positive")
        self.context = multiprocessing.get_context("spawn")
        self.request_id = 0
        self.workers: list[dict[str, Any]] = []
        for index in range(workers):
            self.workers.append({})
            self._start(index)

    @property
    def worker_count(self) -> int:
        return len(self.workers)

    def _start(self, index: int) -> None:
        request_queue = self.context.Queue()
        response_queue = self.context.Queue()
        process = self.context.Process(
            target=evaluator_worker,
            args=(request_queue, response_queue),
            name=f"kernelwright-triton-evaluator-{index}",
        )
        process.start()
        self.workers[index] = {
            "request_queue": request_queue,
            "response_queue": response_queue,
            "process": process,
        }

    def _restart(self, index: int) -> None:
        worker = self.workers[index]
        process = worker["process"]
        if process.is_alive():
            process.terminate()
        process.join(timeout=5)
        for channel in (worker["request_queue"], worker["response_queue"]):
            if channel is not None:
                channel.close()
        self._start(index)

    def _request(
        self,
        request: dict[str, Any],
        timeout: float,
        worker_index: int = 0,
    ) -> dict[str, Any]:
        worker = self.workers[worker_index]
        self.request_id += 1
        request_id = self.request_id
        request["request_id"] = request_id
        worker["request_queue"].put(request)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                response = worker["response_queue"].get(
                    timeout=min(0.2, deadline - time.monotonic())
                )
                if response["request_id"] != request_id:
                    raise RuntimeError("evaluator returned a response for the wrong request")
                return response["result"]
            except queue.Empty:
                if not worker["process"].is_alive():
                    self._restart(worker_index)
                    return {
                        "stage": "evaluator_crash",
                        "msg": "persistent evaluator worker exited unexpectedly",
                        "speedup": None,
                    }
        self._restart(worker_index)
        return {
            "stage": "timeout",
            "msg": f"evaluator exceeded {timeout:g}s",
            "speedup": None,
        }

    def evaluate(
        self,
        code_path: Path,
        task: dict[str, Any],
        mode: str,
        timing_margin: float,
        timeout: float,
        worker_index: int = 0,
    ) -> dict[str, Any]:
        return self._request(
            {
                "action": "evaluate",
                "code_path": str(code_path),
                "task": task,
                "mode": mode,
                "timing_margin": timing_margin,
            },
            timeout,
            worker_index,
        )

    def calibrate(self, task: dict[str, Any], repeats: int, timeout: float) -> float:
        result = self._request(
            {"action": "calibrate", "task": task, "repeats": repeats},
            timeout,
        )
        if "timing_margin" not in result:
            raise RuntimeError(result.get("msg", "timing-margin calibration failed"))
        margin = result["timing_margin"]
        if not math.isfinite(margin) or margin < 0:
            raise RuntimeError(f"invalid calibrated timing margin: {margin}")
        return margin

    def close(self) -> None:
        for worker in self.workers:
            process = worker["process"]
            if process.is_alive():
                worker["request_queue"].put(None)
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            worker["request_queue"].close()
            worker["response_queue"].close()
        self.workers = []


class RewardSchedule:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.recent: deque[tuple[float, float]] = deque(
            maxlen=config["rolling_steps"]
        )
        self.speed_ramp_start: int | None = None
        self.partial_decay_start: int | None = None
        self.speed_weight = 0.0
        self.partial_weight = 1.0
        self.last_step = 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "recent": list(self.recent),
            "speed_ramp_start": self.speed_ramp_start,
            "partial_decay_start": self.partial_decay_start,
            "speed_weight": self.speed_weight,
            "partial_weight": self.partial_weight,
            "last_step": self.last_step,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.recent.clear()
        self.recent.extend(tuple(row) for row in state["recent"])
        self.speed_ramp_start = state["speed_ramp_start"]
        self.partial_decay_start = state["partial_decay_start"]
        self.speed_weight = state["speed_weight"]
        self.partial_weight = state["partial_weight"]
        self.last_step = state["last_step"]

    def observe(self, step: int, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        correct = sum(record["stage"] in ("correct", "fast") for record in records)
        ran = sum(record["stage"] in ("wrong", "correct", "fast") for record in records)
        self.recent.append((correct / len(records), ran / len(records)))
        self.last_step = step
        rolling_correct = statistics.mean(row[0] for row in self.recent)
        rolling_ran = statistics.mean(row[1] for row in self.recent)

        if (
            self.speed_ramp_start is None
            and rolling_correct >= self.config["speed_correct_threshold"]
        ):
            self.speed_ramp_start = step
        if self.speed_ramp_start is not None:
            elapsed = step - self.speed_ramp_start + 1
            self.speed_weight = min(1.0, elapsed / self.config["speed_ramp_steps"])

        if (
            self.partial_decay_start is None
            and rolling_ran >= self.config["ran_threshold"]
        ):
            self.partial_decay_start = step
        if self.partial_decay_start is not None:
            elapsed = step - self.partial_decay_start + 1
            self.partial_weight = max(
                0.0, 1.0 - elapsed / self.config["partial_decay_steps"]
            )


class RewardService:
    def __init__(
        self,
        config: dict[str, Any],
        output_dir: Path,
        evaluator: GrpoEvaluatorPool | None = None,
    ) -> None:
        self.config = config
        self.output_dir = output_dir
        self.evaluator = evaluator or GrpoEvaluatorPool(config["evaluator_workers"])
        self.schedule = RewardSchedule(config["schedule"])
        self.cache_key: tuple[Any, ...] | None = None
        self.cache_records: list[dict[str, Any]] = []
        self.last_train_records: list[dict[str, Any]] = []
        self.last_train_metrics: dict[str, float] = {}
        self.validation_records: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        self.last_scheduled_step = -1
        self.sample_log = output_dir / "samples.jsonl"

    def _score_rows(self, rows: list[dict[str, Any]], step: int) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        with TemporaryDirectory(prefix="kernelwright-grpo-") as directory:
            candidates: dict[int, tuple[Path, dict[str, Any]]] = {}
            for index, row in enumerate(rows):
                completion = row["completion"]
                code = extract_code(completion)
                record = {
                    "task_id": row["task_id"],
                    "family": row["family"],
                    "split": row["split"],
                    "step": step,
                    "completion": completion,
                    "stage": "no_code",
                    "message": "",
                    "speedup": None,
                }
                if code is None:
                    record["message"] = "no Triton code block found"
                else:
                    static_error = static_check(code)
                    if static_error:
                        record["stage"] = "static_fail"
                        record["message"] = static_error
                    else:
                        task = json.loads(row["task_json"])
                        code_path = Path(directory) / f"candidate-{index}.py"
                        code_path.write_text(
                            "import torch\nimport triton\nimport triton.language as tl\n\n"
                            + code
                            + "\n",
                            encoding="utf-8",
                        )
                        candidates[index] = (code_path, task)
                records.append(record)

            jobs = list(candidates.items())

            def check_candidate(
                job: tuple[int, tuple[Path, dict[str, Any]]], position: int
            ) -> tuple[int, dict[str, Any]]:
                index, (code_path, task) = job
                result = self.evaluator.evaluate(
                    code_path,
                    task,
                    "correctness",
                    1.0 + self.config["timing_margin"],
                    self.config["evaluator_timeout_seconds"],
                    worker_index=position % self.evaluator.worker_count,
                )
                return index, result

            with ThreadPoolExecutor(
                max_workers=self.evaluator.worker_count
            ) as executor:
                correctness_results = list(
                    executor.map(
                        check_candidate,
                        jobs,
                        range(len(jobs)),
                    )
                )
            for index, result in correctness_results:
                records[index]["stage"] = result["stage"]
                records[index]["message"] = result.get("msg", "")
                if result["stage"] == "correct":
                    code_path, task = candidates[index]
                    timing = self.evaluator.evaluate(
                        code_path,
                        task,
                        "timing",
                        1.0 + self.config["timing_margin"],
                        self.config["timing_timeout_seconds"],
                        worker_index=0,
                    )
                    if timing["stage"] in ("correct", "fast"):
                        records[index]["stage"] = timing["stage"]
                        records[index]["speedup"] = timing.get("speedup")
                    elif timing["stage"] == "error":
                        records[index]["timing_error"] = timing.get("msg", "")
                        records[index]["message"] = (
                            "correctness passed; timing unavailable: "
                            + timing.get("msg", "")
                        )
                    else:
                        records[index]["stage"] = timing["stage"]
                        records[index]["message"] = timing.get("msg", "")
        return records

    def _ensure_records(
        self,
        completions: list[Any],
        task_json: list[str],
        task_id: list[str],
        family: list[str],
        split: list[str],
        trainer_state: Any = None,
    ) -> list[dict[str, Any]]:
        count = len(completions)
        columns = (task_json, task_id, family, split)
        if any(len(column) != count for column in columns):
            raise ValueError("TRL completion and task metadata lengths do not match")
        texts = [_completion_text(completion) for completion in completions]
        step = getattr(trainer_state, "global_step", 0) if trainer_state else 0
        key = (step, tuple(zip(task_json, task_id, family, split, texts)))
        if key == self.cache_key:
            return self.cache_records
        if self.cache_key is not None:
            raise RuntimeError("TRL called reward functions in an unexpected order")
        rows = [
            {
                "task_json": task_json[index],
                "task_id": task_id[index],
                "family": family[index],
                "split": split[index],
                "completion": texts[index],
            }
            for index in range(count)
        ]
        self.cache_key = key
        self.cache_records = self._score_rows(rows, step)
        for record in self.cache_records:
            record["format_reward"] = 0.0
            record["correctness_reward"] = 0.0
            record["speed_reward"] = 0.0
            if record["stage"] == "error":
                record["format_reward"] = 0.05 * self.schedule.partial_weight
            elif record["stage"] == "wrong":
                record["correctness_reward"] = 0.15 * self.schedule.partial_weight
            elif record["stage"] in ("correct", "fast"):
                record["correctness_reward"] = 1.0
            speedup = record["speedup"]
            if (
                record["stage"] in ("correct", "fast")
                and speedup is not None
                and self.schedule.speed_weight > 0
            ):
                threshold = 1.0 + self.config["timing_margin"]
                raw = (math.log(speedup) - math.log(threshold)) / math.log(2.0)
                record["speed_reward"] = (
                    self.schedule.speed_weight * 0.5 * min(1.0, max(0.0, raw))
                )
            record["reward"] = sum(
                record[name]
                for name in ("format_reward", "correctness_reward", "speed_reward")
            )
        return self.cache_records

    def _finalize_batch(
        self,
        records: list[dict[str, Any]],
        log_extra: Any = None,
        log_metric: Any = None,
    ) -> None:
        if not records:
            raise ValueError("TRL supplied an empty completion batch")
        split_names = {record["split"] for record in records}
        if len(split_names) != 1:
            raise ValueError("a GRPO completion batch mixed data splits")
        split = next(iter(split_names))
        if split == "train":
            self.last_train_records = records
            self.last_train_metrics = self._batch_metrics(records)
        elif split == "validation":
            self.validation_records.extend(records)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        with self.sample_log.open("a", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.history.extend(records)

        if log_extra:
            log_extra("kernelwright_stage", [record["stage"] for record in records])
            log_extra("kernelwright_speedup", [record["speedup"] for record in records])
            log_extra("kernelwright_reward", [record["reward"] for record in records])
        if log_metric:
            for name, value in self._batch_metrics(records).items():
                log_metric(name, value)
        self.cache_key = None
        self.cache_records = []

    @staticmethod
    def _batch_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
        count = len(records)
        prefix = f"kernelwright/{records[0]['split']}"
        metrics = {
            f"{prefix}/stage_{stage}": float(
                sum(record["stage"] == stage for record in records)
            )
            for stage in STAGES
        }
        correct_records = [
            record
            for record in records
            if record["stage"] in ("correct", "fast")
        ]
        speedups = [
            record["speedup"]
            for record in correct_records
            if record["speedup"] is not None
        ]
        metrics[f"{prefix}/median_speedup_correct"] = (
            float(statistics.median(speedups)) if speedups else 0.0
        )
        for family_name, predicate in (
            ("elementwise", lambda family: family.startswith("elementwise")),
            ("reduction", lambda family: family.startswith("row")),
        ):
            family_records = [
                record for record in records if predicate(record["family"])
            ]
            if family_records:
                metrics[f"{prefix}/{family_name}_correct_rate"] = sum(
                    record["stage"] in ("correct", "fast")
                    for record in family_records
                ) / len(family_records)
                metrics[f"{prefix}/{family_name}_fast_rate"] = sum(
                    record["stage"] == "fast" for record in family_records
                ) / len(family_records)

        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            groups[record["task_id"]].append(record)
        zero_std = sum(
            statistics.pstdev(record["reward"] for record in group) == 0
            for group in groups.values()
        )
        metrics[f"{prefix}/zero_std_group_fraction"] = zero_std / len(groups)
        metrics[f"{prefix}/all_correct_group_fraction"] = sum(
            all(record["stage"] in ("correct", "fast") for record in group)
            for group in groups.values()
        ) / len(groups)
        metrics[f"{prefix}/all_wrong_group_fraction"] = sum(
            all(record["stage"] not in ("correct", "fast") for record in group)
            for group in groups.values()
        ) / len(groups)
        metrics[f"{prefix}/evaluator_timeout_rate"] = sum(
            record["stage"] == "timeout" for record in records
        ) / count
        metrics[f"{prefix}/evaluator_crash_count"] = float(
            sum(record["stage"] == "evaluator_crash" for record in records)
        )
        metrics[f"{prefix}/evaluator_error_count"] = float(
            sum(record["stage"] == "error" for record in records)
        )
        metrics[f"{prefix}/evaluator_timing_error_count"] = float(
            sum("timing_error" in record for record in records)
        )
        return metrics

    def format_reward(
        self,
        completions: list[Any],
        task_json: list[str],
        task_id: list[str],
        family: list[str],
        split: list[str],
        trainer_state: Any = None,
        **kwargs: Any,
    ) -> list[float]:
        records = self._ensure_records(
            completions, task_json, task_id, family, split, trainer_state
        )
        return [record["format_reward"] for record in records]

    def correctness_reward(
        self,
        completions: list[Any],
        task_json: list[str],
        task_id: list[str],
        family: list[str],
        split: list[str],
        trainer_state: Any = None,
        **kwargs: Any,
    ) -> list[float]:
        records = self._ensure_records(
            completions, task_json, task_id, family, split, trainer_state
        )
        return [record["correctness_reward"] for record in records]

    def speed_reward(
        self,
        completions: list[Any],
        task_json: list[str],
        task_id: list[str],
        family: list[str],
        split: list[str],
        trainer_state: Any = None,
        log_extra: Any = None,
        log_metric: Any = None,
        **kwargs: Any,
    ) -> list[float]:
        records = self._ensure_records(
            completions, task_json, task_id, family, split, trainer_state
        )
        self._finalize_batch(records, log_extra=log_extra, log_metric=log_metric)
        return [record["speed_reward"] for record in records]

    def on_train_step(self, step: int) -> dict[str, float]:
        if step == self.last_scheduled_step:
            return {}
        self.schedule.observe(step, self.last_train_records)
        self.last_train_records = []
        self.last_scheduled_step = step
        metrics = self.last_train_metrics
        self.last_train_metrics = {}
        return metrics

    def begin_validation(self) -> None:
        self.validation_records = []

    def validation_correct_rate(self) -> float:
        if not self.validation_records:
            raise RuntimeError("validation produced no scored completions")
        return sum(
            record["stage"] in ("correct", "fast")
            for record in self.validation_records
        ) / len(self.validation_records)

    def write_review_table(self, step: int) -> None:
        training_samples = [record for record in self.history if record["split"] == "train"]
        failures = [
            record
            for record in training_samples
            if record["stage"] not in ("correct", "fast")
        ]
        rng = random.Random(self.config["seed"] + step)
        selected = sorted(
            training_samples,
            key=lambda record: record["reward"],
            reverse=True,
        )[: self.config["review_top_count"]]
        selected += rng.sample(
            failures, min(len(failures), self.config["review_failure_count"])
        )
        if not selected:
            return
        review_dir = self.output_dir / "reviews"
        review_dir.mkdir(parents=True, exist_ok=True)
        destination = review_dir / f"step-{step:06d}.html"
        rows = []
        for record in selected:
            rows.append(
                "<tr>"
                f"<td>{html.escape(record['task_id'])}</td>"
                f"<td>{html.escape(record['family'])}</td>"
                f"<td>{html.escape(record['stage'])}</td>"
                f"<td>{record['reward']:.3f}</td>"
                f"<td>{record['speedup'] if record['speedup'] is not None else ''}</td>"
                f"<td><pre>{html.escape(record['completion'])}</pre></td>"
                "</tr>"
            )
        destination.write_text(
            "<!doctype html><meta charset='utf-8'><table><thead><tr>"
            "<th>Task</th><th>Family</th><th>Stage</th><th>Reward</th>"
            "<th>Speedup</th><th>Completion</th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table>\n",
            encoding="utf-8",
        )

    def close(self) -> None:
        self.evaluator.close()


class TrainingGuard:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config["stopping"]
        self.rewards: deque[float] = deque(maxlen=3)
        self.validation_rates: deque[float] = deque(maxlen=2)
        self.clipped_ratios: deque[float] = deque(maxlen=3)
        self.lengths: deque[float] = deque(maxlen=4)
        self.timeout_rates: deque[float] = deque(maxlen=3)
        self.zero_std_rates: deque[float] = deque(maxlen=20)
        self.stop_reason: str | None = None

    def on_reward_batch(self, metrics: dict[str, float], control: Any) -> None:
        zero_std = metrics.get("kernelwright/train/zero_std_group_fraction")
        if zero_std is not None:
            self.zero_std_rates.append(zero_std)
            if (
                len(self.zero_std_rates) >= 5
                and statistics.mean(self.zero_std_rates)
                >= self.config["max_zero_std_fraction"]
            ):
                self.stop_reason = "zero-reward-variance group fraction approached one"
        timeout_rate = metrics.get("kernelwright/train/evaluator_timeout_rate")
        if timeout_rate is not None:
            self.timeout_rates.append(timeout_rate)
            if timeout_rate > self.config["max_evaluator_timeout_rate"]:
                self.stop_reason = "evaluator timeout rate exceeded its limit"
        if len(self.timeout_rates) == self.timeout_rates.maxlen and all(
            left < right
            for left, right in zip(self.timeout_rates, list(self.timeout_rates)[1:])
        ):
            self.stop_reason = "evaluator timeout rate climbed for three logs"
        self._stop_if_needed(control)

    def on_log(self, logs: dict[str, Any], control: Any) -> None:
        loss = logs.get("loss")
        if loss is not None and not math.isfinite(float(loss)):
            self.stop_reason = "loss became NaN or infinite"
        reward = logs.get("reward")
        if reward is not None:
            self.rewards.append(float(reward))
        validation = logs.get("eval_correct_rate")
        if validation is not None:
            self.validation_rates.append(float(validation))
        clipped = logs.get("completions/clipped_ratio")
        if clipped is not None:
            self.clipped_ratios.append(float(clipped))
            if float(clipped) >= self.config["max_clipped_ratio"]:
                self.stop_reason = "completion clipped_ratio exceeded its limit"
        length = logs.get("completions/mean_length")
        if length is not None:
            self.lengths.append(float(length))
            if float(length) < self.config["min_completion_length"]:
                self.stop_reason = "mean completion length collapsed"
        kl = logs.get("kl")
        if kl is not None and float(kl) > self.config["max_kl"]:
            self.stop_reason = "KL exceeded its limit"
        if (
            len(self.rewards) == self.rewards.maxlen
            and len(self.validation_rates) == self.validation_rates.maxlen
            and self.rewards[-1] > self.rewards[0]
            and self.validation_rates[-1] <= self.validation_rates[0]
        ):
            self.stop_reason = "training reward rose while validation correctness did not"
        if len(self.clipped_ratios) == self.clipped_ratios.maxlen and all(
            left < right
            for left, right in zip(self.clipped_ratios, list(self.clipped_ratios)[1:])
        ):
            self.stop_reason = "completion clipped_ratio climbed for three logs"
        if len(self.lengths) == self.lengths.maxlen and all(
            left < right for left, right in zip(self.lengths, list(self.lengths)[1:])
        ):
            self.stop_reason = "mean completion length climbed for four logs"
        self._stop_if_needed(control)

    def _stop_if_needed(self, control: Any) -> None:
        if self.stop_reason:
            print(f"Stopping GRPO run: {self.stop_reason}", flush=True)
            control.should_training_stop = True


def _runtime_metadata(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    import torch
    import triton

    from kernel_bakeoff2 import TRITON_API_GUIDANCE

    train_tasks, validation_tasks, _ = _task_splits(config)
    git_hash = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    git_status = subprocess.run(
        ["git", "status", "--short"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.splitlines()
    try:
        vllm_version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        vllm_version = "not-installed"
    return {
        "config": config,
        "config_path": str(config_path),
        "git_hash": git_hash,
        "git_status": git_status,
        "trl": importlib.metadata.version("trl"),
        "vllm": vllm_version,
        "torch": torch.__version__,
        "triton": triton.__version__,
        "gpu": torch.cuda.get_device_name(torch.cuda.current_device()),
        "seed": config["seed"],
        "task_splits": {
            "train": [task["id"] for task in train_tasks],
            "validation": [task["id"] for task in validation_tasks],
        },
        "prompt_templates": {
            "base": PROMPT,
            "worked_example": ONESHOT,
            "row_example": ONESHOT_ROW,
            "api_guidance_not_used": TRITON_API_GUIDANCE,
        },
        "evaluator_sha256": hashlib.sha256(
            (ROOT / "kernel_bakeoff2.py").read_bytes()
        ).hexdigest(),
        "training_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def run_check(config: dict[str, Any]) -> None:
    train, validation, test = _task_splits(config)
    print(
        json.dumps(
            {
                "model": config["model"],
                "train_tasks": len(train),
                "validation_tasks": len(validation),
                "heldout_family_test_tasks": len(test),
                "num_generations": config["num_generations"],
                "max_steps": config["max_steps"],
                "timing_margin_calibrated": config["timing_margin"] is not None,
                "execution": "configuration check only; no generation, scoring, or training",
            },
            indent=2,
        )
    )


def run_calibration(config: dict[str, Any], config_path: Path) -> None:
    train, _, _ = _task_splits(config)
    evaluator = GrpoEvaluatorPool(config["evaluator_workers"])
    try:
        margin = evaluator.calibrate(
            train[0],
            config["calibration_repeats"],
            config["calibration_timeout_seconds"],
        )
    finally:
        evaluator.close()
    config["timing_margin"] = margin
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Calibrated timing_margin={margin:.6f}; updated {config_path}")


def _build_trainer_config(
    config: dict[str, Any], output_dir: Path, service: RewardService
) -> tuple[Any, Any, Any]:
    import importlib.metadata
    import torch
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    installed_trl = importlib.metadata.version("trl")
    if installed_trl != config["trl_version"]:
        raise RuntimeError(
            f"expected trl=={config['trl_version']}, found trl=={installed_trl}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("GRPO training requires a CUDA GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("configured bf16 training is unsupported by this GPU")
    if config["timing_margin"] is None:
        raise RuntimeError(
            "calibrate timing_margin before training; run --mode calibrate first"
        )
    if int(__import__("os").environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("this script currently supports one training process only")

    # Keep one full 8-completion prompt group in each effective batch.
    training_args = GRPOConfig(
        output_dir=str(output_dir),
        run_name=config["run_name"],
        max_steps=config["max_steps"],
        per_device_train_batch_size=config["num_generations"],
        per_device_eval_batch_size=config["num_generations"],
        gradient_accumulation_steps=1,
        generation_batch_size=config["num_generations"],
        num_generations=config["num_generations"],
        num_generations_eval=config["num_generations"],
        temperature=config["temperature"],
        loss_type="dapo",
        scale_rewards="batch",
        mask_truncated_completions=True,
        max_completion_length=config["max_completion_length"],
        beta=config["beta"],
        learning_rate=config["learning_rate"],
        bf16=True,
        gradient_checkpointing=True,
        model_init_kwargs={"dtype": "bfloat16"},
        eval_strategy="steps",
        eval_steps=config["eval_steps"],
        save_strategy="steps",
        save_steps=config["save_steps"],
        save_total_limit=config["save_total_limit"],
        load_best_model_at_end=True,
        metric_for_best_model="eval_correct_rate",
        greater_is_better=True,
        remove_unused_columns=False,
        logging_steps=1,
        report_to=[],
        seed=config["seed"],
    )
    lora = LoraConfig(
        r=config["lora"]["r"],
        lora_alpha=config["lora"]["alpha"],
        lora_dropout=config["lora"]["dropout"],
        target_modules=config["lora"]["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    class KernelwrightCallback(TrainerCallback):
        def __init__(self, service: RewardService, guard: TrainingGuard) -> None:
            self.service = service
            self.guard = guard

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            metrics = self.service.on_train_step(state.global_step)
            self.guard.on_reward_batch(metrics, control)
            if (
                state.global_step > 0
                and state.global_step % config["review_every_steps"] == 0
            ):
                self.service.write_review_table(state.global_step)
            return control

        def on_log(
            self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any
        ) -> Any:
            self.guard.on_log(logs or {}, control)
            return control

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            checkpoint.mkdir(parents=True, exist_ok=True)
            (checkpoint / "kernelwright_schedule.json").write_text(
                json.dumps(self.service.schedule.state_dict(), indent=2) + "\n",
                encoding="utf-8",
            )
            return control

    class KernelGRPOTrainer(GRPOTrainer):
        def evaluate(
            self,
            eval_dataset: Any = None,
            ignore_keys: Any = None,
            metric_key_prefix: str = "eval",
        ) -> dict[str, float]:
            service.begin_validation()
            metrics = super().evaluate(
                eval_dataset=eval_dataset,
                ignore_keys=ignore_keys,
                metric_key_prefix=metric_key_prefix,
            )
            correct_rate = service.validation_correct_rate()
            metrics["eval_correct_rate"] = correct_rate
            self.log({"eval_correct_rate": correct_rate})
            return metrics

    return training_args, lora, (KernelwrightCallback, KernelGRPOTrainer)


def run_training(config: dict[str, Any], config_path: Path, resume: str | None) -> None:
    from datasets import Dataset
    from transformers import AutoTokenizer

    train_tasks, validation_tasks, _ = _task_splits(config)
    output_dir = _resolve_path(config["output_dir"])
    if output_dir.exists() and any(output_dir.iterdir()) and resume is None:
        raise FileExistsError(
            f"output directory is not empty; pass --resume-checkpoint to continue: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    train_rows = [_row_for_task(task, "train") for task in train_tasks]
    validation_rows = [_row_for_task(task, "validation") for task in validation_tasks]
    train_dataset = Dataset.from_list(train_rows)
    validation_dataset = Dataset.from_list(validation_rows)

    service = RewardService(config, output_dir)
    guard = TrainingGuard(config)
    try:
        if resume is not None:
            schedule_path = Path(resume) / "kernelwright_schedule.json"
            if not schedule_path.is_file():
                raise FileNotFoundError(
                    f"checkpoint has no reward schedule state: {schedule_path}"
                )
            service.schedule.load_state_dict(
                json.loads(schedule_path.read_text(encoding="utf-8"))
            )
        training_args, lora, trainer_types = _build_trainer_config(
            config, output_dir, service
        )
        metadata = _runtime_metadata(config, config_path)
        (output_dir / "run_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        (output_dir / "config.json").write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf-8"
        )
        callback_type, trainer_type = trainer_types
        tokenizer = AutoTokenizer.from_pretrained(config["model"])
        callback = callback_type(service, guard)
        trainer = trainer_type(
            model=config["model"],
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=validation_dataset,
            processing_class=tokenizer,
            reward_funcs=[
                service.format_reward,
                service.correctness_reward,
                service.speed_reward,
            ],
            peft_config=lora,
            callbacks=[callback],
        )
        trainer.train(resume_from_checkpoint=resume)
        best_dir = output_dir / "best-validation"
        trainer.save_model(str(best_dir))
        tokenizer.save_pretrained(best_dir)
        (output_dir / "final_schedule.json").write_text(
            json.dumps(service.schedule.state_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Saved best-validation adapter to {best_dir}")
        if guard.stop_reason:
            print(f"Run stopped by guard: {guard.stop_reason}")
    finally:
        service.close()


def run_test(config: dict[str, Any], adapter_path: str | None) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _, _, test_tasks = _task_splits(config)
    if config["timing_margin"] is None:
        raise RuntimeError("calibrate timing_margin before the held-out-family test")
    output_dir = _resolve_path(config["output_dir"])
    result_path = output_dir / "test_evaluation.json"
    started_path = output_dir / "test_evaluation.started.json"
    if result_path.exists() or started_path.exists():
        raise FileExistsError(
            f"held-out-family test was already attempted in {output_dir}; refusing to touch test again"
        )
    adapter_dir = Path(adapter_path).resolve() if adapter_path else output_dir / "best-validation"
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"adapter directory does not exist: {adapter_dir}")
    if not torch.cuda.is_available():
        raise RuntimeError("held-out-family evaluation requires a CUDA GPU")
    schedule_path = output_dir / "final_schedule.json"
    if not schedule_path.is_file():
        raise FileNotFoundError(
            f"training schedule state is missing: {schedule_path}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    model = AutoModelForCausalLM.from_pretrained(
        config["model"], torch_dtype=dtype, device_map="cuda"
    )
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    started_path.write_text(
        json.dumps({"adapter": str(adapter_dir), "seed": config["seed"]}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for task in test_tasks:
            prompt = _row_for_task(task, "test")["prompt"]
            prompt_text = tokenizer.apply_chat_template(
                prompt, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
            generated = model.generate(
                **inputs,
                do_sample=True,
                temperature=config["temperature"],
                max_new_tokens=config["max_completion_length"],
                num_return_sequences=config["num_generations"],
                pad_token_id=tokenizer.eos_token_id,
            )
            prompt_length = inputs["input_ids"].shape[1]
            for sequence in generated:
                rows.append(
                    {
                        "task_json": json.dumps(task, separators=(",", ":")),
                        "task_id": task["id"],
                        "family": task["family"],
                        "split": "test",
                        "completion": tokenizer.decode(
                            sequence[prompt_length:], skip_special_tokens=True
                        ),
                    }
                )

    service = RewardService(config, output_dir)
    try:
        service.schedule.load_state_dict(
            json.loads(schedule_path.read_text(encoding="utf-8"))
        )
        records = service._score_rows(rows, step=config["max_steps"])
        for record in records:
            record["format_reward"] = (
                0.05 * service.schedule.partial_weight
                if record["stage"] == "error"
                else 0.0
            )
            record["correctness_reward"] = (
                0.15 * service.schedule.partial_weight
                if record["stage"] == "wrong"
                else 1.0
                if record["stage"] in ("correct", "fast")
                else 0.0
            )
            speedup = record["speedup"]
            record["speed_reward"] = 0.0
            if (
                record["stage"] in ("correct", "fast")
                and speedup is not None
                and service.schedule.speed_weight > 0
            ):
                threshold = 1.0 + config["timing_margin"]
                raw = (math.log(speedup) - math.log(threshold)) / math.log(2.0)
                record["speed_reward"] = (
                    service.schedule.speed_weight
                    * 0.5
                    * min(1.0, max(0.0, raw))
                )
            record["reward"] = sum(
                record[name]
                for name in ("format_reward", "correctness_reward", "speed_reward")
            )
        correct = sum(record["stage"] in ("correct", "fast") for record in records)
        speedups = [
            record["speedup"]
            for record in records
            if record["stage"] in ("correct", "fast") and record["speedup"] is not None
        ]
        result = {
            "adapter": str(adapter_dir),
            "test_task_count": len(test_tasks),
            "sample_count": len(records),
            "correct_rate": correct / len(records),
            "median_speedup_among_correct": statistics.median(speedups)
            if speedups
            else None,
            "stage_counts": {
                stage: sum(record["stage"] == stage for record in records)
                for stage in STAGES
            },
            "samples": records,
        }
        result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        with service.sample_log.open("a", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Recorded held-out-family evaluation once at {result_path}")
    finally:
        service.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/grpo_qwen2_5_coder_3b.json")
    parser.add_argument(
        "--mode", choices=("check", "calibrate", "train", "test"), default="check"
    )
    parser.add_argument("--resume-checkpoint")
    parser.add_argument("--adapter")
    args = parser.parse_args()
    config, config_path = load_config(args.config)
    if args.mode == "check":
        run_check(config)
    elif args.mode == "calibrate":
        run_calibration(config, config_path)
    elif args.mode == "train":
        run_training(config, config_path, args.resume_checkpoint)
    elif args.mode == "test":
        run_test(config, args.adapter)


if __name__ == "__main__":
    main()
