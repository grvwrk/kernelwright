#!/usr/bin/env python3
"""Score saved bake-off samples in parallel on Modal GPUs."""

import json
import os
import tempfile
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
BAKEOFF_SCRIPT = ROOT / "kernel_bakeoff2.py"
SOURCE_PACKAGE = ROOT / "src" / "kernelwright"
MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
SAMPLES_PER_TASK = 16
MAX_CONTAINERS = 8
DEFAULT_BUDGET_HOURS = 2.75

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.14.0", "triton==3.8.0")
    .add_local_file(str(BAKEOFF_SCRIPT), remote_path="/root/kernel_bakeoff2.py")
    .add_local_dir(str(SOURCE_PACKAGE), remote_path="/root/kernelwright")
)

app = modal.App("kernelwright-phase2-score")


@app.function(
    image=image,
    gpu="A10",
    cpu=2,
    memory=8192,
    max_containers=MAX_CONTAINERS,
    timeout=3600,
)
def score_task(item):
    import sys

    sys.path.insert(0, "/root")
    from kernel_bakeoff2 import extract_code, score, static_check

    task = item["task"]
    task_id = task["id"]
    deadline = item["deadline"]
    output = []

    with tempfile.TemporaryDirectory(prefix=f"kw-{task_id}-") as workdir:
        for sample, text in enumerate(item["texts"]):
            code = extract_code(text)
            if time.time() >= deadline:
                result = {
                    "stage": "budget_exhausted",
                    "msg": "scoring budget window ended before this sample",
                    "speedup": None,
                }
            elif code is None:
                result = {
                    "stage": "no_code",
                    "msg": "no code block, response starts: " + repr(text[:50]),
                    "speedup": None,
                }
            else:
                code_path = os.path.join(workdir, f"{sample}.py")
                with open(code_path, "w", encoding="utf-8") as file:
                    file.write(
                        "import torch\nimport triton\n"
                        "import triton.language as tl\n\n"
                        + code
                        + "\n"
                    )
                bad = static_check(code)
                if bad:
                    result = {"stage": "static_fail", "msg": bad, "speedup": None}
                else:
                    result = score(code_path, task, 90)

            result.update(
                op=task_id,
                task_id=task_id,
                family=task["family"],
                backend="vllm",
                model=MODEL,
                sample=sample,
            )
            output.append(result)

    return output


def save_json(path, data):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary, path)


@app.local_entrypoint()
def main(
    tasks: str = "tasks/generated/candidate_tasks.json",
    samples: str = "results/phase2-vllm-input",
    out: str = "results/phase2-modal-a10/results.json",
    n: int = SAMPLES_PER_TASK,
    budget_hours: float = DEFAULT_BUDGET_HOURS,
    task_id: str = "",
):
    task_data = json.loads(Path(tasks).read_text(encoding="utf-8"))
    selected = [
        task
        for task in task_data["tasks"]
        if task["split"] == "train"
        and task["family"] in ("elementwise_composed", "row_reduction")
    ]
    if task_id:
        selected = [task for task in selected if task["id"] == task_id]
    if not selected:
        raise ValueError("no train elementwise_composed or row_reduction tasks found")
    if n < 1:
        raise ValueError("n must be positive")
    if budget_hours <= 0:
        raise ValueError("budget_hours must be positive")

    samples_dir = Path(samples)
    work = []
    for task in selected:
        texts = []
        for sample in range(n):
            sample_path = samples_dir / task["id"] / f"{sample}.txt"
            if not sample_path.is_file():
                raise FileNotFoundError(f"missing saved response: {sample_path}")
            texts.append(sample_path.read_text(encoding="utf-8"))
        work.append({"task": task, "texts": texts})

    output_path = Path(out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = output_path.with_name(output_path.name + ".partial")
    task_ids = {task["id"] for task in selected}
    existing = []
    if partial_path.is_file():
        existing = json.loads(partial_path.read_text(encoding="utf-8"))
    results_by_sample = {
        (result["task_id"], result["sample"]): result
        for result in existing
        if result.get("task_id") in task_ids and result.get("sample", -1) < n
    }
    done_tasks = {
        task_id
        for task_id in task_ids
        if all(
            (task_id, sample) in results_by_sample
            and results_by_sample[(task_id, sample)]["stage"] != "budget_exhausted"
            for sample in range(n)
        )
    }
    pending = [item for item in work if item["task"]["id"] not in done_tasks]
    print(
        f"scoring {len(pending)} task groups ({len(selected)} total), "
        f"up to {MAX_CONTAINERS} A10 workers, "
        f"{budget_hours:.2f} hour budget",
        flush=True,
    )

    failures = []
    deadline = time.time() + budget_hours * 3600
    for item in pending:
        item["deadline"] = deadline
    for completed, result in enumerate(
        score_task.map(pending, order_outputs=False, return_exceptions=True), start=1
    ):
        if isinstance(result, Exception):
            failures.append(result)
            print(f"worker failed: {result}", flush=True)
            continue
        for row in result:
            results_by_sample[(row["task_id"], row["sample"])] = row
        save_json(partial_path, list(results_by_sample.values()))
        print(
            f"scored task groups: {completed}/{len(pending)} "
            f"({len(results_by_sample)}/{len(selected) * n} samples)",
            flush=True,
        )

    expected = len(selected) * n
    scored_count = sum(
        result["stage"] != "budget_exhausted"
        for result in results_by_sample.values()
        if result.get("task_id") in task_ids and result.get("sample", -1) < n
    )
    if failures or scored_count != expected:
        raise RuntimeError(
            f"scoring incomplete: {scored_count}/{expected} samples "
            f"saved; {len(failures)} worker calls failed. Re-run to resume."
        )

    task_order = {task["id"]: index for index, task in enumerate(selected)}
    final = sorted(
        results_by_sample.values(),
        key=lambda row: (task_order[row["task_id"]], row["sample"]),
    )
    save_json(output_path, final)
    partial_path.unlink(missing_ok=True)
    print(f"saved {len(final)} results to {output_path}", flush=True)
