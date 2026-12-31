#!/usr/bin/env python3
"""Generate vLLM bake-off samples on Modal GPUs."""

import json
import os
import time
from pathlib import Path

import modal

MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
MAX_CONTAINERS = 2
DEFAULT_BUDGET_HOURS = 3.0

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.36.0", "vllm-bnb-plugin==0.0.3")
)

app = modal.App("kernelwright-phase2-generate")
_llm = None
_llm_config = None


@app.function(
    image=image,
    gpu="A10",
    cpu=4,
    memory=16384,
    max_containers=MAX_CONTAINERS,
    timeout=3600,
)
def generate_task(item):
    global _llm, _llm_config

    if time.time() >= item["deadline"]:
        return {"task_id": item["task"]["id"], "skipped": True}

    from vllm import LLM, SamplingParams

    config = item["config"]
    config_key = tuple(config[name] for name in (
        "model",
        "tokenizer",
        "dtype",
        "quantization",
        "max_model_len",
        "max_num_seqs",
        "gpu_memory_utilization",
        "enforce_eager",
    ))
    if _llm is None:
        import torch
        import vllm

        print(
            f"loading {config['model']} with torch {torch.__version__}, "
            f"vLLM {vllm.__version__}",
            flush=True,
        )
        _llm = LLM(
            model=config["model"],
            tokenizer=config["tokenizer"],
            dtype=config["dtype"],
            quantization=config["quantization"],
            max_model_len=config["max_model_len"],
            max_num_seqs=config["max_num_seqs"],
            gpu_memory_utilization=config["gpu_memory_utilization"],
            enforce_eager=config["enforce_eager"],
        )
        _llm_config = config_key
    elif _llm_config != config_key:
        raise ValueError("one Modal container cannot mix vLLM model configurations")

    samples = item["samples"]
    params = [
        SamplingParams(
            temperature=config["temp"],
            seed=sample,
            max_tokens=config["num_predict"],
        )
        for sample in samples
    ]
    outputs = _llm.generate(
        [item["task"]["prompt"]] * len(samples),
        params,
        use_tqdm=False,
    )
    if len(outputs) != len(samples):
        raise RuntimeError(
            f"vLLM returned {len(outputs)} outputs for {len(samples)} requests"
        )
    return {
        "task_id": item["task"]["id"],
        "samples": samples,
        "texts": [output.outputs[0].text for output in outputs],
    }


def save_json(path, data):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary, path)


@app.local_entrypoint()
def main(
    config_path: str = "results/phase2-vllm-api-guide/vllm_generation.json",
    out: str = "results/phase2-modal-vllm-api-guide",
    budget_hours: float = DEFAULT_BUDGET_HOURS,
):
    if budget_hours <= 0:
        raise ValueError("budget_hours must be positive")

    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    required = (
        "model",
        "tokenizer",
        "dtype",
        "quantization",
        "max_model_len",
        "max_num_seqs",
        "gpu_memory_utilization",
        "enforce_eager",
        "temp",
        "num_predict",
        "n",
        "tasks",
    )
    missing = [name for name in required if name not in config]
    if missing:
        raise ValueError(f"generation config is missing fields: {', '.join(missing)}")
    if config["model"] != MODEL:
        raise ValueError(f"expected model {MODEL}, got {config['model']}")
    if config["n"] < 1 or not config["tasks"]:
        raise ValueError("generation config must contain tasks and positive n")

    output_dir = Path(out)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_config = dict(config)
    saved_config["out"] = str(output_dir.resolve())
    saved_config["execution_backend"] = "modal"
    save_json(output_dir / "vllm_generation.json", saved_config)

    work = []
    for task in config["tasks"]:
        task_dir = output_dir / task["id"]
        task_dir.mkdir(parents=True, exist_ok=True)
        samples = [
            sample
            for sample in range(config["n"])
            if not (task_dir / f"{sample}.txt").is_file()
        ]
        if samples:
            work.append({"task": task, "samples": samples, "config": config})

    deadline = time.time() + budget_hours * 3600
    for item in work:
        item["deadline"] = deadline
    print(
        f"generating {len(work)} task groups ({len(config['tasks'])} total), "
        f"{config['n']} samples each, up to {MAX_CONTAINERS} A10 workers; "
        f"{budget_hours:.2f} hour budget",
        flush=True,
    )

    failures = []
    completed = 0
    for result in generate_task.map(
        work, order_outputs=False, return_exceptions=True
    ):
        if isinstance(result, Exception):
            failures.append(result)
            print(f"worker failed: {result}", flush=True)
            continue
        if result.get("skipped"):
            continue

        task_dir = output_dir / result["task_id"]
        for sample, text in zip(result["samples"], result["texts"]):
            path = task_dir / f"{sample}.txt"
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text(text, encoding="utf-8")
            os.replace(temporary, path)
        completed += 1
        print(
            f"generated task groups: {completed}/{len(work)} "
            f"({sum(1 for _ in output_dir.glob('*/[0-9]*.txt'))}/"
            f"{len(config['tasks']) * config['n']} responses)",
            flush=True,
        )

    expected = len(config["tasks"]) * config["n"]
    actual = sum(1 for _ in output_dir.glob("*/[0-9]*.txt"))
    if failures or actual != expected:
        raise RuntimeError(
            f"generation incomplete: {actual}/{expected} responses saved; "
            f"{len(failures)} worker calls failed. Re-run to resume."
        )
    print(f"saved {actual} responses to {output_dir}", flush=True)
