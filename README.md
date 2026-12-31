# kernelwright

## Generate the phase 2 taskset

From the repository root, run in PowerShell:

```powershell
uv run python tasks\generate.py --pool-size 400 --seed 20261230
```

This writes `tasks/generated/candidate_tasks.json`. The taskset contains composed
elementwise candidates, row reductions, and held-out multi-pass row operations.
Each task records its reference expression, input count, test shapes, tolerance,
family, and split. Composed tasks with the same primitive signature stay in the
same split.

## Run the phase 2 bake-off

For Ollama, with CUDA-enabled PyTorch and Triton installed:

```powershell
uv run python kernel_bakeoff2.py --tasks tasks\generated\candidate_tasks.json --families elementwise_composed,row_reduction --split train --n 16 --oneshot --model Qwen2.5-Coder:latest --out results\phase2_bakeoff
```

For vLLM from WSL, with the model, vLLM BitsAndBytes plugin, CUDA-enabled
PyTorch, and Triton available in the WSL environment:

```bash
cd /mnt/c/kernelwright
mkdir -p "$HOME/kernelwright-results"
PYTHONPATH=/mnt/c/kernelwright/src \
  "$HOME/.venvs/kernelwright-vllm/bin/python" kernel_bakeoff2.py \
  --tasks tasks/generated/candidate_tasks.json \
  --families elementwise_composed,row_reduction \
  --split train --n 16 --oneshot --backend vllm \
  --model Qwen/Qwen2.5-Coder-3B-Instruct \
  --tokenizer Qwen/Qwen2.5-Coder-3B-Instruct \
  --quantization bitsandbytes --max-model-len 2048 --max-num-seqs 16 \
  --gpu-memory-utilization 0.90 \
  --out "$HOME/kernelwright-results/phase2-vllm"
```

The vLLM path batches samples per task, exits the generation worker, then scores
the saved kernels so vLLM releases GPU memory before evaluation. BitsAndBytes
quantization here is not identical to Ollama's Q4_K_M model.

For a prompt A/B on the selected mixed training tasks, the baseline arm is
already saved in `results/phase2-vllm`. The guided-arm prompt and sampling
configuration, with API guidance before the worked example, are saved in
`results/phase2-vllm-api-guide-corrected/vllm_generation.json`. Generate the
complete guided arm on Modal:

```powershell
uv run modal run modal_generate.py --config-path results\phase2-vllm-api-guide-corrected\vllm_generation.json --out results\phase2-modal-vllm-api-guide-corrected --budget-hours 3
```

The generator uses two A10 workers, the same vLLM/quantization and sampling
settings as the local baseline, and checkpoints each completed task group.
Re-running the command resumes missing samples. The initial local and Modal
attempts with the guidance appended after the worked example are preserved in
their separate output directories and are not part of the corrected arm.
Score the corrected Modal arm:

```powershell
uv run modal run modal_score.py --tasks tasks\generated\train_tasks.json --samples results\phase2-modal-vllm-api-guide-corrected --out results\phase2-modal-api-guide-corrected\results.json --n 16 --budget-hours 0.75
```

The approved 3B checkpoint completed a one-task, 16-sample end-to-end smoke on
the current WSL RTX 4050 (6 GB): all 16 responses were parsed, but 0/16 kernels
were correct on that task. This is a plumbing check, not the train-set base
rate. The original 7B checkpoint could not allocate KV-cache blocks on this GPU.

For Ollama results, select training tasks whose measured correct rate is between
10% and 90%:

```powershell
uv run python tasks\select_mixed.py --tasks tasks\generated\candidate_tasks.json --results results\phase2_bakeoff\results.json --output tasks\generated\train_tasks.json --samples 16
```

For vLLM results, run the selector in WSL so the output path stays under
`$HOME`:

```bash
cd /mnt/c/kernelwright
PYTHONPATH=/mnt/c/kernelwright/src \
  "$HOME/.venvs/kernelwright-vllm/bin/python" tasks/select_mixed.py \
  --tasks tasks/generated/candidate_tasks.json \
  --results "$HOME/kernelwright-results/phase2-vllm/results.json" \
  --output tasks/generated/train_tasks.json --samples 16
```

## Score saved samples on Modal

If vLLM generation is complete but local scoring is too slow, copy the saved
sample directories into `results\phase2-vllm-input` (the scorer reads the
`<task-id>\<sample>.txt` files). Then run from PowerShell:

```powershell
modal run modal_score.py --tasks tasks\generated\candidate_tasks.json --samples results\phase2-vllm-input --out results\phase2-modal-a10\results.json --budget-hours 2.75
```

The scorer uses up to eight A10 containers in parallel and stops starting
samples after the configured budget window. Each sample still uses the
bake-off's 90-second per-kernel timeout. It writes resumable checkpoints to
`results\phase2-modal-a10\results.json.partial`; rerunning the same command
skips task groups that already completed.

To check the cloud image and evaluator on one saved response first, add
`--task-id ew_0000 --n 1 --out results\phase2-modal-a10-smoke\results.json --budget-hours 0.1`.

Generated tasksets, samples, and bake-off results are tracked in Git.

## Tests

```powershell
uv run python -m unittest discover -s tests
```

The evaluator's `--timing-margin` option sets the minimum speedup required for
the `fast` stage; the default remains `1.0`. Evaluator tests cover poisoned
outputs, incorrect math and masks, missing kernel launches, and wrapper calls
to Torch math or the reference. CUDA-dependent evaluator tests skip when CUDA
is unavailable.
