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

Generated tasks, samples, and bake-off results are ignored by Git.

## Tests

```powershell
uv run python -m unittest discover -s tests
```
