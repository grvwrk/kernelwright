# Kernelwright

Kernelwright studies whether a small code model can produce correct and fast
Triton kernels, and prepares a GRPO fine-tuning pilot using the existing
evaluation harness.

## Current status

- **Phase 2 generation and evaluation are complete.** The baseline run scored
  5,280 saved responses across 330 training tasks; 953 were labeled `correct`
  or `fast` (18.05%).
- **The prompt A/B is complete.** On the same 122 selected tasks and 16 samples
  per task, baseline A was fast-or-correct on 814/1,952 responses (41.70%).
  Corrected guidance B reached 717/1,952 (36.73%), so the guidance was not
  promoted. The generation hardware differed between the arms. See
  [project_writeup.tex](project_writeup.tex) for the analysis and limitations.
- **GRPO is prepared, not run.** The pilot targets
  `Qwen/Qwen2.5-Coder-3B-Instruct`; no GRPO calibration, training, or final
  held-out test has been run.

Do not repeat Phase 2 generation or scoring. Do not start GRPO calibration,
training, or testing without explicit approval.

## Data and results

`tasks/generated/candidate_tasks.json` contains 412 tasks: 322 composed
elementwise and 8 row-reduction training tasks, 78 held-out-structure tasks,
and 4 held-out multi-pass-row tasks. The selected
`tasks/generated/train_tasks.json` contains 122 mixed-difficulty training tasks
plus the 78 and 4 held-out tasks. GRPO selects separate deterministic subsets
from those splits.

Generated samples, tasksets, and evaluation results are tracked in Git. Python
cache files are ignored. The main result locations are:

- `results/phase2-vllm/`: baseline generated responses and metadata.
- `results/phase2-modal-a10/`: baseline evaluation results.
- `results/phase2-modal-vllm-api-guide-corrected/` and
  `results/phase2-modal-api-guide-corrected/`: corrected guided-arm responses
  and evaluation results.
- `project_writeup.tex`: full experiment methods, results, and caveats.

Phase 2 run commands are intentionally omitted here so completed generation
and scoring are not mistaken for current next steps. The historical commands
and artifacts are described in the write-up.

## GRPO pilot

The pilot config is
[`configs/grpo_qwen2_5_coder_3b.json`](configs/grpo_qwen2_5_coder_3b.json).
It selects 16 training tasks and 16 held-out-structure validation tasks from
the selected taskset; the four held-out-family tasks are reserved for a
one-time final test. It uses the existing one-shot worked-example prompt and
has no SFT warm-up.

The script uses TRL 1.21.0 with LoRA. Rewards give partial credit for valid
kernels that error or produce wrong output, full correctness credit, and a
staged speed bonus. The timing margin is `null` until calibrated. The config
and [src/kernelwright/grpo.py](src/kernelwright/grpo.py) are pilot scaffolding,
not evidence of a completed training run.

GRPO setup requires a Linux CUDA environment. Install a compatible CUDA build
of PyTorch before the pinned training dependencies:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0"
python -m pip install -r requirements-grpo.txt
```

The following check validates the config and task splits only; it does not
generate completions, evaluate kernels, or train:

```powershell
uv run python src\kernelwright\grpo.py --mode check
```

The GRPO CLI also has calibration, training, and held-out test modes. Each
performs GPU work; none should be run without explicit approval. Calibration
measures eager-reference timing noise, training generates and evaluates
completions, and the final test evaluates the reserved held-out tasks.

## Safe local checks

These focused tests do not generate model samples or run kernel evaluation:

```powershell
uv run python -m unittest discover -s tests -p test_grpo.py
uv run python -m unittest discover -s tests -p test_taskset.py
```

`test_evaluator.py` includes CUDA-dependent evaluator tests that execute
kernels when CUDA is available; avoid running that test file unless kernel
evaluation is intended.
