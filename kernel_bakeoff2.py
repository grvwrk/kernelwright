#!/usr/bin/env python3
"""kernel bakeoff: sample triton kernels from a local ollama model and score them.

needs: ollama running with the model pulled, python env with torch (cuda) + triton.

usage:
  python kernel_bakeoff.py                          # all ops, 8 samples each
  python kernel_bakeoff.py --ops softmax,relu --n 2 # quick smoke test
  python kernel_bakeoff.py --model qwen2.5-coder:3b --temp 0.8

stages per sample:
  no_code      no code block could be extracted (or generation failed)
  static_fail  no @triton.jit, no `solution`, or no kernel launch found
  error        failed to import / compile / run
  timeout      exceeded the per-sample time limit
  wrong        ran, but output did not match the pytorch reference
  correct      matched the reference on all test shapes and seeds
  fast         correct and faster than pytorch eager on the timing shape
"""
import ast
import json
import math
import os
import re
import subprocess
import sys
import argparse
import urllib.request
from contextlib import contextmanager
from collections import Counter
from kernelwright.taskset import load_taskset

# ---------------------------------------------------------------- tasks

SHAPES = [(128, 1024), (7, 333), (256, 2048)]  # includes non-power-of-two
TIME_SHAPE = (2048, 4096)

# name: (n_inputs, expression using x and y)
OPS = {
    "relu": (1, "torch.relu(x)"),
    "gelu": (1, "torch.nn.functional.gelu(x)"),
    "silu": (1, "x * torch.sigmoid(x)"),
    "sigmoid": (1, "torch.sigmoid(x)"),
    "tanh": (1, "torch.tanh(x)"),
    "leaky_relu": (1, "torch.nn.functional.leaky_relu(x, 0.01)"),
    "clamp": (1, "torch.clamp(x, -1.0, 1.0)"),
    "squared_relu": (1, "torch.relu(x) ** 2"),
    "add": (2, "x + y"),
    "mul": (2, "x * y"),
    "axpy": (2, "2.0 * x + y"),
    "silu_mul": (2, "torch.nn.functional.silu(x) * y"),
    "row_sum": (1, "x.sum(dim=-1)"),
    "row_mean": (1, "x.mean(dim=-1)"),
    "row_max": (1, "x.max(dim=-1).values"),
    "sub_rowmax": (1, "x - x.max(dim=-1, keepdim=True).values"),
    "softmax": (1, "torch.softmax(x, dim=-1)"),
    "log_softmax": (1, "torch.log_softmax(x, dim=-1)"),
    "rmsnorm": (1, "x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)"),
    "layernorm": (1, "torch.nn.functional.layer_norm(x, (x.shape[-1],))"),
}

PROMPT = """write a triton kernel that implements this pytorch function.

```python
import torch
{ref_src}
```

requirements:
- define a @triton.jit kernel and a python function `solution({args})` that launches it and returns the output tensor
- `solution` takes the same arguments as `ref`: float32 cuda tensors of shape (rows, cols), arbitrary sizes (not only powers of two)
- import torch, triton and triton.language as tl
- do the computation inside the triton kernel, do not use torch ops for the math
- reply with a single ```python code block and nothing else"""


def legacy_task(op):
    n, expr = OPS[op]
    return {
        "id": op,
        "family": "legacy",
        "split": "train",
        "expression": expr,
        "num_inputs": n,
        "shapes": [list(shape) for shape in SHAPES],
        "rtol": 1e-3,
        "atol": 1e-3,
    }


def ref_src(task):
    if isinstance(task, str):
        task = legacy_task(task)
    args = ", ".join("xyz"[:task["num_inputs"]])
    return f"def ref({args}):\n    return {task['expression']}\n"


ONESHOT = """

for reference, here is a working example for a different function (x * 2.0 + 1.0). follow the same launch conventions:

```python
import torch
import triton
import triton.language as tl

@triton.jit
def scale_shift_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x * 2.0 + 1.0, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    scale_shift_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
```"""


ONESHOT_ROW = """

and here is a second working example, row-wise this time (min over the last dimension, one program per row):

```python
import torch
import triton
import triton.language as tl

@triton.jit
def row_min_kernel(x_ptr, out_ptr, n_cols, stride_row, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_row + cols, mask=mask, other=float("inf"))
    tl.store(out_ptr + row, tl.min(x, axis=0))

def solution(x):
    x = x.contiguous()
    n_rows, n_cols = x.shape
    out = torch.empty(n_rows, device=x.device, dtype=x.dtype)
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    row_min_kernel[(n_rows,)](x, out, n_cols, x.stride(0), BLOCK_SIZE=BLOCK_SIZE)
    return out
```"""


TRITON_API_GUIDANCE = """

Triton API guidance for the kernel:
- For tanh, import `libdevice` from `triton.language.extra.cuda` and call
  `libdevice.tanh(value)` inside the `@triton.jit` kernel. Do not use
  `tl.tanh` or `tl.math.tanh`.
- For ReLU, use `tl.maximum(value, 0.0)`; do not use `tl.relu`.
- Square a value with `value * value`; do not use `value ** 2`.
- Do not use `triton.ops`.
"""


def build_prompt(op, oneshot=False, rowwise=False, triton_api_guidance=False):
    if isinstance(op, str):
        task = legacy_task(op)
    else:
        task = op
    p = PROMPT.format(
        ref_src=ref_src(task),
        args=", ".join("xyz"[:task["num_inputs"]]),
    )
    if triton_api_guidance:
        p += TRITON_API_GUIDANCE
    if oneshot:
        p += ONESHOT
    if rowwise:
        p += ONESHOT_ROW
    return p


# ---------------------------------------------------------------- child: score one sample

def emit(stage, msg="", speedup=None):
    print("RESULT:" + json.dumps({"stage": stage, "msg": msg, "speedup": speedup}))


@contextmanager
def poison_empty_allocations(torch):
    allocators = ("empty", "empty_like", "empty_strided")
    originals = {name: getattr(torch, name) for name in allocators}

    def wrap(allocate):
        def poisoned(*args, **kwargs):
            output = allocate(*args, **kwargs)
            if output.is_floating_point():
                with torch.no_grad():
                    output.fill_(float("nan"))
            return output
        return poisoned

    try:
        for name, allocate in originals.items():
            setattr(torch, name, wrap(allocate))
        yield
    finally:
        for name, allocate in originals.items():
            setattr(torch, name, allocate)


def err_msg(e):
    detail = str(e).strip()
    lines = detail.splitlines()
    if len(lines) > 12:
        detail = "\n".join(lines[:8] + ["..."] + lines[-3:])

    prefix = f"{type(e).__name__}: "
    limit = 1600 - len(prefix)
    if len(detail) > limit:
        marker = "\n... diagnostic truncated ...\n"
        head = (limit - len(marker)) // 2
        tail = limit - len(marker) - head
        detail = detail[:head] + marker + detail[-tail:]
    return prefix + detail


def evaluate_candidate(code_path, task, timing_margin=1.0, mode="full"):
    import importlib.util
    import statistics
    import torch

    if mode not in ("full", "correctness", "timing"):
        raise ValueError(f"unsupported evaluator mode: {mode}")
    if isinstance(task, str):
        task = legacy_task(task) if task in OPS else json.loads(task)
    if not torch.cuda.is_available():
        return {"stage": "error", "msg": f"torch {torch.__version__} cannot use cuda (cpu-only build or driver issue)", "speedup": None}

    ns = {"torch": torch}
    exec(ref_src(task), ns)
    ref = ns["ref"]

    def make(shape, seed):
        g = torch.Generator().manual_seed(seed)
        return [
            torch.randn(shape, dtype=torch.float32, generator=g).to("cuda")
            for _ in range(task["num_inputs"])
        ]

    try:
        spec = importlib.util.spec_from_file_location("cand", code_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sol = mod.solution
    except Exception as e:
        return {"stage": "error", "msg": "load: " + err_msg(e), "speedup": None}

    if mode in ("full", "correctness"):
        try:
            for shape in task["shapes"]:
                for seed in (0, 1):
                    xs = make(shape, seed)
                    expected = ref(*[t.clone() for t in xs])
                    with poison_empty_allocations(torch):
                        got = sol(*[t.clone() for t in xs])
                    torch.cuda.synchronize()
                    ok = (
                        torch.is_tensor(got)
                        and got.shape == expected.shape
                        and torch.allclose(
                            got.float(),
                            expected,
                            rtol=task["rtol"],
                            atol=task["atol"],
                        )
                    )
                    if not ok:
                        return {"stage": "wrong", "msg": f"mismatch on shape {shape}", "speedup": None}
        except Exception as e:
            return {"stage": "error", "msg": err_msg(e), "speedup": None}

    if mode == "correctness":
        return {"stage": "correct", "msg": "", "speedup": None}

    try:
        xs = make(TIME_SHAPE, 123)

        def bench(f):
            for _ in range(10):
                f(*xs)
            torch.cuda.synchronize()
            ts = []
            for _ in range(50):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                f(*xs)
                e.record()
                torch.cuda.synchronize()
                ts.append(s.elapsed_time(e))
            return statistics.median(ts)

        speedup = bench(ref) / bench(sol)
        return {"stage": classify_speedup(speedup, timing_margin), "msg": "", "speedup": speedup}
    except Exception as e:
        return {"stage": "error", "msg": "timing: " + err_msg(e), "speedup": None}


def child(code_path, task_json, timing_margin=1.0):
    task = legacy_task(task_json) if task_json in OPS else json.loads(task_json)
    result = evaluate_candidate(code_path, task, timing_margin)
    emit(result["stage"], result["msg"], result["speedup"])


# ---------------------------------------------------------------- parent: sample + orchestrate

def generate(model, prompt, temp, seed, url):
    body = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temp, "seed": seed, "num_predict": 1536},
    }
    req = urllib.request.Request(
        url + "/api/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["response"]


def extract_code(text):
    m = re.search(r"```[a-zA-Z]*[ \t]*\r?\n(.*?)```", text, re.S)
    if m:
        return m.group(1).strip()
    m = re.search(r"```[a-zA-Z]*[ \t]*\r?\n(.*)", text, re.S)  # unclosed fence
    if m:
        return m.group(1).strip()
    if "@triton.jit" in text:  # no fence at all
        return text.strip()
    return None


def static_check(code):
    if "@triton.jit" not in code:
        return "no @triton.jit"
    if not re.search(r"def\s+solution\s*\(", code):
        return "no solution()"
    if not re.search(r"\w+\s*\[.+?\]\s*\(", code):
        return "no kernel launch found"
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"invalid Python: {e.msg}"

    solution = next(
        (node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
         and node.name == "solution"),
        None,
    )
    if solution is None:
        return "no solution()"
    if not any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript)
        for node in ast.walk(solution)
    ):
        return "no kernel launch in solution()"

    torch_modules = {"torch": "torch"}
    triton_modules = {"triton": "triton"}
    tl_modules = {"tl": "triton.language"}
    imported_torch_functions = {}
    imported_triton_functions = {}
    imported_tl_functions = set()
    allocator_names = {"empty", "empty_like", "empty_strided"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch" or alias.name.startswith("torch."):
                    local_name = alias.asname or alias.name.split(".")[0]
                    module_name = alias.name if alias.asname else alias.name.split(".")[0]
                    torch_modules[local_name] = module_name
                elif alias.name == "triton":
                    triton_modules[alias.asname or "triton"] = "triton"
                elif alias.name == "triton.language":
                    tl_modules[alias.asname or "triton"] = "triton.language"
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("torch"):
            if any(alias.name == "*" for alias in node.names):
                return "torch star imports are not allowed"
            for alias in node.names:
                local_name = alias.asname or alias.name
                if node.module == "torch" and alias.name in allocator_names:
                    imported_torch_functions[local_name] = (node.module, alias.name)
                elif alias.name in {"nn", "functional", "cuda"}:
                    torch_modules[local_name] = f"{node.module}.{alias.name}"
                else:
                    imported_torch_functions[local_name] = (node.module, alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "triton":
            imported_triton_functions.update(
                (alias.asname or alias.name, alias.name) for alias in node.names
            )
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("triton.language"):
            imported_tl_functions.update(alias.asname or alias.name for alias in node.names)

    args = {
        arg.arg
        for arg in solution.args.posonlyargs + solution.args.args + solution.args.kwonlyargs
    }
    if solution.args.vararg:
        args.add(solution.args.vararg.arg)
    if solution.args.kwarg:
        args.add(solution.args.kwarg.arg)

    metadata_attributes = {"shape", "stride", "device", "dtype", "ndim"}
    metadata_methods = {"numel", "stride", "size", "is_contiguous"}
    tensor_methods = metadata_methods | {
        "contiguous", "view", "reshape", "flatten", "unsqueeze", "squeeze",
        "data_ptr", "element_size", "storage_offset", "cuda", "to",
    }
    builtin_calls = {"int", "float", "len", "tuple", "list", "range", "min", "max"}
    triton_calls = {"cdiv", "next_power_of_2"}
    reference_names = {"ref", "reference", "reference_fn", "reference_impl"}

    def root_name(node):
        while isinstance(node, ast.Attribute):
            node = node.value
        return node.id if isinstance(node, ast.Name) else None

    def qualified_name(node):
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            parent = qualified_name(node.value)
            return f"{parent}.{node.attr}" if parent else None
        return None

    def is_metadata(node):
        if isinstance(node, ast.Attribute):
            return root_name(node) in args and node.attr in metadata_attributes
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            return (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id in args
                and node.func.attr in metadata_methods
            )
        if isinstance(node, ast.Subscript):
            return is_metadata(node.value)
        return False

    def references_input_tensor(node):
        if is_metadata(node):
            return False
        if isinstance(node, ast.Name):
            return node.id in args
        if isinstance(node, ast.Attribute):
            return root_name(node) in args
        if isinstance(node, ast.Subscript):
            return references_input_tensor(node.value)
        return any(references_input_tensor(child) for child in ast.iter_child_nodes(node))

    for node in ast.walk(solution):
        if isinstance(node, ast.Subscript) and references_input_tensor(node.value):
            return "tensor indexing is not allowed in solution()"
        if isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp, ast.IfExp)):
            if references_input_tensor(node):
                return "tensor computation is not allowed in solution()"
        if not isinstance(node, ast.Call):
            continue

        func = node.func
        if isinstance(func, ast.Subscript):
            continue
        if isinstance(func, ast.Name) and func.id in reference_names:
            return "solution() calls the reference function"
        name = qualified_name(func)
        if isinstance(func, ast.Name) and func.id in imported_torch_functions:
            module, imported_name = imported_torch_functions[func.id]
            if not (
                module == "torch" and imported_name in allocator_names
                or module == "torch.cuda" and imported_name == "current_device"
            ):
                return f"torch computation in solution(): {func.id}()"
            continue
        if name:
            root = name.split(".", 1)[0]
            if root in torch_modules:
                actual_name = torch_modules[root] + name[len(root):]
                if actual_name not in {
                    f"torch.{allocator}" for allocator in allocator_names
                } | {"torch.cuda.current_device"}:
                    return f"torch computation in solution(): {name}()"
                continue
            if root in tl_modules:
                return "Triton language calls are only allowed inside kernels"
            if isinstance(func, ast.Name) and func.id in imported_tl_functions:
                return "Triton language calls are only allowed inside kernels"
            if isinstance(func, ast.Name) and func.id in imported_triton_functions:
                if imported_triton_functions[func.id] in triton_calls:
                    continue
            if root in triton_modules and name[len(root):].lstrip(".") in triton_calls:
                continue
            if isinstance(func, ast.Name) and func.id in builtin_calls:
                if not any(references_input_tensor(arg) for arg in node.args):
                    continue
        if isinstance(func, ast.Attribute) and func.attr in tensor_methods:
            continue
        return f"unsupported call in solution(): {name or ast.dump(func)}"

    return None


def classify_speedup(speedup, timing_margin):
    return "fast" if speedup > timing_margin else "correct"


def calibrate_timing_margin(task, repeats=20):
    import statistics
    import torch

    if repeats < 1:
        raise ValueError("repeats must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to calibrate the timing margin")

    namespace = {"torch": torch}
    exec(ref_src(task), namespace)
    ref = namespace["ref"]
    generator = torch.Generator().manual_seed(123)
    inputs = [
        torch.randn(TIME_SHAPE, dtype=torch.float32, generator=generator).cuda()
        for _ in range(task["num_inputs"])
    ]

    def bench():
        samples = []
        for _ in range(10):
            ref(*inputs)
        torch.cuda.synchronize()
        for _ in range(50):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            ref(*inputs)
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end))
        return statistics.median(samples)

    noise = [abs(math.log(bench() / bench())) for _ in range(repeats)]
    return math.expm1(3 * statistics.median(noise))


def score(code_path, task, timeout, timing_margin=1.0):
    try:
        p = subprocess.run(
            [
                sys.executable,
                os.path.abspath(__file__),
                "--child",
                code_path,
                json.dumps(task, separators=(",", ":")),
                str(timing_margin),
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"stage": "timeout", "msg": f">{timeout}s", "speedup": None}
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("RESULT:"):
            return json.loads(line[len("RESULT:"):])
    tail = (p.stderr.strip().splitlines() or ["no output"])[-1][:160]
    return {"stage": "error", "msg": "child crashed: " + tail, "speedup": None}


def vllm_worker(spec_path):
    from vllm import LLM, SamplingParams

    with open(spec_path, encoding="utf-8") as f:
        spec = json.load(f)

    pending = []
    for task in spec["tasks"]:
        samples = []
        for sample in range(spec["n"]):
            path = os.path.join(spec["out"], task["id"], f"{sample}.txt")
            if not os.path.isfile(path):
                samples.append(sample)
        if samples:
            pending.append((task, samples))
    if not pending:
        print("all vllm responses already exist", flush=True)
        return

    llm = LLM(
        model=spec["model"],
        tokenizer=spec["tokenizer"],
        dtype=spec["dtype"],
        quantization=spec["quantization"],
        max_model_len=spec["max_model_len"],
        max_num_seqs=spec["max_num_seqs"],
        gpu_memory_utilization=spec["gpu_memory_utilization"],
        enforce_eager=spec["enforce_eager"],
    )
    for task, samples in pending:
        params = [
            SamplingParams(
                temperature=spec["temp"],
                seed=sample,
                max_tokens=spec["num_predict"],
            )
            for sample in samples
        ]
        outputs = llm.generate(
            [task["prompt"]] * len(samples),
            params,
            use_tqdm=False,
        )
        if len(outputs) != len(samples):
            raise RuntimeError(
                f"vLLM returned {len(outputs)} outputs for {len(samples)} requests"
            )
        for sample, output in zip(samples, outputs):
            path = os.path.join(spec["out"], task["id"], f"{sample}.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write(output.outputs[0].text)
        print(f"{task['id']:<24} generated {len(samples)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-coder:3b")
    ap.add_argument("--n", type=int, default=8, help="samples per op")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--ops", default="", help="comma separated subset, default all")
    ap.add_argument("--tasks", default="", help="shared taskset JSON")
    ap.add_argument("--families", default="", help="comma separated family subset")
    ap.add_argument("--split", choices=("train", "heldout", "heldout_structure"), default="")
    ap.add_argument("--backend", choices=("ollama", "vllm"), default="ollama")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--quantization", default="bitsandbytes")
    ap.add_argument("--vllm-dtype", default="bfloat16")
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--timeout", type=int, default=90, help="seconds per sample")
    ap.add_argument(
        "--timing-margin",
        type=float,
        default=1.0,
        help="minimum speedup required for the fast stage",
    )
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--out", default="bakeoff_out")
    ap.add_argument("--oneshot", action="store_true", help="include a worked example in the prompt")
    ap.add_argument("--oneshot-row", action="store_true", help="include the elementwise example plus a row-wise example")
    ap.add_argument(
        "--triton-api-guidance",
        action="store_true",
        help="include verified tanh, ReLU, and square idioms in the prompt",
    )
    ap.add_argument(
        "--generate-only",
        action="store_true",
        help="with vLLM, generate and save responses without local scoring",
    )
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if a.generate_only and a.backend != "vllm":
        ap.error("--generate-only requires --backend vllm")
    if not math.isfinite(a.timing_margin) or a.timing_margin < 1.0:
        sys.exit("--timing-margin must be a finite value of at least 1.0")

    if a.tasks:
        try:
            taskset = load_taskset(a.tasks)
        except (OSError, ValueError, json.JSONDecodeError) as e:
            sys.exit(f"cannot load taskset: {e}")
        tasks = taskset["tasks"]
        families = {name for name in a.families.split(",") if name}
        ids = {name for name in a.ops.split(",") if name}
        if families:
            tasks = [task for task in tasks if task["family"] in families]
        if a.split:
            tasks = [task for task in tasks if task["split"] == a.split]
        if ids:
            tasks = [task for task in tasks if task["id"] in ids]
        if not tasks:
            sys.exit("no tasks selected")
    else:
        ops = [o for o in a.ops.split(",") if o] or list(OPS)
        for o in ops:
            if o not in OPS:
                sys.exit(f"unknown op: {o}. available: {', '.join(OPS)}")
        tasks = [legacy_task(op) for op in ops]
    os.makedirs(a.out, exist_ok=True)

    if a.backend == "ollama":
        try:
            with urllib.request.urlopen(a.url + "/api/tags", timeout=10) as r:
                names = [m["name"] for m in json.loads(r.read())["models"]]
        except Exception as e:
            sys.exit(f"cannot reach ollama at {a.url}: {err_msg(e)}")
        if a.model not in names:
            sys.exit(f"model '{a.model}' not found in ollama. available: {', '.join(names) or 'none'}")

    if a.backend == "vllm":
        if not a.tasks:
            sys.exit("--backend vllm requires --tasks")
        if not a.tokenizer:
            sys.exit("--backend vllm requires --tokenizer")
        spec_path = os.path.join(a.out, "vllm_generation.json")
        spec = {
            "model": a.model,
            "tokenizer": a.tokenizer,
            "quantization": a.quantization,
            "dtype": a.vllm_dtype,
            "max_model_len": a.max_model_len,
            "max_num_seqs": a.max_num_seqs,
            "gpu_memory_utilization": a.gpu_memory_utilization,
            "enforce_eager": a.enforce_eager,
            "temp": a.temp,
            "num_predict": 1536,
            "n": a.n,
            "out": os.path.abspath(a.out),
            "tasks": [],
        }
        for task in tasks:
            os.makedirs(os.path.join(a.out, task["id"]), exist_ok=True)
            rowwise = a.oneshot_row or task["family"] in ("row_reduction", "multi_pass_row")
            spec["tasks"].append({
                "id": task["id"],
                "prompt": build_prompt(
                    task,
                    a.oneshot or a.oneshot_row,
                    rowwise,
                    a.triton_api_guidance,
                ),
            })
        with open(spec_path, "w", encoding="utf-8") as f:
            json.dump(spec, f)
        worker = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--vllm-worker", spec_path],
            check=False,
        )
        if worker.returncode:
            sys.exit(f"vLLM generation worker failed with exit code {worker.returncode}")
        if a.generate_only:
            print("vLLM generation complete; local scoring skipped", flush=True)
            return

    results = []
    for task in tasks:
        op = task["id"]
        os.makedirs(os.path.join(a.out, op), exist_ok=True)
        rowwise = a.oneshot_row or task["family"] in ("row_reduction", "multi_pass_row")
        prompt = build_prompt(
            task,
            a.oneshot or a.oneshot_row,
            rowwise,
            a.triton_api_guidance,
        )
        stages = []
        for i in range(a.n):
            base = os.path.join(a.out, op, str(i))
            if a.backend == "vllm":
                with open(base + ".txt", encoding="utf-8") as f:
                    text = f.read()
                code = extract_code(text)
            else:
                try:
                    text = generate(a.model, prompt, a.temp, i, a.url)
                except Exception as e:
                    r = {"stage": "no_code", "msg": "generation failed: " + err_msg(e), "speedup": None}
                    text, code = "", None
                else:
                    open(base + ".txt", "w", encoding="utf-8").write(text)
                    code = extract_code(text)
            if a.backend == "vllm":
                if code is None:
                    r = {"stage": "no_code", "msg": "no code block, response starts: " + repr(text[:50]), "speedup": None}
                else:
                    header = "import torch\nimport triton\nimport triton.language as tl\n\n"
                    open(base + ".py", "w", encoding="utf-8").write(header + code + "\n")
                    bad = static_check(code)
                    if bad:
                        r = {"stage": "static_fail", "msg": bad, "speedup": None}
                    else:
                        r = score(base + ".py", task, a.timeout, a.timing_margin)
            elif code is None:
                r = {"stage": "no_code", "msg": "no code block, response starts: " + repr(text[:50]), "speedup": None}
            else:
                header = "import torch\nimport triton\nimport triton.language as tl\n\n"
                open(base + ".py", "w", encoding="utf-8").write(header + code + "\n")
                bad = static_check(code)
                if bad:
                    r = {"stage": "static_fail", "msg": bad, "speedup": None}
                else:
                    r = score(base + ".py", task, a.timeout, a.timing_margin)
            r.update(
                op=op,
                task_id=op,
                family=task["family"],
                backend=a.backend,
                model=a.model,
                sample=i,
            )
            results.append(r)
            stages.append(r["stage"])
        print(f"{op:<13} {' '.join(stages)}", flush=True)

    with open(os.path.join(a.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # ---- summary
    total = len(results)
    c = Counter(r["stage"] for r in results)
    parsed = total - c["no_code"]
    ran = c["wrong"] + c["correct"] + c["fast"]
    correct = c["correct"] + c["fast"]
    speedups = sorted(r["speedup"] for r in results if r["speedup"])

    print(f"\nmodel: {a.model}  samples: {total} ({len(tasks)} tasks x {a.n})  temp: {a.temp}")
    print(f"parsed:        {parsed}/{total}  {100 * parsed / total:.1f}%")
    print(f"static ok:     {parsed - c['static_fail']}/{total}")
    print(f"ran:           {ran}/{total}  {100 * ran / total:.1f}%")
    print(f"correct:       {correct}/{total}  {100 * correct / total:.1f}%")
    print(f"fast (>1.0x):  {c['fast']}/{total}  {100 * c['fast'] / total:.1f}%")
    if speedups:
        print(f"speedup among correct: median {speedups[len(speedups) // 2]:.2f}x  best {speedups[-1]:.2f}x")

    per_op = {}
    for r in results:
        per_op.setdefault(r["op"], [0, 0])
        per_op[r["op"]][1] += 1
        per_op[r["op"]][0] += r["stage"] in ("correct", "fast")
    print("\nper-task correct rates:")
    for op, (correct_count, sample_count) in per_op.items():
        rate = correct_count / sample_count
        band = "mixed" if 0.1 <= rate <= 0.9 else (
            "zero" if correct_count == 0 else
            "saturated" if correct_count == sample_count else
            "below mixed band" if rate < 0.1 else "above mixed band"
        )
        print(f"  {op:<24} {correct_count:>2}/{sample_count:<2} {rate:>6.1%}  {band}")

    errs = Counter(r["msg"] for r in results if r["stage"] in ("no_code", "error", "static_fail") and r["msg"])
    if errs:
        print("\ntop failure messages:")
        for msg, k in errs.most_common(8):
            print(f"  {k:>3}x  {msg}")
    print(f"\nsamples and results.json saved in {a.out}/")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--vllm-worker":
        vllm_worker(sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == "--child":
        margin = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
        child(sys.argv[2], sys.argv[3], margin)
    else:
        main()