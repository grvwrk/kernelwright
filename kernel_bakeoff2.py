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
import json
import os
import re
import subprocess
import sys
import argparse
import urllib.request
from collections import Counter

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


def ref_src(op):
    n, expr = OPS[op]
    args = ", ".join("xy"[:n])
    return f"def ref({args}):\n    return {expr}\n"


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


def build_prompt(op, oneshot=False, rowwise=False):
    n, _ = OPS[op]
    p = PROMPT.format(ref_src=ref_src(op), args=", ".join("xy"[:n]))
    if oneshot:
        p += ONESHOT
    if rowwise:
        p += ONESHOT_ROW
    return p


# ---------------------------------------------------------------- child: score one sample

def emit(stage, msg="", speedup=None):
    print("RESULT:" + json.dumps({"stage": stage, "msg": msg, "speedup": speedup}))


def err_msg(e):
    first = str(e).strip().splitlines()[0] if str(e).strip() else ""
    return f"{type(e).__name__}: {first}"[:160]


def child(code_path, op):
    import importlib.util
    import statistics
    import torch

    if not torch.cuda.is_available():
        return emit("error", f"torch {torch.__version__} cannot use cuda (cpu-only build or driver issue)")

    n, _ = OPS[op]
    ns = {"torch": torch}
    exec(ref_src(op), ns)
    ref = ns["ref"]

    def make(shape, seed):
        g = torch.Generator().manual_seed(seed)
        return [torch.randn(shape, dtype=torch.float32, generator=g).to("cuda") for _ in range(n)]

    try:
        spec = importlib.util.spec_from_file_location("cand", code_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sol = mod.solution
    except Exception as e:
        return emit("error", "load: " + err_msg(e))

    try:
        for shape in SHAPES:
            for seed in (0, 1):
                xs = make(shape, seed)
                expected = ref(*[t.clone() for t in xs])
                got = sol(*[t.clone() for t in xs])
                torch.cuda.synchronize()
                ok = (
                    torch.is_tensor(got)
                    and got.shape == expected.shape
                    and torch.allclose(got.float(), expected, rtol=1e-3, atol=1e-3)
                )
                if not ok:
                    return emit("wrong", f"mismatch on shape {shape}")
    except Exception as e:
        return emit("error", err_msg(e))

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
        return emit("fast" if speedup > 1.0 else "correct", "", speedup)
    except Exception as e:
        return emit("error", "timing: " + err_msg(e))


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
    return None


def score(code_path, op, timeout):
    try:
        p = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--child", code_path, op],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"stage": "timeout", "msg": f">{timeout}s", "speedup": None}
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("RESULT:"):
            return json.loads(line[len("RESULT:"):])
    tail = (p.stderr.strip().splitlines() or ["no output"])[-1][:160]
    return {"stage": "error", "msg": "child crashed: " + tail, "speedup": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-coder:3b")
    ap.add_argument("--n", type=int, default=8, help="samples per op")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--ops", default="", help="comma separated subset, default all")
    ap.add_argument("--timeout", type=int, default=90, help="seconds per sample")
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--out", default="bakeoff_out")
    ap.add_argument("--oneshot", action="store_true", help="include a worked example in the prompt")
    ap.add_argument("--oneshot-row", action="store_true", help="include the elementwise example plus a row-wise example")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ops = [o for o in a.ops.split(",") if o] or list(OPS)
    for o in ops:
        if o not in OPS:
            sys.exit(f"unknown op: {o}. available: {', '.join(OPS)}")
    os.makedirs(a.out, exist_ok=True)

    try:
        with urllib.request.urlopen(a.url + "/api/tags", timeout=10) as r:
            names = [m["name"] for m in json.loads(r.read())["models"]]
    except Exception as e:
        sys.exit(f"cannot reach ollama at {a.url}: {err_msg(e)}")
    if a.model not in names:
        sys.exit(f"model '{a.model}' not found in ollama. available: {', '.join(names) or 'none'}")

    results = []
    for op in ops:
        os.makedirs(os.path.join(a.out, op), exist_ok=True)
        prompt = build_prompt(op, a.oneshot or a.oneshot_row, a.oneshot_row)
        stages = []
        for i in range(a.n):
            base = os.path.join(a.out, op, str(i))
            try:
                text = generate(a.model, prompt, a.temp, i, a.url)
            except Exception as e:
                r = {"stage": "no_code", "msg": "generation failed: " + err_msg(e), "speedup": None}
                text, code = "", None
            else:
                open(base + ".txt", "w", encoding="utf-8").write(text)
                code = extract_code(text)
                if code is None:
                    r = {"stage": "no_code", "msg": "no code block, response starts: " + repr(text[:50]), "speedup": None}
                else:
                    header = "import torch\nimport triton\nimport triton.language as tl\n\n"
                    open(base + ".py", "w", encoding="utf-8").write(header + code + "\n")
                    bad = static_check(code)
                    if bad:
                        r = {"stage": "static_fail", "msg": bad, "speedup": None}
                    else:
                        r = score(base + ".py", op, a.timeout)
            r.update(op=op, sample=i)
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

    print(f"\nmodel: {a.model}  samples: {total} ({len(ops)} ops x {a.n})  temp: {a.temp}")
    print(f"parsed:        {parsed}/{total}  {100 * parsed / total:.1f}%")
    print(f"static ok:     {parsed - c['static_fail']}/{total}")
    print(f"ran:           {ran}/{total}  {100 * ran / total:.1f}%")
    print(f"correct:       {correct}/{total}  {100 * correct / total:.1f}%")
    print(f"fast (>1.0x):  {c['fast']}/{total}  {100 * c['fast'] / total:.1f}%")
    if speedups:
        print(f"speedup among correct: median {speedups[len(speedups) // 2]:.2f}x  best {speedups[-1]:.2f}x")

    per_op = {}
    for r in results:
        per_op.setdefault(r["op"], 0)
        per_op[r["op"]] += r["stage"] in ("correct", "fast")
    solved = [o for o, k in per_op.items() if k > 0]
    print(f"ops with at least 1 correct sample: {len(solved)}/{len(ops)}")

    errs = Counter(r["msg"] for r in results if r["stage"] in ("no_code", "error", "static_fail") and r["msg"])
    if errs:
        print("\ntop failure messages:")
        for msg, k in errs.most_common(8):
            print(f"  {k:>3}x  {msg}")
    print(f"\nsamples and results.json saved in {a.out}/")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
    else:
        main()