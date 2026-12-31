import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from kernel_bakeoff2 import (
    ONESHOT,
    ONESHOT_ROW,
    build_prompt,
    classify_speedup,
    child,
    err_msg,
    extract_code,
    poison_empty_allocations,
    score,
    static_check,
)

KERNEL = """import torch
import triton
import triton.language as tl

@triton.jit
def add_one_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    values = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, values + 1.0, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n_elements = x.numel()
    add_one_kernel[(triton.cdiv(n_elements, 128),)](
        x, out, n_elements, BLOCK_SIZE=128
    )
    return out
"""

TASK = {
    "id": "test_add_one",
    "family": "test",
    "split": "train",
    "expression": "x + 1.0",
    "num_inputs": 1,
    "shapes": [[7, 333]],
    "rtol": 1e-3,
    "atol": 1e-3,
}


class EvaluatorStaticTests(unittest.TestCase):
    def test_child_keeps_result_protocol_without_running_the_evaluator(self):
        expected = {"stage": "correct", "msg": "", "speedup": 1.25}
        output = io.StringIO()
        with patch(
            "kernel_bakeoff2.evaluate_candidate", return_value=expected
        ) as evaluate:
            with redirect_stdout(output):
                child("candidate.py", json.dumps(TASK), timing_margin=1.1)

        evaluate.assert_called_once_with("candidate.py", TASK, 1.1)
        self.assertEqual(
            json.loads(output.getvalue().removeprefix("RESULT:")),
            expected,
        )

    def test_static_check_accepts_triton_wrapper_and_allocator(self):
        self.assertIsNone(static_check(KERNEL))

    def test_static_check_accepts_both_prompt_examples(self):
        for prompt in (ONESHOT, ONESHOT_ROW):
            self.assertIsNone(static_check(extract_code(prompt)))

    def test_triton_api_guidance_is_opt_in(self):
        baseline = build_prompt(TASK, oneshot=True)
        guided = build_prompt(TASK, oneshot=True, triton_api_guidance=True)

        self.assertNotIn("Triton API guidance", baseline)
        self.assertIn("libdevice.tanh(value)", guided)
        self.assertIn("tl.maximum(value, 0.0)", guided)
        self.assertIn("value * value", guided)
        self.assertIn("Do not use `triton.ops`", guided)
        self.assertLess(
            guided.index("Triton API guidance"),
            guided.index("for reference, here is a working example"),
        )
        self.assertTrue(guided.endswith(ONESHOT))

    def test_static_check_rejects_missing_kernel_launch_in_solution(self):
        code = KERNEL.replace(
            "    add_one_kernel[(triton.cdiv(n_elements, 128),)](\n"
            "        x, out, n_elements, BLOCK_SIZE=128\n"
            "    )\n",
            "",
        )
        code = code.replace(
            "    return out",
            "    return out\n\nadd_one_kernel[(1,)](x, out, 1, BLOCK_SIZE=128)",
        )
        self.assertEqual(static_check(code), "no kernel launch in solution()")

    def test_static_check_rejects_torch_wrapper_math(self):
        code = KERNEL.replace("    return out", "    return torch.relu(x)")
        self.assertIn("torch computation", static_check(code))

    def test_static_check_rejects_aliased_torch_math(self):
        code = KERNEL.replace(
            "import torch\n",
            "import torch\nimport torch.nn.functional as F\n",
        ).replace("    return out", "    return F.relu(x)")
        self.assertIn("torch computation", static_check(code))

    def test_static_check_rejects_tensor_arithmetic_in_wrapper(self):
        code = KERNEL.replace("    return out", "    return x + 1.0")
        self.assertIn("tensor computation", static_check(code))

    def test_static_check_rejects_reference_call(self):
        code = KERNEL.replace("    return out", "    return ref(x)")
        self.assertEqual(static_check(code), "solution() calls the reference function")

    def test_static_check_rejects_missing_triton_kernel(self):
        self.assertEqual(
            static_check("def solution(x):\n    return x\n"), "no @triton.jit"
        )

    def test_poison_empty_allocations_fills_and_restores_allocator(self):
        allocators = {
            name: getattr(torch, name)
            for name in ("empty", "empty_like", "empty_strided")
        }
        source = torch.ones(4)
        with poison_empty_allocations(torch):
            outputs = (
                torch.empty(4),
                torch.empty_like(source),
                torch.empty_strided((2, 2), (2, 1)),
            )
            for output in outputs:
                self.assertTrue(torch.isnan(output).all())
        for name, allocator in allocators.items():
            self.assertIs(getattr(torch, name), allocator)

    def test_timing_margin_sets_fast_threshold(self):
        self.assertEqual(classify_speedup(1.05, 1.05), "correct")
        self.assertEqual(classify_speedup(1.051, 1.05), "fast")

    def test_error_message_keeps_diagnostic_head_and_tail(self):
        detail = "\n".join(
            [f"compiler context {line}" for line in range(20)]
            + ["root cause: unsupported operation"]
        )

        message = err_msg(RuntimeError(detail))

        self.assertIn("RuntimeError: compiler context 0", message)
        self.assertIn("root cause: unsupported operation", message)
        self.assertNotIn("compiler context 10", message)

    def test_error_message_bounds_long_diagnostics_without_losing_ends(self):
        message = err_msg(RuntimeError("diagnostic start " + "x" * 2000 + " root cause"))

        self.assertLessEqual(len(message), 1600)
        self.assertIn("diagnostic start", message)
        self.assertIn("diagnostic truncated", message)
        self.assertIn("root cause", message)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class EvaluatorCudaTests(unittest.TestCase):
    def score_code(self, code):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.py"
            path.write_text(code, encoding="utf-8")
            return score(path, TASK, timeout=60)

    def test_known_good_kernel_overwrites_poisoned_output(self):
        result = self.score_code(KERNEL)
        self.assertIn(result["stage"], ("correct", "fast"), result["msg"])

    def test_wrong_math_is_rejected(self):
        code = KERNEL.replace("values + 1.0", "values + 2.0")
        result = self.score_code(code)
        self.assertEqual(result["stage"], "wrong")

    def test_wrong_mask_is_caught_by_poison_fill(self):
        code = KERNEL.replace(
            "tl.store(out_ptr + offsets, values + 1.0, mask=mask)",
            "tl.store(out_ptr + offsets, values + 1.0, mask=offsets < n_elements - 1)",
        )
        result = self.score_code(code)
        self.assertEqual(result["stage"], "wrong")


if __name__ == "__main__":
    unittest.main()
