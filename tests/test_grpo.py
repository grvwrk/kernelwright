import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from kernelwright.grpo import (
    RewardSchedule,
    RewardService,
    _task_splits,
    load_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "grpo_qwen2_5_coder_3b.json"
CODE_BLOCK = "```python\n@triton.jit\ndef solution(x):\n    return x\n```"


class FakeEvaluator:
    def __init__(self):
        self.calls = []
        self.worker_count = 1

    def evaluate(self, code_path, task, mode, timing_margin, timeout, worker_index=0):
        self.calls.append((task["id"], mode))
        if mode == "timing":
            return {"stage": "fast", "msg": "", "speedup": 1.5}
        stage = {"error-task": "error", "wrong-task": "wrong"}.get(
            task["id"], "correct"
        )
        return {"stage": stage, "msg": "", "speedup": None}

    def close(self):
        pass


class GrpoDataTests(unittest.TestCase):
    def test_pilot_splits_are_fixed_and_disjoint(self):
        config, _ = load_config(CONFIG_PATH)
        train, validation, test = _task_splits(config)

        self.assertEqual(len(train), config["train_task_count"])
        self.assertEqual(len(validation), config["validation_task_count"])
        self.assertTrue(all(task["split"] == "train" for task in train))
        self.assertTrue(all(task["split"] == "heldout_structure" for task in validation))
        self.assertTrue(all(task["split"] == "heldout" for task in test))
        self.assertFalse(
            {task["id"] for task in train}
            & ({task["id"] for task in validation} | {task["id"] for task in test})
        )
        self.assertEqual(
            [task["id"] for task in train],
            [task["id"] for task in _task_splits(config)[0]],
        )

    def test_reward_schedule_gates_and_ramps(self):
        schedule = RewardSchedule(
            {
                "rolling_steps": 20,
                "speed_correct_threshold": 0.3,
                "speed_ramp_steps": 50,
                "ran_threshold": 0.9,
                "partial_decay_steps": 50,
            }
        )
        step_records = [{"stage": "correct"}] * 3 + [{"stage": "wrong"}] * 5

        schedule.observe(1, step_records)

        self.assertAlmostEqual(schedule.speed_weight, 1 / 50)
        self.assertAlmostEqual(schedule.partial_weight, 49 / 50)
        restored = RewardSchedule(schedule.config)
        restored.load_state_dict(schedule.state_dict())
        self.assertEqual(restored.state_dict(), schedule.state_dict())


class GrpoRewardTests(unittest.TestCase):
    def test_components_share_one_evaluator_result_and_match_reward_tiers(self):
        config, _ = load_config(CONFIG_PATH)
        config["timing_margin"] = 0.1
        evaluator = FakeEvaluator()
        with tempfile.TemporaryDirectory() as directory:
            service = RewardService(config, Path(directory), evaluator=evaluator)
            service.schedule.speed_weight = 1.0
            completions = [CODE_BLOCK, CODE_BLOCK, CODE_BLOCK]
            task_ids = ["error-task", "wrong-task", "correct-task"]
            task_json = [
                json.dumps({"id": task_id, "family": "elementwise_composed"})
                for task_id in task_ids
            ]
            family = ["elementwise_composed"] * 3
            split = ["train"] * 3
            reward_args = {
                "completions": completions,
                "task_json": task_json,
                "task_id": task_ids,
                "family": family,
                "split": split,
                "trainer_state": SimpleNamespace(global_step=1),
            }
            try:
                with patch("kernelwright.grpo.static_check", return_value=None):
                    format_rewards = service.format_reward(**reward_args)
                    correctness_rewards = service.correctness_reward(**reward_args)
                    speed_rewards = service.speed_reward(**reward_args)
            finally:
                service.close()

            expected_speed = 0.5 * (
                math.log(1.5) - math.log(1.1)
            ) / math.log(2)
            self.assertEqual(format_rewards, [0.05, 0.0, 0.0])
            self.assertEqual(correctness_rewards, [0.0, 0.15, 1.0])
            self.assertAlmostEqual(speed_rewards[2], expected_speed)
            self.assertEqual(
                evaluator.calls,
                [
                    ("error-task", "correctness"),
                    ("wrong-task", "correctness"),
                    ("correct-task", "correctness"),
                    ("correct-task", "timing"),
                ],
            )
            samples = [
                json.loads(line)
                for line in (Path(directory) / "samples.jsonl").read_text(
                    encoding="utf-8"
                ).splitlines()
            ]
            self.assertEqual([sample["stage"] for sample in samples], ["error", "wrong", "fast"])
            self.assertAlmostEqual(samples[2]["reward"], 1.0 + expected_speed)

    def test_missing_code_and_static_failures_get_no_reward(self):
        config, _ = load_config(CONFIG_PATH)
        config["timing_margin"] = 0.1
        evaluator = FakeEvaluator()
        with tempfile.TemporaryDirectory() as directory:
            service = RewardService(config, Path(directory), evaluator=evaluator)
            completions = ["No kernel here.", CODE_BLOCK]
            task_ids = ["no-code-task", "static-fail-task"]
            reward_args = {
                "completions": completions,
                "task_json": [
                    json.dumps({"id": task_id, "family": "elementwise_composed"})
                    for task_id in task_ids
                ],
                "task_id": task_ids,
                "family": ["elementwise_composed"] * 2,
                "split": ["train"] * 2,
                "trainer_state": SimpleNamespace(global_step=2),
            }
            try:
                with patch(
                    "kernelwright.grpo.static_check",
                    return_value="invalid kernel",
                ):
                    self.assertEqual(service.format_reward(**reward_args), [0.0, 0.0])
                    self.assertEqual(
                        service.correctness_reward(**reward_args), [0.0, 0.0]
                    )
                    self.assertEqual(service.speed_reward(**reward_args), [0.0, 0.0])
            finally:
                service.close()

            self.assertEqual(evaluator.calls, [])
            samples = [
                json.loads(line)
                for line in (Path(directory) / "samples.jsonl").read_text(
                    encoding="utf-8"
                ).splitlines()
            ]
            self.assertEqual(
                [sample["stage"] for sample in samples], ["no_code", "static_fail"]
            )


if __name__ == "__main__":
    unittest.main()
