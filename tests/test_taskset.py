import unittest

from kernelwright.taskset import generate_taskset


class TasksetTests(unittest.TestCase):
    def test_generation_is_deterministic_and_has_requested_pool_size(self):
        first = generate_taskset(pool_size=40, seed=73)
        second = generate_taskset(pool_size=40, seed=73)
        self.assertEqual(first, second)
        composed = [
            task for task in first["tasks"]
            if task["family"] == "elementwise_composed"
        ]
        self.assertEqual(len(composed), 40)
        self.assertEqual(len({task["expression"] for task in composed}), 40)

    def test_composed_split_keeps_primitive_signatures_disjoint(self):
        taskset = generate_taskset(pool_size=80, seed=19)
        train = {
            tuple(task["primitive_signature"])
            for task in taskset["tasks"]
            if task["family"] == "elementwise_composed" and task["split"] == "train"
        }
        heldout = {
            tuple(task["primitive_signature"])
            for task in taskset["tasks"]
            if task["family"] == "elementwise_composed"
            and task["split"] == "heldout_structure"
        }
        self.assertTrue(train)
        self.assertTrue(heldout)
        self.assertTrue(train.isdisjoint(heldout))

    def test_tasks_cover_non_power_of_two_shapes_and_both_row_families(self):
        taskset = generate_taskset(pool_size=20, seed=8)
        self.assertIn(
            [7, 333],
            [shape for task in taskset["tasks"] for shape in task["shapes"]],
        )
        reductions = [
            task for task in taskset["tasks"] if task["family"] == "row_reduction"
        ]
        self.assertEqual(len(reductions), 8)
        heldout = [
            task for task in taskset["tasks"] if task["family"] == "multi_pass_row"
        ]
        self.assertEqual(len(heldout), 4)
        self.assertTrue(all(task["split"] == "heldout" for task in heldout))


if __name__ == "__main__":
    unittest.main()
