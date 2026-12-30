#!/usr/bin/env python3
import argparse

from kernelwright.taskset import generate_taskset, write_taskset


def main():
    parser = argparse.ArgumentParser(description="generate the kernelwright benchmark taskset")
    parser.add_argument("--pool-size", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--heldout-fraction", type=float, default=0.2)
    parser.add_argument("--output", default="tasks/generated/candidate_tasks.json")
    args = parser.parse_args()

    taskset = generate_taskset(args.pool_size, args.seed, args.heldout_fraction)
    path = write_taskset(taskset, args.output)
    composed = [task for task in taskset["tasks"] if task["family"] == "elementwise_composed"]
    heldout = sum(task["split"] == "heldout_structure" for task in composed)
    print(f"composed candidates: {len(composed)}")
    print(f"held out by primitive signature: {heldout}")
    print(f"row reductions: {sum(task['family'] == 'row_reduction' for task in taskset['tasks'])}")
    print(f"multi-pass held out: {sum(task['family'] == 'multi_pass_row' for task in taskset['tasks'])}")
    print(f"saved taskset: {path}")


if __name__ == "__main__":
    main()
