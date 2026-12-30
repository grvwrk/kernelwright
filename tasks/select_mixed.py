#!/usr/bin/env python3
import argparse

from kernelwright.taskset import select_mixed


def main():
    parser = argparse.ArgumentParser(description="select mixed-signal training tasks")
    parser.add_argument("--tasks", default="tasks/generated/candidate_tasks.json")
    parser.add_argument("--results", default="results/phase2_bakeoff/results.json")
    parser.add_argument("--output", default="tasks/generated/train_tasks.json")
    parser.add_argument("--samples", type=int, default=16)
    args = parser.parse_args()
    select_mixed(args.tasks, args.results, args.output, args.samples)


if __name__ == "__main__":
    main()
