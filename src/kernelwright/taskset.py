"""Shared task format and deterministic task-set generation."""

import json
import random
from pathlib import Path

FORMAT_VERSION = 1
SHAPES = ((128, 1024), (7, 333), (256, 2048))
TOLERANCE = {"rtol": 1e-3, "atol": 1e-3}
UNARY_OPS = ("relu", "gelu", "sigmoid", "tanh", "silu", "abs", "neg", "squared_relu")
BINARY_OPS = ("add", "sub", "mul", "maximum", "minimum")

_UNARY_EXPRESSIONS = {
    "relu": "torch.relu({})",
    "gelu": "torch.nn.functional.gelu({})",
    "sigmoid": "torch.sigmoid({})",
    "tanh": "torch.tanh({})",
    "silu": "torch.nn.functional.silu({})",
    "abs": "torch.abs({})",
    "neg": "-({})",
    "squared_relu": "torch.relu({}) ** 2",
}
_BINARY_EXPRESSIONS = {
    "add": "({} + {})",
    "sub": "({} - {})",
    "mul": "({} * {})",
    "maximum": "torch.maximum({}, {})",
    "minimum": "torch.minimum({}, {})",
}


def _new_tree(rng, operation_count):
    if operation_count == 0:
        return None
    if operation_count == 1 or rng.random() < 0.45:
        return (rng.choice(UNARY_OPS), _new_tree(rng, operation_count - 1))
    left_count = rng.randrange(operation_count)
    right_count = operation_count - 1 - left_count
    return (
        rng.choice(BINARY_OPS),
        _new_tree(rng, left_count),
        _new_tree(rng, right_count),
    )


def _leaf_count(tree):
    if tree is None:
        return 1
    if len(tree) == 2:
        return _leaf_count(tree[1])
    return _leaf_count(tree[1]) + _leaf_count(tree[2])


def _assign_variables(tree, rng, variables, leaves):
    if tree is None:
        index = leaves[0]
        leaves[0] += 1
        if index < len(variables):
            return ("var", variables[index])
        return ("var", rng.choice(variables))
    if len(tree) == 2:
        return (tree[0], _assign_variables(tree[1], rng, variables, leaves))
    return (
        tree[0],
        _assign_variables(tree[1], rng, variables, leaves),
        _assign_variables(tree[2], rng, variables, leaves),
    )


def _render_expression(tree):
    if tree[0] == "var":
        return tree[1]
    if tree[0] in _UNARY_EXPRESSIONS:
        return _UNARY_EXPRESSIONS[tree[0]].format(_render_expression(tree[1]))
    return _BINARY_EXPRESSIONS[tree[0]].format(
        _render_expression(tree[1]), _render_expression(tree[2])
    )


def _primitive_signature(tree):
    if tree[0] == "var":
        return ()
    children = tree[1:] if tree[0] in _UNARY_EXPRESSIONS else tree[1:3]
    return tuple(sorted((tree[0],) + sum((_primitive_signature(child) for child in children), ())))


def _structure(tree):
    if tree[0] == "var":
        return "v"
    children = tree[1:] if tree[0] in _UNARY_EXPRESSIONS else tree[1:3]
    return ("u" if tree[0] in _UNARY_EXPRESSIONS else "b") + "(" + ",".join(
        _structure(child) for child in children
    ) + ")"


def _input_count(tree):
    if tree[0] == "var":
        return ord(tree[1]) - ord("x") + 1
    children = tree[1:] if tree[0] in _UNARY_EXPRESSIONS else tree[1:3]
    return max(_input_count(child) for child in children)


def _elementwise_task(task_id, tree, split):
    expression = _render_expression(tree)
    return {
        "id": task_id,
        "family": "elementwise_composed",
        "split": split,
        "structure": _structure(tree),
        "primitive_signature": list(_primitive_signature(tree)),
        "expression": expression,
        "num_inputs": _input_count(tree),
        "shapes": [list(shape) for shape in SHAPES],
        **TOLERANCE,
    }


def _fixed_task(task_id, family, split, expression, num_inputs=1):
    return {
        "id": task_id,
        "family": family,
        "split": split,
        "expression": expression,
        "num_inputs": num_inputs,
        "shapes": [list(shape) for shape in SHAPES],
        **TOLERANCE,
    }


def generate_taskset(pool_size=400, seed=20261230, heldout_fraction=0.2):
    if pool_size < 1:
        raise ValueError("pool_size must be positive")
    if not 0 < heldout_fraction < 1:
        raise ValueError("heldout_fraction must be between 0 and 1")

    rng = random.Random(seed)
    candidates = []
    seen = set()
    signatures = set()
    attempts = 0
    while len(candidates) < pool_size:
        attempts += 1
        if attempts > pool_size * 100:
            raise RuntimeError(f"could not generate {pool_size} unique compositions")
        operation_count = rng.choice((2, 2, 3, 3, 3, 4))
        tree = _new_tree(rng, operation_count)
        n_inputs = rng.randint(1, min(3, _leaf_count(tree)))
        variables = ("x", "y", "z")[:n_inputs]
        assigned = _assign_variables(tree, rng, variables, [0])
        expression = _render_expression(assigned)
        if expression in seen:
            continue
        seen.add(expression)
        signature = _primitive_signature(assigned)
        signatures.add(signature)
        candidates.append((assigned, signature))

    shuffled_signatures = sorted(signatures)
    random.Random(seed ^ 0x5EED).shuffle(shuffled_signatures)
    heldout_count = min(
        len(shuffled_signatures) - 1,
        max(1, round(len(shuffled_signatures) * heldout_fraction)),
    )
    heldout_signatures = set(shuffled_signatures[:heldout_count])

    tasks = []
    for index, (tree, signature) in enumerate(candidates):
        split = "heldout_structure" if signature in heldout_signatures else "train"
        tasks.append(_elementwise_task(f"ew_{index:04d}", tree, split))

    reductions = (
        ("row_sum", "torch.sum(x, dim=-1)"),
        ("row_mean", "torch.mean(x, dim=-1)"),
        ("row_max", "torch.max(x, dim=-1).values"),
        ("row_min", "torch.min(x, dim=-1).values"),
        ("center_row_mean", "x - torch.mean(x, dim=-1, keepdim=True)"),
        ("sub_rowmax", "x - torch.max(x, dim=-1, keepdim=True).values"),
        ("sub_rowmin", "x - torch.min(x, dim=-1, keepdim=True).values"),
        ("add_row_mean", "x + torch.mean(x, dim=-1, keepdim=True)"),
    )
    tasks.extend(
        _fixed_task(name, "row_reduction", "train", expression)
        for name, expression in reductions
    )

    heldout_rows = (
        ("softmax", "torch.softmax(x, dim=-1)"),
        ("log_softmax", "torch.log_softmax(x, dim=-1)"),
        ("rmsnorm", "x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-6)"),
        ("layernorm", "torch.nn.functional.layer_norm(x, (x.shape[-1],))"),
    )
    tasks.extend(
        _fixed_task(name, "multi_pass_row", "heldout", expression)
        for name, expression in heldout_rows
    )

    return {
        "format_version": FORMAT_VERSION,
        "seed": seed,
        "candidate_pool_size": pool_size,
        "heldout_structure_fraction": heldout_fraction,
        "tasks": tasks,
    }


def load_taskset(path):
    with Path(path).open(encoding="utf-8") as stream:
        taskset = json.load(stream)
    if taskset.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported task format version: {taskset.get('format_version')}")
    tasks = taskset.get("tasks")
    if not isinstance(tasks, list):
        raise ValueError("taskset must contain a tasks list")
    required = {"id", "family", "split", "expression", "num_inputs", "shapes", "rtol", "atol"}
    ids = set()
    for task in tasks:
        missing = required - task.keys()
        if missing:
            raise ValueError(f"task is missing fields: {', '.join(sorted(missing))}")
        if task["id"] in ids:
            raise ValueError(f"duplicate task id: {task['id']}")
        ids.add(task["id"])
        if not 1 <= task["num_inputs"] <= 3:
            raise ValueError(f"invalid input count for {task['id']}: {task['num_inputs']}")
        if not task["shapes"] or any(
            len(shape) != 2 or any(not isinstance(dim, int) or dim <= 0 for dim in shape)
            for shape in task["shapes"]
        ):
            raise ValueError(f"invalid input shapes for {task['id']}")
    return taskset


def select_mixed(taskset_path, results_path, output_path, expected_samples=16):
    taskset = load_taskset(taskset_path)
    with Path(results_path).open(encoding="utf-8") as stream:
        results = json.load(stream)
    counts = {}
    for result in results:
        task_id = result.get("task_id", result.get("op"))
        if task_id is None:
            raise ValueError("a result is missing task_id")
        count, correct = counts.get(task_id, (0, 0))
        counts[task_id] = (
            count + 1,
            correct + (result.get("stage") in ("correct", "fast")),
        )

    selected = []
    heldout = []
    excluded = {}
    for task in taskset["tasks"]:
        if task["split"] == "heldout":
            heldout.append(task)
            continue
        if task["id"] not in counts:
            if task["split"] == "train":
                raise ValueError(f"no bake-off results for train task {task['id']}")
            heldout.append(task)
            continue

        count, correct = counts[task["id"]]
        if count != expected_samples:
            raise ValueError(
                f"{task['id']} has {count} samples; expected {expected_samples}"
            )
        rate = correct / count
        if task["split"] == "heldout_structure":
            task = dict(task, base_correct=correct, base_samples=count, base_correct_rate=rate)
            heldout.append(task)
        elif 0.1 <= rate <= 0.9:
            selected.append(dict(task, base_correct=correct, base_samples=count, base_correct_rate=rate))
        else:
            reason = (
                "zero" if correct == 0 else
                "saturated" if correct == count else
                "below_mixed_band" if rate < 0.1 else "above_mixed_band"
            )
            excluded[reason] = excluded.get(reason, 0) + 1

    output = {
        "format_version": FORMAT_VERSION,
        "source_taskset": str(taskset_path),
        "expected_samples": expected_samples,
        "mixed_rate_bounds": [0.1, 0.9],
        "candidate_pool_size": taskset.get("candidate_pool_size", 0),
        "train_task_count": len(selected),
        "excluded_train_task_counts": excluded,
        "tasks": selected + heldout,
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")

    print(
        f"candidate pool: {output['candidate_pool_size']}; "
        f"mixed training tasks: {len(selected)}; excluded: {sum(excluded.values())}"
    )
    for reason, count in sorted(excluded.items()):
        print(f"{reason}: {count}")
    print(f"saved taskset: {destination}")
    return output


def write_taskset(taskset, output_path):
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        json.dump(taskset, stream, indent=2)
        stream.write("\n")
    return destination
