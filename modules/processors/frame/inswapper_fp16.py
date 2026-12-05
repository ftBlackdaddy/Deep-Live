"""Repair for inswapper_128_fp16.onnx: some faces came out black.

The swap model normalizes its features 12 times (instance norm: mean,
x - mean, variance, 1 / sqrt(variance + eps)). The fp16 conversion of the
model left 4 of the 12 means in half precision, and on CUDA a half-precision
ReduceMean overflows on large activations: the whole output becomes NaN,
which shows as a black face. Which faces trigger it depends on the source
image and on the expression (a big smile, a turned head): with some source
images every frame was black, with others only some. The variances are
computed in fp32 but then go back to fp16 at up to ~56000, close to fp16's
limit of 65504.

The rewrite computes those 4 means in fp32, like the other 8, and keeps
1 / sqrt(variance + eps) in fp32 until the result, which is small. The
convolutions stay fp16, so the speed is unchanged. Output matches the fp32
model (inswapper_128.onnx, what upstream Deep-Live-Cam downloads without
torch) to within 0.06 / 255 on real footage, for every face tested.

The repaired copy is written next to the original once (about 3 s) and
reused while it is newer than the original.
"""

import os

import numpy as np

SOURCE_FILE = "inswapper_128_fp16.onnx"
# Bump the suffix whenever the rewrite changes, so a copy made by an older
# version is never used.
REPAIRED_FILE = "inswapper_128_fp16_rt.onnx"


def _through_casts(name, producers):
    node = producers.get(name)
    while node is not None and node.op_type == "Cast":
        name = node.input[0]
        node = producers.get(name)
    return name, node


def rewrite(model) -> int:
    """Rewrite the model in place; returns the number of norm blocks.

    Initializers are left as they are: insightface reads the swap's
    embedding map from the last one."""
    from onnx import TensorProto, helper, numpy_helper

    graph = model.graph
    producers = {o: n for n in graph.node for o in n.output}
    consumers = {}
    for n in graph.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    inits = {i.name: i for i in graph.initializer}
    constants = {n.output[0]: n for n in graph.node if n.op_type == "Constant"}

    def scalar(name):
        name = _through_casts(name, producers)[0]
        if name in inits:
            value = numpy_helper.to_array(inits[name])
        elif name in constants:
            value = numpy_helper.to_array(constants[name].attribute[0].t)
        else:
            return None
        return float(value.ravel()[0]) if value.size == 1 else None

    replaced = {}  # id(old node) -> new nodes in its place
    blocks = 0
    for sub in graph.node:
        # A block starts with Sub(x, ReduceMean(x)) ...
        if sub.op_type != "Sub":
            continue
        x, mean_out = sub.input
        _, mean = _through_casts(mean_out, producers)
        if mean is None or mean.op_type != "ReduceMean" or _through_casts(mean.input[0], producers)[0] != x:
            continue
        # ... and ends with Mul(x - mean, Div(1, Sqrt(Add(variance, eps)))).
        div = None
        for c in consumers.get(sub.output[0], []):
            if c.op_type == "Mul":
                other = c.input[1] if c.input[0] == sub.output[0] else c.input[0]
                node = _through_casts(other, producers)[1]
                if node is not None and node.op_type == "Div":
                    div = node
        if div is None:
            continue
        sqrt = _through_casts(div.input[1], producers)[1]
        add = _through_casts(sqrt.input[0], producers)[1] if sqrt is not None else None
        if sqrt is None or sqrt.op_type != "Sqrt" or add is None or add.op_type != "Add" or scalar(div.input[0]) != 1.0:
            raise ValueError(f"unexpected norm block at {sub.name}")
        if scalar(add.input[1]) is not None:
            eps, var_in = scalar(add.input[1]), add.input[0]
        else:
            eps, var_in = scalar(add.input[0]), add.input[1]
        var = _through_casts(var_in, producers)[1]
        var_src = producers.get(var.input[0]) if var is not None and var.op_type == "ReduceMean" else None
        if (eps is None or var_src is None or var_src.op_type != "Cast"
                or next(a.i for a in var_src.attribute if a.name == "to") != TensorProto.FLOAT):
            raise ValueError(f"variance of {sub.name} is not computed in float32")

        axes = next(list(a.ints) for a in mean.attribute if a.name == "axes")
        p = f"{sub.name}__f32"
        if mean.input[0] == x:  # mean computed in float16
            replaced[id(mean)] = [
                helper.make_node("Cast", [x], [p + "_x"], to=TensorProto.FLOAT, name=p + "_x"),
                helper.make_node("ReduceMean", [p + "_x"], [p + "_mean"], axes=axes, keepdims=1, name=p + "_mean"),
                helper.make_node("Cast", [p + "_mean"], [mean.output[0]], to=TensorProto.FLOAT16, name=p + "_mean16"),
            ]
        eps_value = numpy_helper.from_array(np.array(eps, dtype=np.float32))
        replaced[id(div)] = [
            helper.make_node("Constant", [], [p + "_eps"], value=eps_value, name=p + "_eps"),
            helper.make_node("Add", [var.output[0], p + "_eps"], [p + "_vareps"], name=p + "_vareps"),
            helper.make_node("Sqrt", [p + "_vareps"], [p + "_std"], name=p + "_std"),
            helper.make_node("Reciprocal", [p + "_std"], [p + "_inv"], name=p + "_inv"),
            helper.make_node("Cast", [p + "_inv"], [div.output[0]], to=TensorProto.FLOAT16, name=p + "_inv16"),
        ]
        blocks += 1

    nodes = []
    for n in graph.node:
        nodes.extend(replaced.get(id(n), [n]))
    # Drop the nodes that only fed the replaced ones.
    needed = {o.name for o in graph.output}
    kept = []
    for n in reversed(nodes):
        if any(o in needed for o in n.output):
            kept.append(n)
            needed.update(i for i in n.input if i)
    kept.reverse()
    del graph.node[:]
    graph.node.extend(kept)
    return blocks


def prepare(source: str) -> str:
    """Path of the repaired copy of ``source`` (made on first use), or
    ``source`` itself if the repair fails."""
    from modules.processors.frame.face_occluder import _is_fresh, _save_atomic

    target = os.path.join(os.path.dirname(source), REPAIRED_FILE)
    if _is_fresh(target, source):
        return target
    try:
        import onnx

        print("[DLC.FACE-SWAPPER] Preparing the swap model (one time, a few seconds)...", flush=True)
        model = onnx.load(source)
        blocks = rewrite(model)
        if blocks == 0:
            raise ValueError("no norm blocks found")
        onnx.checker.check_model(model)
        _save_atomic(model, target)
        return target
    except Exception as e:
        print(f"[DLC.FACE-SWAPPER] Could not repair {os.path.basename(source)}, "
              f"some faces may come out black: {e}", flush=True)
        return source
