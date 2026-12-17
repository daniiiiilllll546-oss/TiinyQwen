#!/usr/bin/env python3
"""Compile one static ONNX partition in tiiny-export-env v0.1.0 (x86_64).

  python tools/export_tiiny_hmm.py trunk.onnx sample.npz out --model-type qwen4_moe
  python tools/export_tiiny_hmm.py --self-test

Supply named calibration arrays matching every graph input, with batch size 1.
For the four-stream targets export the graph from the folded checkpoint, using
its epsilon overrides, FP32 reductions and slice-lowered PLE. Preserve layer
and projection names in the ONNX scopes or initializer names for routing.
--plan-only checks inputs without importing PyTorch, postmo-quantflow or TCIM.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import re
import tempfile

import numpy as np
import onnx

DNPU_LAYERS = {"qwen4_moe": 40, "qwen3_5": 64, "qwen4_exp": 35}
TRUNK = "w4a8_sefp"
SENSITIVE = "w8a16_sefp"
COMPONENTS = ("trunk", "lm_head", "dflash2", "ple")
_LAYER = re.compile(r"(?:^|[./_])layers[./_](\d+)(?:[./_]|$)")
_HC_ROUTER = re.compile(
    r"hyper_connection|input_mix_weight|block_inject_weight|"
    r"(?:^|[./_])(?:hc|router|w_down|w_inject)(?:[./_]|$)|"
    r"(?:^|[./_])mlp[./_]gate(?:[./]|$)|shared_expert_gate",
    re.I,
)


def export_plan(model, model_type, component, extra_nodes=()):
    """Build the exact node overrides passed to XH2a QuantScheme."""
    if model_type not in DNPU_LAYERS or component not in COMPONENTS:
        raise ValueError("unsupported model or component")
    if component == "ple" and model_type == "qwen3_5":
        raise ValueError("the single-stream target has no PLE")
    graph = model.graph
    names = Counter(n.name for n in graph.node)
    overrides = set(extra_nodes)
    for node in graph.node:
        labels = [node.name, *node.input]
        if component == "trunk":
            for label in labels:
                for index in _LAYER.findall(label):
                    if int(index) >= DNPU_LAYERS[model_type]:
                        raise ValueError(f"{label} is outside the dNPU partition")
        if node.op_type == "Conv" and any(
            a.name == "dilations" and any(d > 1 for d in a.ints) for a in node.attribute
        ):
            raise ValueError(f"lower dilated convolution {node.name} before quantization")
        if node.op_type in {"MatMul", "Gemm", "Conv", "Einsum"}:
            if any(_HC_ROUTER.search(s) for s in labels):
                overrides.add(node.name)
    for name in overrides:
        if not name or names[name] != 1:
            raise ValueError(f"precision override needs one named node, got {name!r}")
    constants = {i.name for i in graph.initializer}
    inputs = [i.name for i in graph.input if i.name not in constants]
    outputs = [o.name for o in graph.output]
    if not inputs or not outputs:
        raise ValueError("expected nonempty ONNX inputs and outputs")
    return {
        "model_type": model_type, "component": component,
        "dnpu_layers": DNPU_LAYERS[model_type], "target": "xh2", "ncore": 2,
        "quant_type": TRUNK, "nodes": {n: SENSITIVE for n in sorted(overrides)},
        "inputs": inputs, "outputs": outputs,
    }


def calibration_data(model, path, plan):
    specs = {v.name: v.type.tensor_type for v in model.graph.input}
    arrays = []
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(plan["inputs"]):
            raise ValueError(f"calibration keys must equal {plan['inputs']}")
        for name in plan["inputs"]:
            x, spec = archive[name], specs[name]
            shape = tuple(d.dim_value for d in spec.shape.dim)
            if not spec.HasField("shape") or any(d <= 0 for d in shape):
                raise ValueError(f"{name} requires fixed ONNX input dimensions")
            dtype = onnx.helper.tensor_dtype_to_np_dtype(spec.elem_type)
            if x.shape != shape or x.dtype != dtype:
                raise ValueError(f"{name} expected {shape} {dtype}, got {x.shape} {x.dtype}")
            if not np.isfinite(x).all():
                raise ValueError(f"nonfinite values in {name}")
            if x.dtype == np.int64 and (x.min() < -(2**31) or x.max() >= 2**31):
                raise OverflowError(f"{name} cannot be represented in INT32")
            if x.dtype == np.float32 and (x.min() < -65504 or x.max() > 65504):
                raise OverflowError(f"{name} cannot be represented in FP16")
            arrays.append(x)
    return arrays


def compiler():
    from importlib.metadata import version
    import tiiny_export_env
    if version("tiiny-export-env") != "0.1.0":
        raise RuntimeError("expected tiiny-export-env==0.1.0")
    tiiny_export_env.activate()
    from tcim.builder.api import build_from_hmonnx
    return build_from_hmonnx


def build_golden(graph, out, plan, jobs):
    """Compile a chip-format golden HMONNX previously produced by QuantFlow."""
    build_from_hmonnx = compiler()
    base = plan["model_type"] + "_" + plan["component"]
    build_from_hmonnx(
        str(graph), output_name=base, target=plan["target"], ncore=plan["ncore"],
        batch=1, opt_level="O2", output_dir=str(out), work_dir=str(out / "tcim"),
        cpp_backend="v2", llm_opt=plan["component"] == "trunk",
        enable_xh2_stable_output=True, j=jobs,
        custom_msg=json.dumps({"model_type": plan["model_type"], "component": plan["component"]}),
    )
    result = out / (base + ".hmm")
    if not result.is_file() or not result.stat().st_size:
        raise RuntimeError(f"TCIM did not emit {result}")
    return result


def compile_hmm(graph_path, arrays, out, plan, device, jobs):
    # Imports match the public XH2 modelzoo 1.4 PTQ and compiler APIs.
    if platform.machine().lower() not in ("x86_64", "amd64"):
        raise RuntimeError("run the offline compiler on x86_64")
    compiler()
    try:
        import torch
        from xhquant.api import (
            DeviceType, HMONNXGoldenInference, QuantScheme, convert_onnx_to_hmonnx,
            create_quant_config, xhquant_init,
        )
    except ImportError as exc:
        raise RuntimeError(
            "install postmo-quantflow (xhquant), PyTorch and TCIM in tiiny-export-env v0.1.0"
        ) from exc
    base = plan["model_type"] + "_" + plan["component"]
    xhquant_init(out / "quant.log", debug=False)
    scheme = QuantScheme(target_device=DeviceType.XH2a, quant_type=plan["quant_type"],
                         nodes=plan["nodes"])
    cfg = create_quant_config(scheme)
    if plan["nodes"]:
        # Some XH2 releases require explicit per-node qspec entries even
        # when QuantScheme.nodes has been set.
        from xhquant.api.quant_type import parse_quant_format
        by_name = cfg.setdefault("nodes_cfg", {})
        for name, precision in plan["nodes"].items():
            fmt = parse_quant_format(precision)
            by_name[name] = {
                "w_cfg": {"quantizer": {"qspec": {
                    "fp_mode": fmt.fp_mode, "hidden_bit": fmt.hidden_bit, "man_bit": fmt.weight_bit,
                }}},
                "i_cfg": {"quantizer": {"qspec": {"hidden_bit": True, "man_bit": fmt.act_bit}}},
            }
    inputs = [torch.from_numpy(a) for a in arrays]
    quantized = out / (base + ".onnx")
    convert_onnx_to_hmonnx(
        str(graph_path), inputs, device_type=DeviceType.XH2a,
        out_hmonnx_file=str(quantized), quant_config=cfg,
        input_names=plan["inputs"], output_names=plan["outputs"],
    )
    session = HMONNXGoldenInference(str(quantized))
    session.to(device)
    session.save_golden = True
    session.golden_dir = str(out / "golden")
    session.step = 0
    cast = {torch.int64: torch.int32, torch.float32: torch.float16}
    with torch.inference_mode():
        session(*(x.to(device=device, dtype=cast.get(x.dtype, x.dtype)) for x in inputs))
    # The golden step writes the chip-format HMONNX, potentially accompanied
    # by external weights. Preserve all relative paths during compilation.
    candidates = list((out / "golden" / "step_0").glob("*.onnx"))
    if len(candidates) != 1:
        raise RuntimeError("expected one chip-format HMONNX from golden/step_0")
    return build_golden(candidates[0], out, plan, jobs)


def self_test():
    from onnx import TensorProto, helper, numpy_helper

    def info(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 4])

    def graph(layer):
        ops = []
        src = "x"
        for i, op in enumerate(("attn_hyper_connection", "mlp/gate_proj", "mlp/gate")):
            dst = f"y{i}"
            ops.append(helper.make_node("MatMul", [src, "w"], [dst], name=f"/layers/{layer}/{op}"))
            src = dst
        g = helper.make_graph(ops, "test", [info("x")], [info(src)],
                              [numpy_helper.from_array(np.eye(4, dtype=np.float32), "w")])
        model = helper.make_model(g)
        onnx.checker.check_model(model)
        return model

    model = graph(34)
    plan = export_plan(model, "qwen4_exp", "trunk")
    if plan["nodes"] != {"/layers/34/attn_hyper_connection": SENSITIVE,
                         "/layers/34/mlp/gate": SENSITIVE} or plan["quant_type"] != TRUNK:
        raise AssertionError(plan)
    try:
        export_plan(graph(35), "qwen4_exp", "trunk")
    except ValueError:
        pass
    else:
        raise AssertionError("incorrectly admitted Flash-Next layer 35")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sample.npz"
        x = np.arange(4, dtype=np.float32).reshape(1, 4)
        np.savez(path, x=x)
        np.testing.assert_array_equal(calibration_data(model, path, plan)[0], x)
    print("Validated mixed precision, 35/13 partition and named calibration inputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", nargs="?", type=Path)
    parser.add_argument("calibration", nargs="?", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--model-type", choices=DNPU_LAYERS, default="qwen4_moe")
    parser.add_argument("--component", choices=COMPONENTS, default="trunk")
    parser.add_argument("--w8-node", action="append", default=[], help="extra W8A16 node name")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--check-compiler", action="store_true", help="verify TCIM and print the CMake ABI check path")
    parser.add_argument("--from-golden", action="store_true", help="use graph.hmonnx plan.json output_dir, skipping PTQ")
    args = parser.parse_args()
    if args.check_compiler:
        import inspect
        import tiiny_export_env
        print("TCIM", inspect.signature(compiler()))
        print("-DTIINY_TCIM_HEADERS=" + str(tiiny_export_env.tcim_runtime_dir() / "include"))
        return
    if args.self_test:
        self_test()
        return
    if not (args.graph and args.calibration and args.output) or args.jobs < 1:
        parser.error("specify graph.onnx calibration.npz new_directory and a positive job count")
    path = args.graph.resolve(strict=True)
    if args.from_golden:
        plan = json.loads(args.calibration.read_text())
        if (plan["model_type"] not in DNPU_LAYERS or plan["component"] not in COMPONENTS
                or plan["target"] != "xh2" or plan["ncore"] != 2 or args.plan_only):
            parser.error("expected a TiinyQwen XH2 plan and --from-golden without --plan-only")
        out = args.output.resolve()
        out.mkdir(parents=True, exist_ok=False)
        print(build_golden(path, out, plan, args.jobs))
        return
    onnx.checker.check_model(str(path))
    model = onnx.load(path, load_external_data=False)
    plan = export_plan(model, args.model_type, args.component, args.w8_node)
    inputs = calibration_data(model, args.calibration, plan)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    if args.plan_only:
        print(out / "plan.json")
    else:
        print(compile_hmm(path, inputs, out, plan, args.device, args.jobs))


if __name__ == "__main__":
    main()
