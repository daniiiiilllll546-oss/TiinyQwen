"""Export the standalone and folded RMSNorm + PLE ONNX graphs."""
import argparse
from pathlib import Path
import sys
import numpy as np
import onnx
from onnx import helper as h, TensorProto as T, numpy_helper as nh

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.fold_hc_scales import ALPHA, EPS_FOLD, build_ple_graph


def combined(taps, offset, block_size=8, compensated=False):
    """The FP32 boundary precedes folding. Spikes may exceed FP16 range there."""
    model = build_ple_graph(taps, block_size, compensated=compensated)
    width = taps.shape[0] // 4
    if offset.shape != (width,) or not np.isfinite(offset).all():
        raise ValueError("expected one finite offset per hidden channel")
    g = model.graph
    nodes = []

    def op(name, output, *inputs, **attrs):
        nodes.append(h.make_node(name, list(inputs), [output], name=output, **attrs))

    for name, value in (("norm_alpha", ALPHA), ("fold_eps", EPS_FOLD),
                        ("gain", 1 + offset.astype(np.float32))):
        g.initializer.append(nh.from_array(np.asarray(value, np.float32), name))
    for name, value in (("begin", 9), ("end", 9 + block_size), ("zero", 0)):
        g.initializer.append(nh.from_array(np.array([value], np.int64), name))
    op("Mul", "scaled_input", "raw", "norm_alpha")
    op("Cast", "highway16", "scaled_input", to=T.FLOAT16)
    op("Cast", "highway32", "highway16", to=T.FLOAT)
    op("Mul", "squares", "highway32", "highway32")
    op("ReduceMean", "mean", "squares", axes=[3], keepdims=1)
    op("Add", "variance", "mean", "fold_eps")
    op("Sqrt", "denominator", "variance")
    op("Div", "unit", "highway32", "denominator")
    op("Mul", "norm", "unit", "gain")
    op("Cast", "norm16", "norm", to=T.FLOAT16)
    op("Slice", "prev_9", "norm16", "zero", "begin", "axis")
    op("Slice", "curr", "norm16", "begin", "end", "axis")
    op("Slice", "r_alpha", "highway16", "begin", "end", "axis")
    del g.input[:]
    g.input.append(h.make_tensor_value_info("raw", T.FLOAT, [1, 9 + block_size, 4, width]))
    nodes.extend(g.node)
    del g.node[:]
    g.node.extend(nodes)
    g.name = "folded_rms_ple"
    onnx.checker.check_model(model, full_check=True)
    return model


def export(directory, taps, offset, block_size, compensated=False):
    directory.mkdir(exist_ok=True, parents=True)
    for name, model in (("ple", build_ple_graph(taps, block_size, compensated=compensated)),
                        ("rms_ple", combined(taps, offset, block_size, compensated))):
        onnx.save(model, directory / f"{name}.onnx")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="NPZ with taps [4H,1,4] and offset [H]")
    parser.add_argument("output", type=Path)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--compensated",action="store_true")
    args = parser.parse_args()
    with np.load(args.weights, allow_pickle=False) as src:
        export(args.output, src["taps"], src["offset"], args.block_size,args.compensated)
