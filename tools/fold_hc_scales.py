#!/usr/bin/env python3
"""Fold a four-stream Qwen checkpoint before quantization.

    python tools/fold_hc_scales.py HF_DIRECTORY NEW_DIRECTORY [--flash-next]
    python tools/fold_hc_scales.py --self-test

Requires numpy, ml_dtypes, safetensors, onnx. The output is for TiinyQwen.
The graph exporter must consume fold_config.json, omit the original HC
divisions and use ple_conv.onnx in place of the depthwise dilated convolution.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

ALPHA = 1.0 / 16
HC_SCALE = 1.0 / 4
EPS_FOLD = 1e-6 * ALPHA**2
_TRUNK_PROJ = re.compile(
    r"layers\.\d+\.(linear_attn\.out_proj|self_attn\.o_proj|"
    r"mlp\.(experts(?:\.\d+)?|shared_expert)\.down_proj)$"
)
_CONV = "layers.1.ple.conv1d.weight"


def fold_factor(name):
    """Return the pre-quantization multiplier for one original tensor."""
    key = name.removesuffix(".weight")
    leaf = key.rsplit(".", 1)[-1]
    if leaf in ("input_mix_weight_down", "block_inject_weight", "W_down", "W_inject"):
        return HC_SCALE
    parts = key.split(".")
    if any(prefix in parts for prefix in ("mtp", "dflash2", "draft_model", "visual")):
        return 1.0
    if leaf == "embed_tokens" or key.endswith("layers.1.ple.value_proj"):
        return ALPHA
    return ALPHA if _TRUNK_PROJ.search(key) else 1.0


def norm_epsilon(name, flash_next=False):
    key = "." + name.removesuffix(".weight")
    scaled = key.endswith((".hc_norm", ".ple.norm_query", ".ple.norm_conv"))
    if flash_next and key.endswith(".dflash2.hidden_norm"):
        scaled = True
    return EPS_FOLD if scaled else 1e-6


def build_ple_graph(weights, block_size=8, *, compensated=False):
    """Lower [4*H,1,4] depthwise weights into four broadcast slice products.

    prev_9 and curr are the normalized history and current inputs. r_alpha
    already includes the scaled value projection. The state output advances
    by the full block. For a rejected suffix retain the corresponding prefix
    of curr and shift prev_9 by just the accepted length.
    """
    from onnx import TensorProto, checker, helper, numpy_helper

    weights = np.asarray(weights, dtype=np.float16)
    if weights.ndim == 3 and weights.shape[1] == 1:
        weights = weights[:, 0, :]
    if (weights.ndim != 2 or weights.shape[1] != 4 or weights.shape[0] % 4
            or not np.isfinite(weights).all()):
        raise ValueError("expected finite PLE conv weights of shape [4*H,1,4]")
    h = weights.shape[0] // 4
    if not 1 <= h <= 4096 or not 1 <= block_size <= 4096 - 9:
        raise ValueError("PLE 4D shape exceeds the hardware limit")

    nodes, initializers = [], []

    def op(kind, inputs, output, **attrs):
        nodes.append(helper.make_node(kind, inputs, [output], name=output, **attrs))
        return output

    def const(name, values, dtype=np.int64):
        initializers.append(numpy_helper.from_array(np.array(values, dtype=dtype), name))
        return name

    def tensor(name, length):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT16, [1, length, 4, h])

    joined = op("Concat", ["prev_9", "curr"], "joined", axis=1)
    axis = const("axis", [1])

    def time_slice(name, start, length):
        begin = const(f"{name}_start", [start])
        end = const(f"{name}_end", [start + length])
        return op("Slice", [joined, begin, end, axis], name)

    total = None
    for i, start in enumerate((0, 3, 6, 9)):
        x = time_slice(f"x{i}", start, block_size)
        x = op("Cast", [x], f"x{i}_fp32", to=TensorProto.FLOAT)
        w = const(f"w{i}", weights[:, i].reshape(1, 1, 4, h), np.float32)
        product = op("Mul", [x, w], f"tap{i}")
        total = product if total is None else op("Add", [total, product], f"sum{i}")
    sigmoid = op("Sigmoid", [total], "sigmoid")
    silu = op("Mul", [total, sigmoid], "silu")
    alpha = const("alpha", ALPHA, np.float32)
    post = op("Mul", [silu, alpha], "scaled")
    residual = op("Cast", ["r_alpha"], "residual32", to=TensorProto.FLOAT)
    acc = op("Add", [residual, post], "accumulator")
    high = op("Cast", [acc], "r_next", to=TensorProto.FLOAT16)
    outputs = [tensor("r_next", block_size), tensor("next_9", 9)]
    if compensated:
        # Keep the rounding residue on the FP16 interface. A consumer adds
        # both components in FP32 before the next normalization or projection.
        rounded = op("Cast", [high], "rounded", to=TensorProto.FLOAT)
        error = op("Sub", [acc, rounded], "error")
        op("Cast", [error], "r_correction", to=TensorProto.FLOAT16)
        outputs.append(tensor("r_correction", block_size))
    time_slice("next_9", block_size, 9)
    graph = helper.make_graph(
        nodes, "tiiny_ple",
        [tensor("prev_9", 9), tensor("curr", block_size), tensor("r_alpha", block_size)],
        outputs,
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    checker.check_model(model, full_check=True)
    return model


def _fold_file(src, dst, manifest, flash_next, block_size, compensated):
    """Preserve all metadata, offsets and unrelated tensor bytes.

    Work in bounded chunks even for stacked MoE weights. Read the offsets
    only after safetensors has checked their ranges and lack of overlap.
    """
    import ml_dtypes
    from safetensors import safe_open

    types = {"BF16": ml_dtypes.bfloat16, "F16": "<f2", "F32": "<f4", "F64": "<f8"}
    with safe_open(src, framework="numpy") as sf, src.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        entries = json.loads(f.read(size))
        names = sf.keys()
    shutil.copyfile(src, dst)
    with dst.open("r+b") as f:
        for name in names:
            if norm_epsilon(name, flash_next) == EPS_FOLD:
                manifest["epsilon_overrides"][name.removesuffix(".weight")] = EPS_FOLD
            factor = fold_factor(name)
            is_conv = name.endswith(_CONV)
            if factor == 1.0 and not is_conv:
                continue
            spec = entries[name]
            if spec["dtype"] not in types:
                raise ValueError(f"{name} must be folded before quantization")
            dtype = types[spec["dtype"]]
            start, end = spec["data_offsets"]
            offset = 8 + size + start
            if is_conv:
                if manifest["ple_graph"] or end - start > 4096 * 4 * 4 * 8:
                    raise ValueError("duplicate or oversized PLE convolution")
                f.seek(offset)
                weights = np.frombuffer(f.read(end - start), dtype=dtype).reshape(spec["shape"])
                graph = build_ple_graph(weights, block_size)
                manifest["ple_graph"] = "ple_conv.onnx"
                (dst.parent / manifest["ple_graph"]).write_bytes(graph.SerializeToString())
                if compensated:
                    precise = build_ple_graph(weights, block_size, compensated=True)
                    manifest["ple_compensated_graph"] = "ple_compensated.onnx"
                    (dst.parent / manifest["ple_compensated_graph"]).write_bytes(precise.SerializeToString())
                continue
            if name in manifest["folded_weights"]:
                raise ValueError(f"duplicate tensor {name}")
            manifest["folded_weights"][name] = factor
            chunk = 8 << 20
            for pos in range(offset, offset + end - start, chunk):
                f.seek(pos)
                n = min(chunk, offset + end - start - pos)
                data = np.frombuffer(f.read(n), dtype=dtype)
                values = data.astype(np.float64 if spec["dtype"] == "F64" else np.float32)
                if data.nbytes != n or not np.isfinite(values).all():
                    raise ValueError(f"truncated or nonfinite tensor {name}")
                values *= factor
                f.seek(pos)
                f.write(values.astype(dtype).tobytes())


def fold_checkpoint(src, dst, flash_next=False, block_size=8, compensated=False):
    """Create a new folded checkpoint directory and return its graph metadata."""
    src, dst = Path(src), Path(dst)
    directory = src if src.is_dir() else src.parent
    if dst.exists():
        raise FileExistsError(dst)
    if (directory / "fold_config.json").exists():
        raise ValueError("checkpoint is already folded")
    config_path = directory / "config.json"
    if config_path.is_file():
        model_type = json.loads(config_path.read_text()).get("model_type", "")
        if model_type.startswith("qwen3_5"):
            raise ValueError("single-stream qwen3_5 uses the original checkpoint")
        flash_next = flash_next or model_type.startswith("qwen4_exp")
    files = sorted(src.glob("*.safetensors")) if src.is_dir() else [src]
    if not files:
        raise ValueError("no safetensors files")
    manifest = {
        "alpha": ALPHA, "hc_scale": HC_SCALE, "epsilon_fold": EPS_FOLD,
        "norm_accumulation": "float32", "ple_post_silu_scale": ALPHA,
        "block_size": block_size, "ple_graph": None, "folded_weights": {},
        "epsilon_overrides": {"dflash2.hidden_norm": EPS_FOLD} if flash_next else {},
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as temp:
        stage = Path(temp) / "checkpoint"
        stage.mkdir()
        for path in files:
            _fold_file(path, stage / path.name, manifest, flash_next, block_size, compensated)
        if not manifest["folded_weights"]:
            raise ValueError("no matching weight names")
        if src.is_dir():
            for path in directory.glob("*.json"):
                if path.name.endswith(".safetensors.index.json"):
                    expected = set(json.loads(path.read_text())["weight_map"].values())
                    if not expected.issubset({p.name for p in files}):
                        raise ValueError("incomplete safetensors checkpoint")
                shutil.copyfile(path, stage / path.name)
        (stage / "fold_config.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(dst)
    return manifest


_IQ4 = np.array([-127, -104, -83, -65, -49, -35, -22, -10,
                 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)


def pack_q8(x):
    x = np.asarray(x, dtype=np.float32).reshape(-1,32)
    d = (np.max(np.abs(x),axis=1)/127).astype("<f2")
    if not np.isfinite(d).all():
        raise ValueError("invalid Q8 scale")
    q = np.rint(x / np.where(d!=0,d,1)[:,None]).clip(-127,127).astype("i1")
    return np.concatenate([d[:,None].view("u1"),q.view("u1")],1)


def pack_q4(x):
    """GGML Q4_0. Low nibble stores lanes 0..15 and high nibble 16..31."""
    x = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    if not np.isfinite(x).all() or np.any(np.abs(x) > 65504):
        raise ValueError("invalid Q4_0 weights")
    d = x[np.arange(len(x)), np.abs(x).argmax(axis=1)] / -8
    scaled = x / np.where(d == 0, 1, d)[:, None]
    q = np.clip(scaled + 8.5, 0, 15).astype(np.uint8)
    out = np.empty((len(x), 18), np.uint8)
    out[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q[:, :16] | (q[:, 16:] << 4)
    return out


def pack_iq4(x):
    """Fit one scale per 32 weights, emit d:fp16 + 16 pairs of code indices."""
    x = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite PLE values")
    bound = x[np.arange(len(x)), np.abs(x).argmax(axis=1)]
    scale = -bound / 127
    cuts = .5 * (_IQ4[:-1] + _IQ4[1:])
    for step in range(3):
        q = np.searchsorted(cuts, x / np.where(scale == 0, 1, scale)[:, None]).astype(np.uint8)
        if step < 2:
            values = _IQ4[q]
            scale = (x * values).sum(axis=1) / (values * values).sum(axis=1)
    out = np.empty((len(x), 18), np.uint8)
    d = scale.astype("<f2")
    if not np.isfinite(d).all():
        raise ValueError("PLE scale overflows FP16")
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q[:, :16] | (q[:, 16:] << 4)
    return out


def _host_tensors(root):
    """Iterate just the matching views, keeping at most one shard mapped."""
    import ml_dtypes
    from safetensors import safe_open
    types = {"BF16": ml_dtypes.bfloat16, "F16": "<f2", "F32": "<f4"}
    files = sorted(root.glob("*.safetensors")) if root.is_dir() else [root]
    for path in files:
        with safe_open(path, framework="numpy") as sf, path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(length))
            for name in sf.keys():
                match = re.search(r"\.layers\.1\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$", name)
                norm = re.search(r"\.layers\.(\d+)\.self_attn\.indexer\.([qk])_layernorm\.weight$", name)
                if not match and not norm:
                    continue
                spec = header[name]
                data = np.memmap(path, types[spec["dtype"]], "r",
                                 offset=8 + length + spec["data_offsets"][0], shape=tuple(spec["shape"]))
                if match:
                    yield "ple", int(match[1]), data
                else:
                    yield norm[2], int(norm[1]), data
                del data


def pack_host(root, dest, flash_next=False, ple_format="IQ4_NL"):
    """Publish exactly the 128 raw shards and two layer-major QSA sidecars."""
    pack = {"IQ4_NL": pack_iq4, "Q8_0": pack_q8, "Q4_0": pack_q4}[ple_format]
    rows, dim, layers = (2500012, 160, 35) if flash_next else (1250028, 128, 40)
    seen, offsets = set(), {"q": {}, "k": {}}
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "host"
        (stage / "ple").mkdir(parents=True)
        for tag, idx, tensor in _host_tensors(Path(root)):
            if tag != "ple":
                if idx < layers:
                    if tensor.size != 128 or idx in offsets[tag] or not np.isfinite(tensor).all():
                        raise ValueError(f"bad {tag} indexer norm at {idx}")
                    offsets[tag][idx] = tensor.astype("<f4").reshape(-1)
                continue
            if idx in seen or idx not in range(128) or tensor.shape != (rows, dim):
                raise ValueError(f"unexpected PLE shard {idx} with shape {tensor.shape}")
            seen.add(idx)
            with (stage / "ple" / f"{idx:03d}.bin").open("xb") as f:
                for start in range(0, rows, 8192):
                    pack(tensor[start:start+8192]).tofile(f)
                f.write(bytes(-f.tell() % 4096))
        if len(seen) != 128:
            raise ValueError(f"expected 128 PLE shards, got {len(seen)}")
        for tag, by_layer in offsets.items():
            if sorted(by_layer) != list(range(3, layers, 4)):
                raise ValueError(f"incomplete {tag} indexer norms")
            with (stage / f"{tag}_norm.bin").open("xb") as f:
                for layer in sorted(by_layer):
                    by_layer[layer].tofile(f)
        stage.rename(dest)


def self_test():
    from onnx.reference import ReferenceEvaluator
    from safetensors.numpy import load_file, save_file
    import ml_dtypes

    rng = np.random.default_rng(42)
    q8 = np.linspace(-1,1,32,dtype=np.float32)[None,:]*np.array([[127],[0],[.5]],np.float32)
    packed = pack_q8(q8)
    assert packed.shape==(3,34)
    scale = packed[:,:2].copy().view("<f2").astype(np.float32)
    assert np.all(np.abs(scale*packed[:,2:].view("i1")-q8)<=.5001*scale)
    print("Q8_0 row roundtrip within half a quantization step PASS")
    q4 = np.tile(np.arange(-8, 8, dtype=np.float32), 2)
    packed = pack_q4(q4)
    assert np.all(packed[:, 2:] == np.arange(16) * 17)
    assert packed[0, :2].copy().view("<f2")[0] == 1
    test = np.tile(_IQ4, 2)[None, :] * np.array([[0], [0.125], [-0.5]])
    packed = pack_iq4(test)
    code = np.hstack((packed[:, 2:] & 15, packed[:, 2:] >> 4))
    scale = packed[:, :2].copy().view("<f2")
    np.testing.assert_array_equal(scale * _IQ4[code], test)
    conv = rng.normal(0, .1, size=(128, 1, 4)).astype(np.float16)
    name = "model.language_model.layers.1."
    tensors = {
        name + "ple.conv1d.weight": conv,
        name + "ple.norm_query.weight": np.ones(32, np.float32),
        name + "mlp.experts.down_proj": rng.normal(size=(8, 8)).astype(ml_dtypes.bfloat16),
        name + "attn_hyper_connection.input_mix_weight_down.weight": np.ones(8, np.float16),
        "mtp.layers.0.mlp.experts.down_proj": np.ones(16, np.float32),
    }
    with tempfile.TemporaryDirectory() as temp:
        src, dst = Path(temp) / "test.safetensors", Path(temp) / "out"
        save_file(tensors, src)
        cfg = fold_checkpoint(src, dst, flash_next=True)
        if cfg["epsilon_overrides"] != {"dflash2.hidden_norm": EPS_FOLD,
                                         name + "ple.norm_query": EPS_FOLD}:
            raise AssertionError("incorrect epsilon overrides")
        result = load_file(dst / src.name)
        for key, factor in zip(tensors, (1., 1., ALPHA, .25, 1.), strict=True):
            np.testing.assert_array_equal(result[key], tensors[key].astype(np.float32) * factor)

    for b in (1, 4, 8):
        graph = build_ple_graph(conv, b)
        joined = rng.normal(size=(1, 9 + b, 4, 32)).astype(np.float16)
        residual = rng.normal(size=(1, b, 4, 32)).astype(np.float16)
        y, state = ReferenceEvaluator(graph).run(None, {
            "prev_9": joined[:, :9], "curr": joined[:, 9:], "r_alpha": residual,
        })
        np.testing.assert_array_equal(state, joined[:, b:])
        ref = residual.astype(np.float64)
        for t in range(b):
            x = joined[:, t:t+10:3].reshape(4, -1).astype(np.float64)
            z = (x * conv[:, 0, :].T).sum(axis=0).reshape(4, 32)
            ref[0, t] += ALPHA * z / (1. + np.exp(-z))
        error = np.linalg.norm(y - ref) / np.linalg.norm(ref)
        if not error < 1.5e-3:
            raise AssertionError(f"FP16 B={b} relative L2 {error}")
        print(f"FP16 PLE B={b} relative L2 {error:.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path, nargs="?")
    parser.add_argument("dst", type=Path, nargs="?")
    parser.add_argument("--flash-next", action="store_true")
    parser.add_argument("--block-size", type=int, default=8, choices=(1, 4, 8))
    parser.add_argument("--compensated", action="store_true")
    parser.add_argument("--ple-format", choices=("Q8_0","Q4_0", "IQ4_NL"), default="IQ4_NL")
    parser.add_argument("--pack-host", action="store_true", help="export packed PLE shards and QSA offsets only")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    if args.pack_host and args.src and args.dst:
        pack_host(args.src, args.dst, args.flash_next, args.ple_format)
    elif args.src and args.dst:
        output = fold_checkpoint(args.src, args.dst, args.flash_next, args.block_size,args.compensated)
        print(f"Folded {len(output['folded_weights'])} tensors in {args.dst}")
    elif args.src or args.dst or not args.self_test:
        parser.error("specify src and dst or --self-test")
