#!/usr/bin/env python3
"""Stream Grawnch DR-V2-Q2_0 GGUF shard 1 into a TQTAIL2 file.

Usage: python tools/repack_flash_next_tail.py shard-00001-of-00002.gguf tail.bin

Requires NumPy. Install the matching llama.cpp gguf Python package for inputs
with dense quantization types other than Q4_0. GGUF must already use the
standard Qwen4Exp tiled value heads, offset-adjusted gammas and negative
exp(A_log). The output contains L35..47 and the final HC mixer, without PLE,
embeddings or lm_head. Input projections should be unfolded weights.
"""
import argparse
import math
import os
from pathlib import Path
import struct
import tempfile

import numpy as np


HEADER = struct.Struct("<8sI52x")
ENTRY = struct.Struct("<96sIIIIQQ")
Q2, Q4 = 42, 2
SIZES = {0: (1, 4), 1: (1, 2), 30: (1, 2), Q4: (32, 18), Q2: (64, 18)}
FUSED = {
    "hc_attn_down_inject": (("hc_attn_down", 320), ("hc_attn_inject", 4)),
    "hc_ffn_down_inject": (("hc_ffn_down", 320), ("hc_ffn_inject", 4)),
    "attn_qkv_gate": (("attn_qkv", 10240), ("attn_gate", 6144)),
    "ssm_beta_alpha": (("ssm_beta", 48), ("ssm_alpha", 48)),
    "ffn_gate_up_exps": (("ffn_gate_exps", 640), ("ffn_up_exps", 640)),
}


def unpack(file, fmt):
    fmt = struct.Struct("<" + fmt)
    return fmt.unpack(file.read(fmt.size))


def string(file):
    length, = unpack(file, "Q")
    if length > 16 << 20:
        raise ValueError("unreasonable GGUF string length")
    return file.read(length).decode("utf-8")


def skip(file, kind, n=1):
    if n > 1 << 30:
        raise ValueError("unreasonable GGUF array size")
    widths = (1, 1, 2, 2, 4, 4, 4, 1, None, None, 8, 8, 8)
    if kind == 8:
        for _ in range(n):
            length, = unpack(file, "Q")
            file.seek(length, os.SEEK_CUR)
    elif kind == 9:
        item, count = unpack(file, "IQ")
        if item == 9 or n != 1:
            raise ValueError("nested metadata arrays unsupported")
        skip(file, item, count)
    else:
        file.seek(widths[kind] * n, os.SEEK_CUR)


def directory(file):
    magic, version, count, metadata = unpack(file, "4sIQQ")
    if magic != b"GGUF" or version not in (2, 3):
        raise ValueError("expected little-endian GGUF v2/v3")
    alignment = 32
    for _ in range(metadata):
        key = string(file)
        kind, = unpack(file, "I")
        if key == "general.alignment" and kind == 4:
            alignment, = unpack(file, "I")
            if not alignment or alignment & (alignment - 1):
                raise ValueError("invalid alignment")
        elif key == "general.architecture" and kind == 8:
            if string(file) not in ("qwen4exp", "qwen4_exp"):
                raise ValueError("expected Qwen4Exp weights")
        else:
            skip(file, kind)
    tensors = {}
    for _ in range(count):
        name = string(file).removesuffix(".weight").removesuffix(".bias")
        dims, = unpack(file, "I")
        if dims not in (1, 2, 3, 4):
            raise ValueError("invalid GGUF rank")
        shape = unpack(file, "Q" * dims)
        kind, offset = unpack(file, "IQ")
        if name.startswith(("output_hc_", "blk.")):
            if name in tensors:
                raise ValueError("duplicate " + name)
            tensors[name] = (shape, kind, offset)
    start = (file.tell() + alignment - 1) & -alignment
    return start, tensors


def specs():
    def hc(prefix, inject):
        yield prefix + "norm", 32, 10240, 1, 1
        yield prefix + "down", 4, 320, 10240, 1
        yield prefix + "up", 4, 10240, 320, 1
        if inject:
            yield prefix + "inject", 4, 4, 10240, 1

    yield from hc("output_hc_", False)
    for layer in range(35, 48):
        p = f"blk.{layer}."
        yield from hc(p + "hc_attn_", True)
        yield from hc(p + "hc_ffn_", True)
        yield p + "ffn_gate_inp", 4, 512, 2560, 1
        yield p + "ffn_gate_inp_shexp", 32, 2560, 1, 1
        for role in ("gate", "up", "down"):
            r, c = (2560, 640) if role == "down" else (640, 2560)
            yield p + f"ffn_{role}_exps", 2, r, c, 512
            yield p + f"ffn_{role}_shexp", 4, r, c, 1
        if layer % 4 == 3:
            matrices = {"attn_q": 12288, "attn_k": 512, "attn_v": 512,
                        "indexer.q_proj": 512, "indexer.k_proj": 128}
            scalars = {"attn_q_norm": 256, "attn_k_norm": 256,
                       "indexer.q_norm": 128, "indexer.k_norm": 128}
            yield p + "attn_output", 4, 2560, 6144, 1
        else:
            matrices = {"attn_qkv": 10240, "attn_gate": 6144,
                        "ssm_alpha": 48, "ssm_beta": 48}
            scalars = {"ssm_conv1d": 40960, "ssm_dt": 48, "ssm_a": 48, "ssm_norm": 128}
            yield p + "ssm_out", 4, 2560, 6144, 1
        for name, rows in matrices.items():
            yield p + name, 4, rows, 2560, 1
        for name, rows in scalars.items():
            yield p + name, 32, rows, 1, 1


def resolve(tensors, name, bits, rows, cols, experts):
    first, source, height = 0, name, rows
    if name not in tensors:
        prefix, _, suffix = name.rpartition(".")
        for merged, parts in FUSED.items():
            offset = 0
            for part, count in parts:
                if part == suffix and prefix + "." + merged in tensors:
                    first, source, height = offset, prefix + "." + merged, sum(n for _, n in parts)
                offset += count
    if source not in tensors:
        raise ValueError(f"{name} missing from input shard")
    shape, kind, offset = tensors[source]
    if bits == 32:
        if math.prod(shape) != rows:
            raise ValueError(f"{name} wrong vector size {shape}")
        height, cols = 1, rows
    elif shape != ((cols, height) if experts == 1 else (cols, height, experts)):
        raise ValueError(f"{name} wrong matrix shape {shape}")
    if bits == 2 and kind != Q2:
        raise ValueError(f"{name} expected GGML_TYPE_Q2_0 (42), found {kind}")
    if kind in SIZES:
        block, size = SIZES[kind]
    else:
        from gguf import GGML_QUANT_SIZES, GGMLQuantizationType
        block, size = GGML_QUANT_SIZES[GGMLQuantizationType(kind)]
    if cols % block:
        raise ValueError(f"{name} misaligned block")
    return kind, offset, first, height, cols // block * size


def floats(raw, kind):
    if kind == 0:
        return raw.view("<f4")
    if kind == 1:
        return raw.view("<f2").astype("<f4")
    if kind == 30:
        return (raw.view("<u2").astype("<u4") << 16).view("<f4")
    from gguf import GGMLQuantizationType
    from gguf.quants import dequantize
    return dequantize(raw, GGMLQuantizationType(kind))


def q4_blocks(x):
    """GGML Q4_0 asymmetric endpoint, one FP16 scale per 32 weights."""
    x = x.reshape(x.shape[0], -1, 32)
    peak = np.take_along_axis(x, np.abs(x).argmax(-1, keepdims=True), axis=-1)
    d = peak / -8
    q = np.divide(x, d, out=np.zeros_like(x), where=d != 0)
    q = np.clip(q + 8.5, 0, 15).astype(np.uint8)
    return np.concatenate([d.astype("<f2").view(np.uint8), q[..., :16] | (q[..., 16:] << 4)], -1)


def pack(raw, bits, factor):
    """Match pack_q2 and pack_q4 in kernels_ref.cpp without decoding floats."""
    group = 2 if bits == 2 else 4
    a = raw.reshape(len(raw) // group, group, -1, 18).transpose(0, 2, 1, 3)
    scales = a[..., :2].copy().view("<f2")
    scales *= factor
    if not np.isfinite(scales).all():
        raise ValueError("invalid GGML scale")
    q = a[..., 2:]
    if bits == 2:
        # [pair,block,row,k/4] -> [pair,block,row,half,plane,lane]
        v = (q[..., None] >> np.array([0, 2, 4, 6], np.uint8)) & 3
        v = v.reshape(*q.shape[:-1], 2, 4, 8)
        q = v[..., 0, :] | (v[..., 1, :] << 2) | (v[..., 2, :] << 4) | (v[..., 3, :] << 6)
    else:
        q = q.reshape(*q.shape[:-1], 2, 8)
    q = q.swapaxes(2, 3).reshape(*q.shape[:2], -1)
    return np.concatenate([scales.view(np.uint8).reshape(*q.shape[:2], -1), q], axis=-1)


def factor_for(name):
    if name.endswith(("attn_output", "ssm_out", "ffn_down_shexp", "ffn_down_exps")):
        return 1 / 16
    if "hc_" in name and name.endswith(("_down", "_inject")):
        return 1 / 4
    return 1


def convert(src, dst, shared_q8=False):
    start, tensors = directory(src)
    plans = [(s, resolve(tensors, *s)) for s in specs()]
    end = os.fstat(src.fileno()).st_size
    dst.seek(HEADER.size + len(plans) * ENTRY.size)
    entries = []
    for (name, bits, rows, cols, experts), (kind, off, first, height, stride) in plans:
        if shared_q8 and bits==4 and name.endswith("_shexp"):
            bits=8
        if start + off + experts * height * stride > end:
            raise ValueError("truncated " + name)
        dst.seek((-dst.tell()) % 64, os.SEEK_CUR)
        offset = dst.tell()
        scale = factor_for(name)
        for expert in range(experts):
            src.seek(start + off + (expert * height + first) * stride)
            count = 1 if bits == 32 else rows
            for r in range(0, count, 512):
                n = min(count - r, 512)
                raw = np.frombuffer(src.read(stride * n), np.uint8).reshape(n, stride)
                if bits==8:
                    from fold_hc_scales import pack_q8
                    result=pack_q8(floats(raw,kind)*scale)
                elif bits == 32:
                    result = floats(raw, kind).astype("<f4")
                    if not np.isfinite(result).all():
                        raise ValueError("invalid " + name)
                else:
                    if bits == 4 and kind != Q4:
                        raw = q4_blocks(floats(raw, kind))
                    result = pack(raw, bits, scale)
                dst.write(result.tobytes())
        entries.append(ENTRY.pack(name.encode(), bits, rows, cols, experts, offset, dst.tell() - offset))
    dst.seek(0)
    dst.write(HEADER.pack(b"TQTAIL2", len(entries)))
    dst.writelines(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shared-q8", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    with args.shard.open("rb") as src, tempfile.NamedTemporaryFile(
            dir=args.output.parent, delete=False) as dst:
        try:
            convert(src, dst,args.shared_q8)
            dst.flush()
            os.link(dst.name, args.output)
        finally:
            os.unlink(dst.name)


if __name__ == "__main__":
    main()
