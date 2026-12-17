"""Compare emitted FP16 outputs against an independent unrounded FP64 oracle."""
import tempfile
from pathlib import Path
import numpy as np
import onnxruntime as ort
if __package__:
    from .export import export, ALPHA, EPS_FOLD
else:
    from export import export, ALPHA, EPS_FOLD

if not __debug__ or ort.__version__ != "1.32.0":
    raise RuntimeError("Run with assertions enabled and onnxruntime==1.32.0")
opts = ort.SessionOptions()
opts.intra_op_num_threads = opts.inter_op_num_threads = 1
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL


def reference(x, residual, taps):
    out = residual.astype(np.float64).copy()
    for t in range(out.shape[1]):
        z = sum(x[:, t + 3*i].astype(np.float64) * taps[:, 0, i].reshape(4, -1)
                for i in range(4))
        out[:, t] += z / (1 + np.exp(-z))
    return out / 16


def check(path, inputs, ref, small, hist=None):
    session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    high, state = session.run(None, inputs)
    for part in (high, state):
        assert part.dtype == np.float16 and np.isfinite(part).all() and np.abs(part).max() < 65504
    if hist is not None:
        np.testing.assert_array_equal(state, hist)
    # This is the runtime reconstruction. No reference data enters the output.
    y = high.astype(np.float32)
    peak = float(np.max(np.abs(y)))
    assert peak < 65504
    x = np.float16(peak)
    ulp = float(np.nextafter(x, np.float16(np.inf))) - float(x)
    absmax = np.max(np.abs(y-ref))
    rel = np.linalg.norm(y-ref) / np.linalg.norm(ref)
    best_half = ref.astype(np.float16).astype(np.float64)
    floor = np.linalg.norm(best_half-ref) / np.linalg.norm(ref)
    single = np.linalg.norm(high.astype(np.float64)-ref) / np.linalg.norm(ref)
    print(f"{path.stem} single_fp16_rel_l2={single:.12g} nearest_fp16_floor={floor:.12g}")
    print(f"  FP16 peak={peak:.12g} ulp={ulp:.12g} max_abs_error={absmax:.12g} rel_l2={rel:.12g}")
    assert np.isfinite(y).all() and absmax <= ulp
    if small:
        assert single <= floor * 1.05
    else:
        assert single < 1e-4 and np.max(np.abs(high.astype(np.float64)-ref)) <= ulp
    print("  PASS")


def evaluate(width, b, path):
    rng = np.random.default_rng(42)
    taps = rng.normal(0, .1, size=(4*width, 1, 4)).astype(np.float16)
    w = rng.uniform(-.25, .25, size=width).astype(np.float32)
    export(path, taps, w, b)
    print(f"H={width} B={b} alpha={ALPHA} eps={EPS_FOLD}")
    # Identical generator, seed, shapes and precision to the original B=8 audit.
    x = rng.normal(size=(1, 9+b, 4, width)).astype(np.float16)
    r = rng.normal(size=(1, b, 4, width)).astype(np.float16)
    check(path/"ple.onnx", {"prev_9": x[:, :9], "curr": x[:, 9:], "r_alpha": r},
          reference(x, r.astype(np.float64)*16, taps), True, x[:, b:])
    raw = rng.uniform(-1, 1, size=x.shape).astype(np.float32)
    raw[:, :, :2] *= 1000
    raw[:, :, :2, 0] = 250000
    raw[:, :, 2:] *= .001
    raw64 = raw.astype(np.float64)
    norm64 = raw64 / np.sqrt(np.mean(raw64**2, axis=-1, keepdims=True) + 1e-6)
    norm64 *= 1 + w.astype(np.float64)
    check(path/"rms_ple.onnx", {"raw": raw}, reference(norm64, raw64[:, 9:], taps), False)


print("onnxruntime", ort.__version__, "CPUExecutionProvider")
assert ALPHA == 1/16 and EPS_FOLD == 1e-6/256
with tempfile.TemporaryDirectory() as tmp:
    for width in (2048, 2560):
        for b in (1, 4, 8):
            evaluate(width, b, Path(tmp))
print("PASS standalone PLE and folded RMSNorm + PLE, single FP16 output")
