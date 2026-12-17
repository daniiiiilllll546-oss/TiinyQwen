# Folded RMSNorm and PLE export

Run from the repository root with Python 3.12.

```sh
python -m pip install -r tools/onnx_export/requirements.txt
python tools/onnx_export/verify.py
python tools/onnx_export/export.py weights.npz graphs --block-size 8
```

The NPZ contains depthwise convolution `taps` in chronological order with shape
`[4H,1,4]` and the offset RMSNorm `offset` vector of length H. The verifier
uses the same exporter and creates its own deterministic fixtures. No download
or model checkpoint is required for verification.

The standalone graph accepts FP16 `prev_9`, `curr` and `r_alpha`. The combined
graph accepts the unscaled `raw` signal in FP32 before the 1/16 fold, so the
250000 spike can enter the graph. Normalization uses the folded 1e-6/256
epsilon. Both use four time slices with FP32 products, sums, SiLU and add.

By default the only residual output is FP16 `r_next`. The independent
`next_9` output carries the nine causal history slices. Verification compares
the standalone relative L2 error with 1.05 times the nearest-half error
floor. For folded spikes the relative bound is 1e-4. Both cases enforce
finite outputs, FP16 range and one ULP of the peak.

Use `--compensated` on export.py or fold_hc_scales.py only for diagnostics.
This adds a separate `r_correction` tensor to the diagnostic graph. Reconstruct
with `float32(r_next) + float32(r_correction)`. The checkpoint exporter keeps
its production graph unchanged and records the additional graph separately.
