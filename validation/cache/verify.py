"""Recompute nearest-rank percentiles directly from captured nanoseconds."""
import csv
from pathlib import Path
import math

with (Path(__file__).parent / "samples.csv").open() as f:
    rows = list(csv.DictReader(f))

assert len(rows) == 202
for tier in ("L2", "L3"):
    samples = [r for r in rows if r["tier"] == tier]
    assert list(map(int, (r["sample"] for r in samples))) == list(range(1, 102))
    if tier == "L3":
        assert all(int(r["insert_ns"]) + int(r["restore_ns"]) == int(r["roundtrip_ns"]) for r in samples)
    for name in (("restore_ns",) if tier == "L2" else ("restore_ns", "insert_ns", "roundtrip_ns")):
        values = sorted(int(r[name]) for r in samples)
        assert values[0] > 0
        med, p99 = [values[math.ceil(q*len(values))-1] for q in (0.50, 0.99)]
        print(f"{tier} {name.removesuffix('_ns')} median_ms={med/1e6:.6f} p99_ms={p99/1e6:.6f}")
