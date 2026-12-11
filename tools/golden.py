"""Writes tests/golden.json: the reference beam search (samdei_type/onnx_infer.py) on a few inputs.

    python -I tools/golden.py <samdei-type checkout>/src model tests/golden.json

The committed file was made with onnxruntime 1.32.0.
"""
import json
import sys

sys.path.insert(0, sys.argv[1])
from samdei_type.onnx_infer import OnnxConverter  # noqa: E402

conv = OnnxConverter(sys.argv[2])
inputs = ["knhom jong tov phsar", "ot mean wifi te", "sok sabay te", "nh", "bong", "arkun chran",
          "tomorrow knhom tov", "kmeng2", "tic2", "Knhom", "x"]
out = {s: conv.beam(s, k=5) for s in inputs}
with open(sys.argv[3], "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
for s, r in out.items():
    print(s, "->", [t for t, _ in r])
