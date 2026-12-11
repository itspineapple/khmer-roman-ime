# Credits

## Samdei Type Mini: romanized Khmer to Khmer script

The conversion runs **Samdei Type Mini**, a model by **Mengsay Loem** and The Samdei Type Authors.

- Model: [samdei/samdei-type-mini](https://huggingface.co/samdei/samdei-type-mini), revision `v4.0`
- Code: [Samdei-Labs/samdei-type](https://github.com/Samdei-Labs/samdei-type)
- Release article: [Samdei Type: open models that turn romanized Khmer into Khmer script](https://huggingface.co/blog/mengsay/samdei-type)
- Technical report: [Samdei Type: Learning Romanized Khmer Transliteration Without a Spelling Standard](https://github.com/Samdei-Labs/samdei-type/blob/main/paper/samdei-type.pdf)
- License: Apache-2.0, Copyright 2026 The Samdei Type Authors

What this project uses:

- `model/encoder_kv.int8.onnx`, `decoder_step.int8.onnx` and `vocab.json` are copied unmodified from the model
  repository, with its `LICENSE` and `NOTICE` next to them. The `NOTICE` also credits the datasets the model was
  built from.
- `core/samdei_decoder.cpp` is a C++ port of `src/samdei_type/onnx_infer.py` from the code repository (same beam
  search and stopping rule). The word-LM rerank is not ported.
- `tools/golden.py` runs that original Python code to produce `tests/golden.json`, which the C++ port is tested
  against.

The model was not fine-tuned or otherwise changed.

```bibtex
@misc{samdei-type-2026,
  title  = {Samdei Type: Learning Romanized Khmer Transliteration Without a Spelling Standard},
  author = {Mengsay Loem},
  year   = {2026},
  note   = {Technical report},
  url    = {https://github.com/Samdei-Labs/samdei-type/blob/main/paper/samdei-type.pdf}
}
```

## Libraries

- [fcitx5](https://github.com/fcitx/fcitx5): input method framework on Linux; the addon links against it. LGPL-2.1-or-later.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) by Microsoft: runs the model. MIT.
- [nlohmann/json](https://github.com/nlohmann/json) v3.11.3 by Niels Lohmann: `third_party/nlohmann/json.hpp`, unmodified. MIT.
