---
license: apache-2.0
language:
  - en
library_name: blood-minilm
pipeline_tag: sentence-similarity
base_model: sentence-transformers/all-MiniLM-L6-v2
tags:
  - sentence-transformers
  - feature-extraction
  - embeddings
  - minilm
  - blood
  - cpu
  - simd
---

# all-MiniLM-L6-v2 (Pure Blood Binary Format)

Pre-exported weights of [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) for the **[blood-minilm](https://github.com/manireddy11/blood-minilm)** pure-Blood SIMD CPU inference engine.

## Files Included

| File | Size | Description |
| :--- | :---: | :--- |
| `word_embeddings.bin` | ~45 MB | Standalone `(30522, 384)` little-endian `f32` token embedding table (independently swappable) |
| `encoder_weights.bin` | ~42 MB | v2 48-byte header + position/token-type embeddings, LayerNorms, and 6 Transformer blocks (`f32`) |
| `encoder_weights_q8.bin` | ~12 MB | Per-channel `int8` quantized encoder (`3.74×` smaller, `0.9996` mean cosine vs. `f32`) |
| `vocab.txt` | ~227 KB | 30,522 WordPiece tokens |
| `unicode_table.bin` | 256 KB | Full 65,536-entry BMP Unicode normalization/splitting table for exact HF `AutoTokenizer` parity |
| `encoder_manifest.json` | ~20 KB | Architecture metadata & tensor layout manifest |

## Usage

```python
from blood_minilm import BloodSentenceTransformer

with BloodSentenceTransformer("manireddy11/all-MiniLM-L6-v2-blood") as model:
    embeddings = model.encode([
        "This is an example sentence",
        "Each sentence is converted to a 384-dimensional vector",
    ])
    print(embeddings.shape)  # (2, 384)
```

For lower disk/RAM footprint and faster cold starts:

```python
with BloodSentenceTransformer("manireddy11/all-MiniLM-L6-v2-blood", q8=True) as model:
    embeddings = model.encode(["Fast quantized CPU embeddings"])
```

## Attribution

Original model weights by [sentence-transformers](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), licensed under Apache-2.0.
