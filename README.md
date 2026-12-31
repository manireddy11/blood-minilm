# blood-minilm

A pure [Blood](https://blood-lang.org) CPU inference engine for `sentence-transformers/all-MiniLM-L6-v2` (and other BERT-family encoders such as `BAAI/bge-small-en-v1.5`) with an independently swappable token-to-embedding lookup table, SIMD-accelerated multi-core batching, optional per-channel `int8` quantization, and a drop-in Python client.

- **647 KB native binary** — zero PyTorch, ONNX, or Python runtime dependencies after compilation.
- **Verified numerical parity (`<= 1e-5`)** against PyTorch across 296 STS-B sentences (`max_abs_diff = 3.28e-07`, `min_cos = 0.99999988`, Spearman `0.790554` with `0.0` delta) and `BAAI/bge-small-en-v1.5` (`max_abs_diff <= 1.61e-07`).
- **Faster than PyTorch CPU** — `336.5 sent/s` (`2.97 ms/sent`) on 2 CPU cores vs. PyTorch CPU `199.8 sent/s` (`5.00 ms/sent`), a **`1.68×` speedup**, with `110 ms` F32 (`62 ms` Q8) cold start.
- **Full BMP Unicode tokenizer parity** — exact token ID parity with Hugging Face `AutoTokenizer` across ASCII, Cyrillic, Greek, Vietnamese, accented European scripts, rare punctuation, and mixed CJK.
- **Swappable token embeddings** — `word_embeddings.bin` is stored separately from `encoder_weights.bin`, supporting full-matrix hot-swaps or live single-token overwrites in a running worker.

---

## Quickstart

### 1. Prerequisites
- **Linux / WSL2:** **Blood `0.0.28`** (install via [blood-lang.org](https://blood-lang.org)) and `clang-19` / `lld`
- **Windows 10/11 (x86-64):** **Blood `0.0.28`** (experimental Windows release via `install.ps1`), **LLVM 16+** (`clang.exe` and `lld-link.exe`), and **Visual Studio Build Tools** with the C++ desktop workload and Windows 10/11 SDK
- **Python 3.9+** (only needed once to export weights from Hugging Face, or to use the Python client)

### 2. Export Weights & Build

#### Linux / WSL2 / macOS
```bash
git clone https://github.com/manireddy11/blood-minilm.git
cd blood-minilm

# Export all-MiniLM-L6-v2 weights (f32 + int8 Q8 + BMP Unicode table + golden fixtures)
pip install -r tools/requirements.txt
python3 tools/export_minilm.py --out-dir weights

# Verify and compile native binary (647 KB)
BLOOD_CC=clang-19 blood check
BLOOD_CC=clang-19 blood lint
BLOOD_CC=clang-19 blood test
BLOOD_CC=clang-19 blood build -o ./minilm_cli
```

#### Windows (PowerShell)
```powershell
git clone -c core.autocrlf=false -c core.eol=lf https://github.com/manireddy11/blood-minilm.git
cd blood-minilm

# Install Blood 0.0.28 (per-user, zero-UAC) after installing LLVM + VS C++ Build Tools
Invoke-WebRequest -UseBasicParsing "https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.ps1" -OutFile install.ps1
powershell -File install.ps1 -Version 0.0.28

# Export weights and build minilm_cli.exe
pip install -r tools/requirements.txt
python tools/export_minilm.py --out-dir weights
blood check
blood lint
blood test
blood build -o minilm_cli.exe
.\minilm_cli.exe "Hello world"
```

### 3. Use from Python (Drop-In `SentenceTransformer` Client)
```bash
pip install -e .
```

```python
from blood_minilm import BloodSentenceTransformer

# Point to a local weights folder OR a Hugging Face Hub repo ID (auto-downloaded & cached)
with BloodSentenceTransformer("weights") as model:
    # Single sentence -> np.ndarray shape (384,), dtype=float32
    vec = model.encode("The quick brown fox jumps over the lazy dog.")

    # Large dataset -> chunked multi-core streaming with flat RAM usage
    embs = model.encode(corpus_texts, batch_size=64, show_progress_bar=True)

    # Or stream 1M+ rows from a generator without loading all texts into RAM
    for batch_vecs in model.encode_stream(line_generator, batch_size=128):
        index.add(batch_vecs)

    # Built-in cosine similarity search
    hits = model.semantic_search("sleepy kitten", ["quantum physics", "a napping cat"], top_k=1)

    # Live in-memory token vector overwrite (e.g. token_id 7592 = "hello")
    model.overwrite_token(7592, [0.0] * 384)
```

Use `q8=True` for `3.74×` smaller encoder weights (`11.6 MB` vs `43.4 MB`) and faster cold starts (`62 ms` vs `110 ms`) at `0.9996` mean cosine similarity.

### 4. Use Other BERT-Family Models (Zero Code Changes)
The v2 binary header stores architecture dimensions, pooling mode (`Mean` / `Cls` / `Max`), L2 normalization, and `LayerNorm` epsilon automatically:

```bash
python3 tools/export_minilm.py --model BAAI/bge-small-en-v1.5 --out-dir weights_bge
./minilm_cli --weights-dir weights_bge "Hello world"
```

---

## CLI Reference

```bash
# Single sentence -> JSON 384-d vector
./minilm_cli "Hello world"

# Persistent JSONL stdio worker (used by BloodSentenceTransformer)
./minilm_cli --weights-dir weights --serve-stdio [--q8]

# Swap entire word embedding matrix or zero a specific token ID
./minilm_cli --swap-word-embeddings custom_word_embeddings.bin "Hello world"
./minilm_cli --zero-token 7592 "Hello world"

# Semantic search from JSON request
./minilm_cli --search-json query.json
```

---

## Benchmarks & Parity (2× Intel Xeon Platinum 8481C vCPUs, AVX2/FMA)

| Engine / Mode | 100 STS-B Sentences | Latency / Sent | Throughput | Cold Load | Parity vs. PyTorch |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Blood Scalar (1T) | 6,387.1 ms | 63.87 ms | 15.7 sent/s | ~110 ms | `max_diff <= 3.3e-7` |
| PyTorch CPU (1T) | 789.9 ms | 7.90 ms | 126.6 sent/s | ~1,200+ ms | Reference |
| Blood SIMD `f32x8` (1T) | 606.3 ms | 6.06 ms | 164.9 sent/s | 109.4 ms | `max_diff = 3.28e-7` |
| PyTorch CPU (2T) | 500.5 ms | 5.00 ms | 199.8 sent/s | ~1,200+ ms | Reference |
| **Blood SIMD `f32x8` (2T)** | **297.2 ms** | **2.97 ms** | **336.5 sent/s** | **109.4 ms** | **`min_cos = 0.99999988`** |
| Blood Q8 `int8` (2T) | ~738 ms | 7.38 ms | 135.5 sent/s | **71.2 ms** | `mean_cos = 0.999613` |

*Note: On CUDA GPUs (T4/A100/H100), PyTorch/TensorRT remains significantly faster. `blood-minilm` targets CPU servers, containers, laptops, and edge deployments that want fast, exact embeddings without a multi-gigabyte PyTorch runtime.*

---

## Hosting Weights on Hugging Face Hub

1. Create a model repo on Hugging Face (e.g. `manireddy11/all-MiniLM-L6-v2-blood`).
2. Upload the exported files from `weights/` (`word_embeddings.bin`, `encoder_weights.bin`, `encoder_weights_q8.bin`, `vocab.txt`, `unicode_table.bin`, `encoder_manifest.json`) and copy `HF_MODEL_CARD.md` as the repo's `README.md`.
3. Anyone can then run:
   ```python
   model = BloodSentenceTransformer("manireddy11/all-MiniLM-L6-v2-blood")
   ```

## License

Apache-2.0 (see [LICENSE](LICENSE)).
