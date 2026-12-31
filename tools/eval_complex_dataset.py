#!/usr/bin/env python3
"""Evaluate the pure-Blood all-MiniLM-L6-v2 engine against PyTorch on STS-B + stress cases."""

import gzip
import json
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blood_minilm.client import resolve_binary  # noqa: E402

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from scipy.stats import pearsonr, spearmanr
from transformers import AutoModel, AutoTokenizer

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

STRESS_CASES = [
    ("empty", ""),
    ("whitespace_only", "   \t\n  "),
    ("accents_latin", "Café naïve résumé Zürich façade jalapeño über São Paulo"),
    ("unicode_punct", "“Wait—don’t go…” she said, ‘it’s 42.50!’"),
    ("code_and_url", "fn foo(x: &[f32]) -> Result<Vec<u32>, Error> { https://github.com/anomalyco/blood }"),
    ("math_sci", "1.23e-12 + 3.14159 = 4.37e0; complexity is O(n log n) with eps=1e-12."),
    ("cjk_mixed", "自然语言处理 NLP transformer 模型 2026"),
    ("heavy_subwords", "electroencephalography antidisestablishmentarianism pneumonoultramicroscopicsilicovolcanoconiosis"),
    (
        "long_abstract",
        (
            "Transformers have become the foundational architecture for modern natural language processing, "
            "information retrieval, and dense semantic representation learning. Sentence-level embedding models "
            "such as all-MiniLM-L6-v2 distill deep bidirectional attention representations into compact 6-layer, "
            "384-dimensional encoders trained with contrastive objectives over more than one billion sentence pairs. "
            "By applying attention-masked mean pooling over the final hidden states followed by L2 normalization, "
            "semantic similarity reduces to a simple inner product in unit hypersphere space. Porting this pipeline "
            "to a memory-safe, zero-GC systems language with explicit ownership and typed effects enables deterministic, "
            "low-footprint native inference with hot-swappable token embedding matrices for domain adaptation, "
            "prompt tuning, and custom vocabulary steering without recompiling or altering the transformer encoder."
        ),
    ),
    (
        "truncation_512",
        " ".join(
            [
                f"Sentence {i}: rapid systems engineering combines static ownership checks, typed effects, "
                f"and deterministic float32 matrix multiplication for dense retrieval."
                for i in range(40)
            ]
        ),
    ),
]


def mean_pooling(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)


def run_blood_batch(binary: Path, texts: list[str]) -> tuple[list[dict], float]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(texts, tmp)
        tmp_path = tmp.name
    try:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(binary), "--batch-json", tmp_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        elapsed = time.perf_counter() - t0
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    results = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(results) == len(texts), f"Expected {len(texts)} outputs, got {len(results)}"
    return results, elapsed


def run_pytorch_batch(tokenizer, model, texts: list[str]) -> tuple[list[list[int]], np.ndarray, float]:
    all_ids = []
    all_embs = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt", padding=False, truncation=True, max_length=512)
            out = model(**enc)
            pooled = mean_pooling(out.last_hidden_state, enc["attention_mask"])
            normed = F.normalize(pooled, p=2, dim=1)[0].cpu().numpy()
            all_ids.append(enc["input_ids"][0].tolist())
            all_embs.append(normed)
    elapsed = time.perf_counter() - t0
    return all_ids, np.stack(all_embs, axis=0), elapsed


def main() -> None:
    binary = resolve_binary()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID)
    model.eval()

    # 1. Load STS-B test set and build a stratified 150-pair sample (including all non-ASCII pairs)
    stsb_path = hf_hub_download(repo_id="mteb/stsbenchmark-sts", filename="test.jsonl.gz", repo_type="dataset")
    all_rows = []
    with gzip.open(stsb_path, "rt", encoding="utf-8") as f:
        for line in f:
            all_rows.append(json.loads(line))

    by_genre = defaultdict(list)
    non_ascii_rows = []
    seen = set()
    for idx, r in enumerate(all_rows):
        if any(ord(c) >= 128 for c in r["sentence1"] + r["sentence2"]):
            non_ascii_rows.append(r)
            seen.add(idx)
        else:
            by_genre[r["genre"]].append(r)

    selected = list(non_ascii_rows)
    per_genre = (150 - len(selected)) // len(by_genre)
    for genre in sorted(by_genre.keys()):
        bucket = by_genre[genre]
        step = max(1, len(bucket) // per_genre)
        selected.extend(bucket[::step][:per_genre])

    stsb_texts = []
    gold_scores = []
    for r in selected:
        stsb_texts.append(r["sentence1"])
        stsb_texts.append(r["sentence2"])
        gold_scores.append(float(r["score"]))

    print(f"=== 1. STS-Benchmark Test Subset ({len(selected)} pairs / {len(stsb_texts)} sentences) ===")
    blood_out, blood_s = run_blood_batch(binary, stsb_texts)
    pt_ids, pt_embs, pt_s = run_pytorch_batch(tokenizer, model, stsb_texts)

    tok_mismatches = []
    blood_embs = np.array([o["embedding"] for o in blood_out], dtype=np.float32)
    for i, (o, pid) in enumerate(zip(blood_out, pt_ids)):
        if o["token_ids"] != pid:
            tok_mismatches.append((i, stsb_texts[i], o["token_ids"], pid))

    abs_diffs = np.abs(blood_embs - pt_embs)
    cos_sims = np.sum(blood_embs * pt_embs, axis=1) / (
        np.linalg.norm(blood_embs, axis=1) * np.linalg.norm(pt_embs, axis=1)
    )

    # Pairwise cosine similarities vs human gold scores
    blood_pair_sims = np.sum(blood_embs[0::2] * blood_embs[1::2], axis=1)
    pt_pair_sims = np.sum(pt_embs[0::2] * pt_embs[1::2], axis=1)
    gold_arr = np.array(gold_scores)

    b_spearman = spearmanr(blood_pair_sims, gold_arr).statistic
    p_spearman = spearmanr(pt_pair_sims, gold_arr).statistic
    b_pearson = pearsonr(blood_pair_sims, gold_arr).statistic
    p_pearson = pearsonr(pt_pair_sims, gold_arr).statistic

    print(f"Tokenization exact match : {len(stsb_texts) - len(tok_mismatches)}/{len(stsb_texts)}")
    for idx, txt, got, want in tok_mismatches[:5]:
        print(f"  [MISMATCH #{idx}] {txt!r}\n    blood={got}\n    hf   ={want}")
    print(f"Max abs diff (all floats): {abs_diffs.max():.2e}")
    print(f"Mean abs diff            : {abs_diffs.mean():.2e}")
    print(f"Min cosine sim vs PyTorch: {cos_sims.min():.10f}")
    print(f"STS-B Spearman (Blood)   : {b_spearman:.6f}  (PyTorch: {p_spearman:.6f}, delta={abs(b_spearman - p_spearman):.2e})")
    print(f"STS-B Pearson  (Blood)   : {b_pearson:.6f}  (PyTorch: {p_pearson:.6f}, delta={abs(b_pearson - p_pearson):.2e})")
    print(f"Runtime (incl. load)     : Blood={blood_s:.2f}s ({blood_s/len(stsb_texts)*1000:.1f} ms/sent) | PyTorch={pt_s:.2f}s ({pt_s/len(stsb_texts)*1000:.1f} ms/sent)")

    # 2. Adversarial & Long-Context Stress Suite
    print(f"\n=== 2. Adversarial & Long-Context Stress Suite ({len(STRESS_CASES)} cases) ===")
    stress_texts = [t for _, t in STRESS_CASES]
    s_blood_out, s_blood_s = run_blood_batch(binary, stress_texts)
    s_pt_ids, s_pt_embs, s_pt_s = run_pytorch_batch(tokenizer, model, stress_texts)

    stress_tok_ok = 0
    for (name, text), o, pid, pemb in zip(STRESS_CASES, s_blood_out, s_pt_ids, s_pt_embs):
        bemb = np.array(o["embedding"], dtype=np.float32)
        tok_ok = o["token_ids"] == pid
        if tok_ok:
            stress_tok_ok += 1
        md = float(np.max(np.abs(bemb - pemb)))
        cs = float(np.dot(bemb, pemb) / (np.linalg.norm(bemb) * np.linalg.norm(pemb)))
        status = "PASS" if (tok_ok and md <= 1e-5) else "DIFF"
        print(f"  [{status}] {name:16s} | tokens={len(pid):3d} | tok_match={str(tok_ok):5s} | max_diff={md:.2e} | cos={cs:.10f}")
        if not tok_ok:
            print(f"         blood={o['token_ids'][:20]}\n         hf   ={pid[:20]}")

    print(f"Stress tokenization match: {stress_tok_ok}/{len(STRESS_CASES)}")
    print(f"Stress runtime           : Blood={s_blood_s:.2f}s | PyTorch={s_pt_s:.2f}s")


if __name__ == "__main__":
    main()
