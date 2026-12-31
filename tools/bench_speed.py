#!/usr/bin/env python3
"""Apples-to-apples speed benchmark: Pure Blood vs PyTorch CPU (1-thread & multi-thread)."""

import gzip
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blood_minilm.client import resolve_binary  # noqa: E402

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

BUCKETS = [
    ("short (~8 tok)", "Hello, world! Testing MiniLM speed."),
    (
        "medium (~32 tok)",
        "Sentence transformers map natural language paragraphs into dense 384-dimensional vectors "
        "suitable for semantic search, clustering, and cosine similarity ranking.",
    ),
    (
        "long (~128 tok)",
        (
            "Transformers have become the foundational architecture for modern natural language processing, "
            "information retrieval, and dense semantic representation learning. Sentence-level embedding models "
            "such as all-MiniLM-L6-v2 distill deep bidirectional attention representations into compact 6-layer, "
            "384-dimensional encoders trained with contrastive objectives over more than one billion sentence pairs. "
            "By applying attention-masked mean pooling over the final hidden states followed by L2 normalization, "
            "semantic similarity reduces to a simple inner product in unit hypersphere space."
        ),
    ),
    (
        "max (512 tok)",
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


def run_blood_bench(binary: Path, texts: list[str], iters: int) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(texts, tmp)
        tmp_path = tmp.name
    try:
        proc = subprocess.run(
            [str(binary), "--bench-json", tmp_path, "--iters", str(iters)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    return json.loads(proc.stdout)


def bench_pytorch(texts: list[str], iters: int, num_threads: int) -> tuple[float, list[dict]]:
    torch.set_num_threads(num_threads)
    t_load0 = time.perf_counter_ns()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID)
    model.eval()
    load_ns = time.perf_counter_ns() - t_load0

    items = []
    with torch.no_grad():
        for text in texts:
            # Warmup
            enc = tokenizer(text, return_tensors="pt", padding=False, truncation=True, max_length=512)
            out = model(**enc)
            _ = F.normalize(mean_pooling(out.last_hidden_state, enc["attention_mask"]), p=2, dim=1)
            tok_count = int(enc["input_ids"].shape[1])

            times_ns = []
            for _ in range(iters):
                t0 = time.perf_counter_ns()
                enc = tokenizer(text, return_tensors="pt", padding=False, truncation=True, max_length=512)
                out = model(**enc)
                _ = F.normalize(mean_pooling(out.last_hidden_state, enc["attention_mask"]), p=2, dim=1)
                times_ns.append(time.perf_counter_ns() - t0)
            items.append({"tokens": tok_count, "times_ns": times_ns})
    return load_ns, items


def summarize_ms(times_ns: list[int]) -> tuple[float, float, float]:
    ms = [t / 1e6 for t in times_ns]
    return statistics.mean(ms), statistics.median(ms), min(ms)


def main() -> None:
    binary = resolve_binary()
    default_threads = torch.get_num_threads()
    texts = [t for _, t in BUCKETS]
    iters = 8

    print(f"CPU threads (PyTorch default): {default_threads}")
    print(f"Running {iters} timed iterations per bucket (+1 warmup each)...\n")

    blood_res = run_blood_bench(binary, texts, iters)
    pt1_load_ns, pt1_items = bench_pytorch(texts, iters, num_threads=1)
    ptn_load_ns, ptn_items = bench_pytorch(texts, iters, num_threads=default_threads)

    print("=== Cold Model Load Time ===")
    print(f"  Blood (native, raw bin)   : {blood_res['load_ns'] / 1e6:7.1f} ms")
    print(f"  PyTorch (1 thread)        : {pt1_load_ns / 1e6:7.1f} ms")
    print(f"  PyTorch ({default_threads} threads)        : {ptn_load_ns / 1e6:7.1f} ms")

    print("\n=== Warm Inference Latency (median ms / sentence) ===")
    header = f"{'Bucket':<18} {'Tok':>4} | {'Blood (1T)':>11} | {'PyTorch 1T':>11} | {'PyTorch ' + str(default_threads) + 'T':>11} | {'Blood/PT1':>9} | {'Blood/PT' + str(default_threads):>9}"
    print(header)
    print("-" * len(header))
    for (name, _), b_it, p1_it, pn_it in zip(BUCKETS, blood_res["items"], pt1_items, ptn_items):
        _, b_med, _ = summarize_ms(b_it["times_ns"])
        _, p1_med, _ = summarize_ms(p1_it["times_ns"])
        _, pn_med, _ = summarize_ms(pn_it["times_ns"])
        print(
            f"{name:<18} {b_it['tokens']:>4d} | {b_med:>8.2f} ms | {p1_med:>8.2f} ms | {pn_med:>8.2f} ms | "
            f"{b_med / p1_med:>8.2f}x | {b_med / pn_med:>8.2f}x"
        )

    # Also benchmark 100 real STS-B sentences (1 timed pass after warmup)
    stsb_path = hf_hub_download(repo_id="mteb/stsbenchmark-sts", filename="test.jsonl.gz", repo_type="dataset")
    stsb_texts = []
    with gzip.open(stsb_path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            stsb_texts.append(row["sentence1"])
            if len(stsb_texts) >= 100:
                break

    print("\n=== 100 Real STS-B Sentences (Warm Throughput, 1 pass each) ===")
    b_stsb = run_blood_bench(binary, stsb_texts, iters=1)
    _, pt1_stsb = bench_pytorch(stsb_texts, iters=1, num_threads=1)
    _, ptn_stsb = bench_pytorch(stsb_texts, iters=1, num_threads=default_threads)

    b_tot_ms = sum(it["times_ns"][0] for it in b_stsb["items"]) / 1e6
    p1_tot_ms = sum(it["times_ns"][0] for it in pt1_stsb) / 1e6
    pn_tot_ms = sum(it["times_ns"][0] for it in ptn_stsb) / 1e6
    tot_toks = sum(it["tokens"] for it in b_stsb["items"])

    print(f"  Total tokens: {tot_toks} (avg {tot_toks / len(stsb_texts):.1f} tok/sent)")
    print(f"  Blood (1T)        : {b_tot_ms:7.1f} ms total | {b_tot_ms/100:6.2f} ms/sent | {100/(b_tot_ms/1000):6.1f} sent/s | {tot_toks/(b_tot_ms/1000):7.1f} tok/s")
    print(f"  PyTorch (1T)      : {p1_tot_ms:7.1f} ms total | {p1_tot_ms/100:6.2f} ms/sent | {100/(p1_tot_ms/1000):6.1f} sent/s | {tot_toks/(p1_tot_ms/1000):7.1f} tok/s")
    print(f"  PyTorch ({default_threads}T)      : {pn_tot_ms:7.1f} ms total | {pn_tot_ms/100:6.2f} ms/sent | {100/(pn_tot_ms/1000):6.1f} sent/s | {tot_toks/(pn_tot_ms/1000):7.1f} tok/s")


if __name__ == "__main__":
    main()
