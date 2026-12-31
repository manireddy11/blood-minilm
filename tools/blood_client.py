#!/usr/bin/env python3
"""CLI smoke test & backwards-compatible wrapper for `blood_minilm.BloodSentenceTransformer`."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blood_minilm import BloodSentenceTransformer  # noqa: E402
from blood_minilm.client import resolve_binary  # noqa: E402

__all__ = ["BloodSentenceTransformer"]


def _run_e2e_demo() -> None:
    binary = resolve_binary(ROOT / "minilm_cli")
    weights = ROOT / "weights"

    t_start = time.perf_counter()
    with BloodSentenceTransformer(weights, binary_path=binary) as model:
        t_ready_ms = (time.perf_counter() - t_start) * 1000.0
        print(f"Worker cold start + ping: {t_ready_ms:.1f} ms")

        sample = "The quick brown fox jumps over the lazy dog."
        _ = model.encode(sample)
        t0 = time.perf_counter()
        n_calls = 20
        for _ in range(n_calls):
            emb = model.encode(sample)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"Persistent single-sentence RPC ({n_calls} calls): "
            f"{dt_ms / n_calls:.2f} ms/call (shape={getattr(emb, 'shape', len(emb))})"
        )

        # Chunked streaming across 256 sentences
        batch = [
            f"Sentence number {i}: neural embeddings enable fast semantic retrieval."
            for i in range(256)
        ]
        t0 = time.perf_counter()
        embs = model.encode(batch, batch_size=64, convert_to_numpy=True)
        batch_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"Chunked parallel batch RPC (256 sentences, batch_size=64): "
            f"{batch_ms:.1f} ms ({batch_ms / 256:.2f} ms/sent, {256000.0 / batch_ms:.1f} sent/s, shape={embs.shape})"
        )

        # Streaming generator check
        stream_rows = sum(chunk.shape[0] for chunk in model.encode_stream(iter(batch), batch_size=64))
        assert stream_rows == 256

        corpus = [
            "Quarterly financial earnings beat market expectations.",
            "A fluffy tabby cat is napping on the sunny windowsill.",
            "The rocket launched into low Earth orbit at dawn.",
            "Freshly baked sourdough bread with rosemary and olive oil.",
        ]
        hits = model.semantic_search("sleepy kitten in the sun", corpus, top_k=2)
        assert hits[0]["index"] == 1, f"Unexpected top hit: {hits}"
        print(f"Semantic search top-2: {hits}")

        before = model.encode("hello", convert_to_numpy=False)
        model.overwrite_token(7592, [0.0] * 384)
        after = model.encode("hello", convert_to_numpy=False)
        diff = max(abs(a - b) for a, b in zip(before, after))
        assert diff > 0.05, f"Expected embedding shift after token overwrite, got {diff}"
        print(f"Live token_id=7592 ('hello') overwrite max_abs_diff: {diff:.6f}")

    t_q8 = time.perf_counter()
    with BloodSentenceTransformer(weights, binary_path=binary, q8=True) as q8_model:
        q8_ready_ms = (time.perf_counter() - t_q8) * 1000.0
        q8_emb = q8_model.encode(sample, convert_to_numpy=False)
        f32_list = emb.tolist() if hasattr(emb, "tolist") else emb
        dot = sum(a * b for a, b in zip(f32_list, q8_emb))
        assert dot > 0.999, f"Expected Q8 vs F32 cosine > 0.999, got {dot}"
        print(f"Q8 worker cold start + ping: {q8_ready_ms:.1f} ms, cos(Q8, F32) = {dot:.6f}")


if __name__ == "__main__":
    _run_e2e_demo()
