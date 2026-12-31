#!/usr/bin/env python3
"""Export any BERT-family sentence-transformers model weights and golden fixtures for Blood."""

from __future__ import annotations

import argparse
import json
import struct
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
HEADER_MAGIC = 0x364D4C4D  # "MLM6" little-endian
HEADER_MAGIC_Q8 = 0x38514D4D  # "MMQ8" little-endian
HEADER_VERSION = 2

POOLING_MODES = {"mean": 0, "cls": 1, "max": 2}

TEST_SENTENCES = [
    "Hello, world!",
    "Sentence transformers map text to dense 384-dimensional vectors.",
    "Blood is a fast, memory-safe programming language with typed effects.",
]



def build_unicode_table_bytes() -> bytes:
    """Build a 65,536-entry (256 KiB) little-endian u32 BMP lookup table matching BERT uncased."""
    FLAG_SPLIT_WS = 1 << 24
    FLAG_PUNCT_OR_CJK = 2 << 24
    FLAG_SKIP = 4 << 24

    def is_cjk(cp: int) -> bool:
        return (
            (0x4E00 <= cp <= 0x9FFF)
            or (0x3400 <= cp <= 0x4DBF)
            or (0xF900 <= cp <= 0xFAFF)
        )

    entries = np.zeros(65536, dtype="<u4")
    for cp in range(65536):
        if cp == 0 or cp == 0xFFFD or (0xD800 <= cp <= 0xDFFF):
            entries[cp] = FLAG_SKIP
            continue
        ch = chr(cp)
        cat = unicodedata.category(ch)
        if ch in (" ", "\t", "\n", "\r") or cat == "Zs":
            entries[cp] = FLAG_SPLIT_WS
            continue
        if cat.startswith("C"):
            entries[cp] = FLAG_SKIP
            continue
        if cat == "Mn":
            entries[cp] = FLAG_SKIP
            continue
        is_ascii_punct = (
            (33 <= cp <= 47)
            or (58 <= cp <= 64)
            or (91 <= cp <= 96)
            or (123 <= cp <= 126)
        )
        if is_ascii_punct or cat.startswith("P") or is_cjk(cp):
            entries[cp] = FLAG_PUNCT_OR_CJK | cp
            continue
        # Lowercase + NFD + strip combining marks (Mn)
        lowered = ch.lower()
        nfd = unicodedata.normalize("NFD", lowered)
        stripped = [c for c in nfd if unicodedata.category(c) != "Mn"]
        if not stripped:
            entries[cp] = FLAG_SKIP
        else:
            out_cp = ord(stripped[0])
            if out_cp <= 0xFFFF:
                entries[cp] = out_cp
            else:
                entries[cp] = cp
    return entries.tobytes()

def pool_hidden(token_embeddings: Any, attention_mask: Any, mode: str) -> Any:
    import torch

    if mode == "cls":
        return token_embeddings[:, 0, :]
    if mode == "max":
        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        masked = token_embeddings.masked_fill(mask == 0, -1e9)
        return torch.max(masked, dim=1).values
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
    sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


def export_all(
    output_dir: Path,
    model_id: str = DEFAULT_MODEL_ID,
    pooling_mode: str = "mean",
    normalize: bool = True,
) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.eval()

    cfg = model.config
    print(
        f"Config: vocab={cfg.vocab_size}, hidden={cfg.hidden_size}, "
        f"layers={cfg.num_hidden_layers}, heads={cfg.num_attention_heads}, "
        f"intermediate={cfg.intermediate_size}, max_pos={cfg.max_position_embeddings}, "
        f"type_vocab={cfg.type_vocab_size}, eps={cfg.layer_norm_eps}, act={cfg.hidden_act}, "
        f"pooling={pooling_mode}, normalize={normalize}"
    )

    # 1. Export vocab.txt
    vocab = tokenizer.get_vocab()
    id_to_token = [None] * cfg.vocab_size
    for tok, idx in vocab.items():
        id_to_token[idx] = tok
    assert all(t is not None for t in id_to_token), "Missing token IDs in vocab"

    vocab_path = output_dir / "vocab.txt"
    with vocab_path.open("w", encoding="utf-8", newline="\n") as f:
        for tok in id_to_token:
            f.write(tok + "\n")
    print(f"Wrote {vocab_path} ({len(id_to_token)} tokens)")

    # 1b. Export unicode_table.bin (256 KiB BMP NFD/case/category table)
    utab_path = output_dir / "unicode_table.bin"
    utab_bytes = build_unicode_table_bytes()
    utab_path.write_bytes(utab_bytes)
    print(f"Wrote {utab_path} ({len(utab_bytes)} bytes, 65536 BMP entries)")

    # 2. Export word_embeddings.bin separately: raw little-endian f32 (vocab_size, hidden_size)
    sd = model.state_dict()
    word_emb = sd["embeddings.word_embeddings.weight"].detach().cpu().contiguous().numpy().astype("<f4")
    assert word_emb.shape == (cfg.vocab_size, cfg.hidden_size)
    word_emb_path = output_dir / "word_embeddings.bin"
    word_emb.tofile(word_emb_path)
    print(f"Wrote {word_emb_path} ({word_emb.nbytes} bytes, shape={word_emb.shape})")

    # 3. Export encoder_weights.bin (v2 48-byte header) + encoder_manifest.json
    tensor_names = [
        "embeddings.position_embeddings.weight",
        "embeddings.token_type_embeddings.weight",
        "embeddings.LayerNorm.weight",
        "embeddings.LayerNorm.bias",
    ]
    for i in range(cfg.num_hidden_layers):
        prefix = f"encoder.layer.{i}"
        tensor_names.extend([
            f"{prefix}.attention.self.query.weight",
            f"{prefix}.attention.self.query.bias",
            f"{prefix}.attention.self.key.weight",
            f"{prefix}.attention.self.key.bias",
            f"{prefix}.attention.self.value.weight",
            f"{prefix}.attention.self.value.bias",
            f"{prefix}.attention.output.dense.weight",
            f"{prefix}.attention.output.dense.bias",
            f"{prefix}.attention.output.LayerNorm.weight",
            f"{prefix}.attention.output.LayerNorm.bias",
            f"{prefix}.intermediate.dense.weight",
            f"{prefix}.intermediate.dense.bias",
            f"{prefix}.output.dense.weight",
            f"{prefix}.output.dense.bias",
            f"{prefix}.output.LayerNorm.weight",
            f"{prefix}.output.LayerNorm.bias",
        ])

    eps_bits = struct.unpack("<I", struct.pack("<f", float(cfg.layer_norm_eps)))[0]
    header = struct.pack(
        "<12I",
        HEADER_MAGIC,
        HEADER_VERSION,
        cfg.hidden_size,
        cfg.num_hidden_layers,
        cfg.num_attention_heads,
        cfg.intermediate_size,
        cfg.max_position_embeddings,
        cfg.type_vocab_size,
        cfg.vocab_size,
        POOLING_MODES[pooling_mode],
        1 if normalize else 0,
        eps_bits,
    )

    manifest_tensors = []
    enc_path = output_dir / "encoder_weights.bin"
    offset = len(header)
    with enc_path.open("wb") as f:
        f.write(header)
        for name in tensor_names:
            arr = sd[name].detach().cpu().contiguous().numpy().astype("<f4")
            raw = arr.tobytes()
            f.write(raw)
            manifest_tensors.append({
                "name": name,
                "shape": list(arr.shape),
                "numel": int(arr.size),
                "byte_offset": offset,
                "byte_length": len(raw),
            })
            offset += len(raw)

    manifest = {
        "model_id": model_id,
        "format_version": HEADER_VERSION,
        "header_bytes": len(header),
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "num_layers": cfg.num_hidden_layers,
        "num_heads": cfg.num_attention_heads,
        "intermediate_size": cfg.intermediate_size,
        "max_position_embeddings": cfg.max_position_embeddings,
        "type_vocab_size": cfg.type_vocab_size,
        "layer_norm_eps": cfg.layer_norm_eps,
        "hidden_act": cfg.hidden_act,
        "pooling_mode": pooling_mode,
        "normalize": normalize,
        "total_bytes": offset,
        "tensors": manifest_tensors,
    }
    manifest_path = output_dir / "encoder_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {enc_path} ({offset} bytes, {len(manifest_tensors)} tensors) and {manifest_path}")
    # 3b. Export per-channel int8 quantized encoder weights (encoder_weights_q8.bin)
    q8_header = struct.pack(
        "<12I",
        HEADER_MAGIC_Q8,
        HEADER_VERSION,
        cfg.hidden_size,
        cfg.num_layers if hasattr(cfg, "num_layers") else cfg.num_hidden_layers,
        cfg.num_attention_heads,
        cfg.intermediate_size,
        cfg.max_position_embeddings,
        cfg.type_vocab_size,
        cfg.vocab_size,
        POOLING_MODES[pooling_mode],
        1 if normalize else 0,
        eps_bits,
    )
    linear_suffixes = (
        ".attention.self.query.weight",
        ".attention.self.key.weight",
        ".attention.self.value.weight",
        ".attention.output.dense.weight",
        ".intermediate.dense.weight",
        ".output.dense.weight",
    )
    q8_path = output_dir / "encoder_weights_q8.bin"
    q8_offset = len(q8_header)
    with q8_path.open("wb") as f:
        f.write(q8_header)
        for name in tensor_names:
            arr = sd[name].detach().cpu().contiguous().numpy().astype("<f4")
            if name.endswith(linear_suffixes):
                # Per-output-channel symmetric int8 quantization: (out_dim, in_dim)
                max_abs = np.max(np.abs(arr), axis=1)
                scales = np.maximum(max_abs / 127.0, 1e-12).astype("<f4")
                q = np.clip(np.rint(arr / scales[:, None]), -127, 127).astype(np.int8)
                s_bytes = scales.tobytes()
                q_bytes = q.tobytes()
                f.write(s_bytes)
                f.write(q_bytes)
                q8_offset += len(s_bytes) + len(q_bytes)
            else:
                raw = arr.tobytes()
                f.write(raw)
                q8_offset += len(raw)
    print(f"Wrote {q8_path} ({q8_offset} bytes, {offset / q8_offset:.2f}x smaller than f32)")


    # 4. Export golden_fixtures.json
    fixtures = []
    with torch.no_grad():
        for text in TEST_SENTENCES:
            encoded = tokenizer(text, return_tensors="pt", padding=False, truncation=True)
            input_ids = encoded["input_ids"]
            attention_mask = encoded["attention_mask"]
            token_type_ids = encoded.get("token_type_ids", torch.zeros_like(input_ids))

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                output_hidden_states=True,
                return_dict=True,
            )
            emb_out = outputs.hidden_states[0][0]
            layer0_out = outputs.hidden_states[1][0]
            pooled = pool_hidden(outputs.last_hidden_state, attention_mask, pooling_mode)
            final_vec = F.normalize(pooled, p=2, dim=1)[0] if normalize else pooled[0]

            fixtures.append({
                "text": text,
                "token_ids": [int(x) for x in input_ids[0].tolist()],
                "seq_len": int(input_ids.shape[1]),
                "embeddings_output": [float(x) for x in emb_out.reshape(-1).tolist()],
                "layer0_output": [float(x) for x in layer0_out.reshape(-1).tolist()],
                "sentence_embedding": [float(x) for x in final_vec.tolist()],
            })

    fixtures_path = output_dir / "golden_fixtures.json"
    fixtures_path.write_text(
        json.dumps({"model_id": model_id, "cases": fixtures}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {fixtures_path} ({len(fixtures)} cases)")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export BERT-family sentence-transformer weights for Blood")
    parser.add_argument("--model-id", "--model", dest="model_id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--output-dir", "--out-dir", dest="output_dir", type=Path, default=Path("weights"))
    parser.add_argument("--pooling", choices=["mean", "cls", "max"], default="mean")
    parser.add_argument("--no-normalize", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    export_all(args.output_dir, args.model_id, args.pooling, not args.no_normalize)


if __name__ == "__main__":
    main()
