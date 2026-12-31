"""Drop-in Python client for the persistent Pure Blood MiniLM stdio worker."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Generator, Iterable, List, Optional, Sequence, Union

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]


def _is_windows() -> bool:
    return os.name == "nt"


def _binary_candidates(path: Path) -> List[Path]:
    """Return candidate executable paths, preferring `.exe` on Windows."""
    if _is_windows():
        if path.suffix.lower() == ".exe":
            return [path]
        return [path.with_name(path.name + ".exe"), path]
    return [path]


def _is_executable_file(path: Path) -> bool:
    if not path.is_file():
        return False
    if _is_windows():
        return path.suffix.lower() in {".exe", ".bat", ".cmd", ".com"} or os.access(path, os.X_OK)
    return os.access(path, os.X_OK)


def resolve_binary(binary_path: Optional[Union[str, Path]] = None) -> Path:
    """Locate the compiled `minilm_cli` executable (`minilm_cli.exe` on Windows)."""
    raw_candidates: List[Path] = []
    if binary_path is not None:
        raw_candidates.append(Path(binary_path))
    env_bin = os.environ.get("BLOOD_MINILM_BIN")
    if env_bin:
        raw_candidates.append(Path(env_bin))
    pkg_dir = Path(__file__).resolve().parent
    raw_candidates.extend(
        [
            pkg_dir / "bin" / "minilm_cli",
            pkg_dir.parent / "minilm_cli",
            Path.cwd() / "minilm_cli",
        ]
    )
    for raw in raw_candidates:
        for cand in _binary_candidates(raw):
            if _is_executable_file(cand):
                return cand

    which_names = ("minilm_cli.exe", "minilm_cli") if _is_windows() else ("minilm_cli",)
    for name in which_names:
        on_path = shutil.which(name)
        if on_path:
            return Path(on_path)

    build_hint = "blood build -o minilm_cli.exe" if _is_windows() else "blood build -o ./minilm_cli"
    raise FileNotFoundError(
        "Could not find executable `minilm_cli` (or `minilm_cli.exe` on Windows). "
        f"Build it with `{build_hint}`, pass `binary_path=...`, or set BLOOD_MINILM_BIN."
    )


_resolve_binary = resolve_binary


def _looks_like_hf_repo_id(text: str) -> bool:
    """Return True only for Hugging Face `owner/repo` IDs, not local filesystem paths."""
    if "\\" in text or ":" in text or text.startswith((".", "/", "~")):
        return False
    parts = text.split("/")
    return len(parts) == 2 and all(bool(p) for p in parts)


def _resolve_weights_dir(
    model_name_or_path: Union[str, Path],
    cache_dir: Optional[Union[str, Path]] = None,
    revision: Optional[str] = None,
    token: Optional[str] = None,
) -> Path:
    """Return a local weights directory, auto-downloading from Hugging Face Hub if needed."""
    local = Path(model_name_or_path)
    if local.is_dir():
        return local

    repo_id = str(model_name_or_path)
    if not _looks_like_hf_repo_id(repo_id):
        raise FileNotFoundError(
            f"Weights directory not found: {local!s}. Pass an existing local directory "
            "or a Hugging Face Hub repo ID (e.g. 'username/all-MiniLM-L6-v2-blood')."
        )

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "Install `huggingface-hub` (`pip install huggingface-hub`) to auto-download "
            f"weights from Hugging Face Hub repo '{repo_id}'."
        ) from exc

    downloaded = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
        token=token,
        allow_patterns=[
            "vocab.txt",
            "unicode_table.bin",
            "word_embeddings.bin",
            "encoder_weights.bin",
            "encoder_weights_q8.bin",
            "encoder_manifest.json",
        ],
    )
    return Path(downloaded)


def _iter_chunks(items: Iterable[str], chunk_size: int) -> Generator[List[str], None, None]:
    buf: List[str] = []
    for item in items:
        buf.append(item)
        if len(buf) >= chunk_size:
            yield buf
            buf = []
    if buf:
        yield buf


class BloodSentenceTransformer:
    """Persistent zero-reload wrapper around `./minilm_cli --serve-stdio`.

    Drop-in CPU replacement for `sentence_transformers.SentenceTransformer` with
    multi-core SIMD inference, chunked large-dataset streaming, NumPy output,
    Hugging Face Hub auto-download, and live token-embedding hot-swapping.
    """

    def __init__(
        self,
        model_name_or_path: Union[str, Path] = "weights",
        *,
        binary_path: Optional[Union[str, Path]] = None,
        q8: bool = False,
        cache_dir: Optional[Union[str, Path]] = None,
        revision: Optional[str] = None,
        token: Optional[str] = None,
    ) -> None:
        self._proc: Optional[subprocess.Popen[str]] = None
        self.binary_path = resolve_binary(binary_path)
        self.weights_dir = _resolve_weights_dir(
            model_name_or_path,
            cache_dir=cache_dir,
            revision=revision,
            token=token,
        )
        self.q8 = q8

        cmd = [
            str(self.binary_path),
            "--weights-dir",
            str(self.weights_dir),
            "--serve-stdio",
        ]
        if q8:
            cmd.append("--q8")

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        try:
            resp = self._rpc({"op": "ping"})
            if not resp.get("ok"):
                raise RuntimeError(f"Blood worker failed ping: {resp}")
        except Exception:
            self.close()
            raise

    def _rpc(self, payload: dict) -> dict:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("Blood worker process is closed")
        self._proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            stderr = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Blood worker exited unexpectedly. stderr={stderr!r}")
        data = json.loads(line)
        if not data.get("ok", False):
            raise RuntimeError(f"Blood worker error: {data.get('error', data)}")
        return data

    def encode_stream(
        self,
        sentences: Iterable[str],
        *,
        batch_size: int = 64,
        convert_to_numpy: bool = True,
    ) -> Generator[Any, None, None]:
        """Stream arbitrarily large text iterables in chunks with flat RAM usage."""
        if batch_size <= 0:
            raise ValueError("batch_size must be >= 1")
        for chunk in _iter_chunks(sentences, batch_size):
            embs = self._rpc({"op": "encode_batch", "texts": chunk})["embeddings"]
            if convert_to_numpy and np is not None:
                yield np.asarray(embs, dtype=np.float32)
            else:
                yield embs

    def encode(
        self,
        sentences: Union[str, Sequence[str], Iterable[str]],
        *,
        batch_size: int = 64,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> Any:
        """Encode a string or collection of strings using multi-core SIMD Blood."""
        if isinstance(sentences, str):
            emb = self._rpc({"op": "encode", "text": sentences})["embedding"]
            if convert_to_numpy and np is not None:
                return np.asarray(emb, dtype=np.float32)
            return emb

        if batch_size <= 0:
            raise ValueError("batch_size must be >= 1")

        text_list = list(sentences) if not isinstance(sentences, list) else sentences
        if not text_list:
            if convert_to_numpy and np is not None:
                return np.empty((0, 0), dtype=np.float32)
            return []

        chunks = list(_iter_chunks(text_list, batch_size))
        iterator: Iterable[List[str]] = chunks
        if show_progress_bar:
            try:
                from tqdm.auto import tqdm

                iterator = tqdm(chunks, desc="Encoding", unit="batch")
            except ImportError:
                pass

        all_embs: List[List[float]] = []
        for chunk in iterator:
            all_embs.extend(self._rpc({"op": "encode_batch", "texts": chunk})["embeddings"])

        if convert_to_numpy and np is not None:
            return np.asarray(all_embs, dtype=np.float32)
        return all_embs

    def semantic_search(
        self,
        query: str,
        corpus: Sequence[str],
        top_k: int = 5,
    ) -> List[dict]:
        """Rank corpus entries by cosine similarity to `query`."""
        return self._rpc(
            {"op": "search", "query": query, "corpus": list(corpus), "top_k": int(top_k)}
        )["hits"]

    def overwrite_token(self, token_id: int, vector: Iterable[float]) -> None:
        """Hot-swap a single token embedding row live inside the running worker."""
        vec = [float(x) for x in vector]
        self._rpc({"op": "overwrite_token", "token_id": int(token_id), "vector": vec})

    def close(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is None:
            return
        if proc.poll() is None:
            if proc.stdin:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    def __enter__(self) -> "BloodSentenceTransformer":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
