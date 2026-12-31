"""Cross-platform and Windows compatibility tests for `blood_minilm`."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any, List, Optional

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blood_minilm import BloodSentenceTransformer  # noqa: E402
from blood_minilm import client as client_mod  # noqa: E402


def test_resolve_binary_windows_prefers_exe_for_extensionless_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client_mod, "_is_windows", lambda: True)
    raw_bin = tmp_path / "minilm_cli"
    exe_bin = tmp_path / "minilm_cli.exe"
    raw_bin.write_bytes(b"")
    exe_bin.write_bytes(b"MZ")

    assert client_mod.resolve_binary(raw_bin) == exe_bin


def test_resolve_binary_windows_from_cwd_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client_mod, "_is_windows", lambda: True)
    monkeypatch.delenv("BLOOD_MINILM_BIN", raising=False)
    monkeypatch.setattr(client_mod.shutil, "which", lambda _name: None)

    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    cwd_exe = cwd_dir / "minilm_cli.exe"
    cwd_exe.write_bytes(b"MZ")
    monkeypatch.chdir(cwd_dir)

    # Avoid finding any binary inside the repo root during this isolated test
    fake_pkg_dir = tmp_path / "pkg" / "blood_minilm"
    fake_pkg_dir.mkdir(parents=True)
    monkeypatch.setattr(client_mod, "__file__", str(fake_pkg_dir / "client.py"))

    assert client_mod.resolve_binary() == cwd_exe

    env_dir = tmp_path / "env"
    env_dir.mkdir()
    env_exe = env_dir / "minilm_cli.exe"
    env_exe.write_bytes(b"MZ")
    monkeypatch.setenv("BLOOD_MINILM_BIN", str(env_dir / "minilm_cli"))

    assert client_mod.resolve_binary() == env_exe


def test_resolve_binary_windows_missing_mentions_exe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client_mod, "_is_windows", lambda: True)
    monkeypatch.delenv("BLOOD_MINILM_BIN", raising=False)
    monkeypatch.setattr(client_mod.shutil, "which", lambda _name: None)
    fake_pkg_dir = tmp_path / "pkg" / "blood_minilm"
    fake_pkg_dir.mkdir(parents=True)
    monkeypatch.setattr(client_mod, "__file__", str(fake_pkg_dir / "client.py"))
    monkeypatch.chdir(tmp_path)

    with pytest.raises(FileNotFoundError, match="minilm_cli\\.exe"):
        client_mod.resolve_binary()


def test_resolve_weights_dir_rejects_missing_local_windows_paths() -> None:
    for missing in (r"D:\nonexistent\weights", "D:/nonexistent/weights", "./missing_weights"):
        with pytest.raises(FileNotFoundError):
            client_mod._resolve_weights_dir(missing)

    assert client_mod._looks_like_hf_repo_id("sentence-transformers/all-MiniLM-L6-v2")
    assert not client_mod._looks_like_hf_repo_id(r"C:\weights")
    assert not client_mod._looks_like_hf_repo_id("D:/weights")
    assert not client_mod._looks_like_hf_repo_id("./weights")


def test_client_uses_utf8_subprocess_pipes_and_handles_early_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    exe_bin = tmp_path / "minilm_cli.exe"
    exe_bin.write_bytes(b"MZ")

    recorded_kwargs: dict[str, Any] = {}

    class FakeProc:
        def __init__(self, cmd: List[str], **kwargs: Any) -> None:
            recorded_kwargs["cmd"] = cmd
            recorded_kwargs.update(kwargs)
            self.stdin = io.StringIO()
            self.stdout = io.StringIO(
                json.dumps({"ok": True})
                + "\n"
                + json.dumps({"ok": True, "embedding": [0.1, 0.2, 0.3]})
                + "\n"
            )
            self.stderr = io.StringIO("")
            self._rc: Optional[int] = None

        def poll(self) -> Optional[int]:
            return self._rc

        def wait(self, timeout: Optional[float] = None) -> int:
            self._rc = 0
            return 0

        def kill(self) -> None:
            self._rc = -9

    monkeypatch.setattr(client_mod, "_is_windows", lambda: True)
    monkeypatch.setattr(client_mod.subprocess, "Popen", FakeProc)

    with BloodSentenceTransformer(weights_dir, binary_path=tmp_path / "minilm_cli") as model:
        vec = model.encode("Café naïve résumé 日本語")
        assert len(vec) == 3

    assert recorded_kwargs["encoding"] == "utf-8"
    assert recorded_kwargs["text"] is True
    assert recorded_kwargs["cmd"][0] == str(exe_bin)


def test_export_cli_accepts_readme_flag_aliases() -> None:
    from tools.export_minilm import build_arg_parser

    parser = build_arg_parser()
    args = parser.parse_args(["--model", "BAAI/bge-small-en-v1.5", "--out-dir", "weights_bge"])
    assert args.model_id == "BAAI/bge-small-en-v1.5"
    assert args.output_dir == Path("weights_bge")

    canonical = parser.parse_args(["--model-id", "BAAI/bge-small-en-v1.5", "--output-dir", "weights_bge"])
    assert canonical.model_id == "BAAI/bge-small-en-v1.5"
    assert canonical.output_dir == Path("weights_bge")
