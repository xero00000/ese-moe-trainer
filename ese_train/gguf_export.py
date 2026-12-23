"""Export trained PEFT LoRA adapters to F16 GGUF LoRA for hot-loading in ESE v2.8.0 / llama.cpp."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from .fusespec import export_fusespec_to_gguf

__all__ = ["export_peft_to_gguf_lora", "export_fusespec_to_gguf"]


def export_peft_to_gguf_lora(
    adapter_dir: str | Path,
    base_config_dir: str | Path,
    out_gguf: str | Path,
    *,
    convert_script: str | Path | None = None,
    outtype: str = "f16",
) -> Path:
    """Convert a PEFT adapter directory into a llama.cpp / ESE compatible GGUF LoRA file."""
    ad = Path(adapter_dir).resolve()
    base = Path(base_config_dir).resolve()
    out = Path(out_gguf).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    llama_env = os.environ.get("LLAMA_CPP_DIR", "").strip()
    which_script = shutil.which("convert_lora_to_gguf.py")
    candidates = [
        Path(convert_script) if convert_script else None,
        (Path(llama_env) / "convert_lora_to_gguf.py") if llama_env else None,
        Path(which_script) if which_script else None,
        Path.cwd() / "llama.cpp" / "convert_lora_to_gguf.py",
    ]
    script = next((c for c in candidates if c is not None and c.is_file()), None)
    if script is None:
        raise FileNotFoundError(
            "Could not locate convert_lora_to_gguf.py; pass convert_script explicitly or set LLAMA_CPP_DIR."
        )

    cmd = [
        sys.executable,
        str(script),
        "--base", str(base),
        "--outfile", str(out),
        "--outtype", outtype,
        str(ad),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"convert_lora_to_gguf.py failed (rc={proc.returncode}):\n{proc.stderr[-1500:]}")
    return out
