#!/usr/bin/env python3
"""Restore the pinned Qwen weights for cleaning and interaction."""
import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REVISION = "1cd86afb9a95c410a6038ab3b40d8b578c892266"
BASE = "https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/" + REVISION
FILES = {
    "Qwen3VL-4B-Instruct-Q4_K_M.gguf": (2497281664, "66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a"),
    "mmproj-Qwen3VL-4B-Instruct-F16.gguf": (836180256, "256f3a43bd4205ffef48d6b92715e1e70b5b0e9aef06522584967513a9985331"),
}

def matches(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest() == digest

def restore(root, base, files):
    for name, (size, digest) in files.items():
        destination = root / name
        if matches(destination, size, digest):
            print("Verified", name)
            continue
        with tempfile.NamedTemporaryFile(dir=root, suffix=".partial", delete=False) as output:
            temporary = Path(output.name)
        try:
            with urllib.request.urlopen(base + "/" + name, timeout=90) as source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output, 4 * 1024 * 1024)
            if not matches(temporary, size, digest):
                raise ValueError("Checksum mismatch for " + name)
            os.replace(temporary, destination)
            print("Installed", name)
        finally:
            temporary.unlink(missing_ok=True)

def main():
    restore(ROOT, BASE, FILES)
    restore(
        ROOT.parent / "qwen3.5-4b",
        "https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/resolve/8d43d974efc48399cb58957ad49c8b26bf5a109c",
        {
            "Qwen3.5-4B-Q4_K_M.gguf": (3032091584, "217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14"),
            "mmproj-Qwen3.5-4B-Q8_0.gguf": (366894560, "5a5ba634d46f9888599963bfc52194eadf099e1efdbee46d71957d911cf62654"),
        },
    )


if __name__ == "__main__":
    main()
