#!/usr/bin/env python3
"""Restore the two Qwen weights recorded on robot 343."""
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

def main():
    for name, (size, digest) in FILES.items():
        destination = ROOT / name
        if matches(destination, size, digest):
            print("Verified", name)
            continue
        with tempfile.NamedTemporaryFile(dir=ROOT, suffix=".partial", delete=False) as output:
            temporary = Path(output.name)
        try:
            with urllib.request.urlopen(BASE + "/" + name, timeout=90) as source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output, 4 * 1024 * 1024)
            if not matches(temporary, size, digest):
                raise ValueError("Checksum mismatch for " + name)
            os.replace(temporary, destination)
            print("Installed", name)
        finally:
            temporary.unlink(missing_ok=True)

if __name__ == "__main__":
    main()
