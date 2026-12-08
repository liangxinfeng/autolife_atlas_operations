import argparse
from pathlib import Path
import hashlib
import json

parser = argparse.ArgumentParser(description="核对原始 367 发布目录及其 SHA-256 清单")
parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1], help="原始 367 检出目录")
root = parser.parse_args().source.resolve()
if not (root / "SOURCE_367.json").is_file():
    parser.error("请通过 --source 指定含 SOURCE_367.json 的原始 367 发布目录")
manifest = json.loads((root / 'SOURCE_367.json').read_text(encoding='utf-8'))
issues = []
for name, record in manifest['files'].items():
    path = root / name
    if not path.is_file() or path.stat().st_size != record['size']:
        issues.append(name)
        continue
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != record['sha256']:
        issues.append(name)
if issues:
    raise SystemExit('Missing or different files: ' + ', '.join(issues))
print(manifest['release'], len(manifest['files']), 'files verified')
