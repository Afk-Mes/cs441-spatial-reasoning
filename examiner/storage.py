"""Canonical serialization and atomic checkpoint operations."""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def write_json(path, row):
    write_bytes(path, (json.dumps(row, sort_keys=True, indent=2, allow_nan=False) + '\n').encode())


def write_rows(path, rows):
    write_bytes(path, ''.join(json.dumps(row, sort_keys=True, allow_nan=False) + '\n' for row in rows).encode())


def read_json(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
