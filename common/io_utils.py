"""
Small JSON/JSONL IO helpers. read_jsonl() loads one object per line, while
iter_concat_json() reads files that hold concatenated or pretty-printed JSON.
write_jsonl() and append_jsonl() write records as lines, and dump_json() writes a
single indented JSON file.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, List


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    """Read a ``.jsonl`` file, skipping blank/malformed lines."""
    out: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def iter_concat_json(path: str) -> List[Dict[str, Any]]:
    """Read a file containing one-or-more concatenated JSON values (pretty or
    minified, with or without separators) into a list of objects."""
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read()
    dec = json.JSONDecoder()
    i, n = 0, len(txt)
    out: List[Dict[str, Any]] = []
    while i < n:
        while i < n and txt[i] in " \n\r\t":
            i += 1
        if i >= n:
            break
        obj, end = dec.raw_decode(txt, i)
        out.append(obj)
        i = end
    return out


def write_jsonl(path: str, records: Iterable[Dict[str, Any]]) -> None:
    """Overwrite ``path`` with one JSON object per line."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False))
            f.write("\n")


def append_jsonl(path: str, record: Dict[str, Any]) -> None:
    """Append a single JSON object as a line (used for streaming checkpoints)."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False))
        f.write("\n")


def dump_json(path: str, obj: Any, indent: int = 2) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False)
