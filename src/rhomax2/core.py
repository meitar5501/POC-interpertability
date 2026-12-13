"""Shared sequence, units, configuration and artifact contracts."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

import yaml

HC = 1239.841984
AA = "ACDEFGHIKLMNPQRSTVWY"
SCHEMA = "1"
TOL = 1e-9


def positive(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Expected a finite positive wavelength or energy")
    return value


def reciprocal(value):
    """Convert nm to eV or eV to nm using the same physical constant."""
    return HC / positive(value)


def canonical(sequence):
    value = "".join(sequence.split()).upper()
    if not value or set(value).difference(AA):
        raise ValueError("Sequence must contain only the 20 canonical amino acids")
    return value


def substitute(sequence, notation):
    match = re.fullmatch(f"([{AA}])([1-9][0-9]*)([{AA}])", notation)
    if not match:
        raise ValueError("Use 1-based substitution notation such as A12V")
    old, position, new = match.groups()
    index = int(position) - 1
    if index >= len(sequence) or sequence[index] != old or old == new:
        raise ValueError(f"Invalid substitution {notation}: WT letter, position or replacement")
    return sequence[:index] + new + sequence[index + 1:]


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def protein_id(sequence):
    return digest(sequence.encode())


def checksum(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def config(path):
    with Path(path).open() as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def atomic(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def dump(path, value):
    atomic(path, encoded(value) + b"\n")


def load(path):
    return json.loads(Path(path).read_text())


def write_table(root, name, rows, fmt):
    path = root / f"{name}.{fmt}"
    if fmt == "jsonl":
        atomic(path, b"".join(encoded(row) + b"\n" for row in rows))
    elif fmt == "parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        # Store arbitrary CSV metadata losslessly while keeping core columns queryable.
        pq.write_table(pa.Table.from_pylist(rows), path)
    else:
        raise ValueError(f"Unsupported table format: {fmt}")
    return path


def read_table(root, name, fmt):
    path = root / f"{name}.{fmt}"
    if fmt == "jsonl":
        with path.open() as stream:
            return [json.loads(row) for row in stream]
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()
