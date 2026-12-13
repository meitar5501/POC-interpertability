"""Four-stage, content-addressed CSV-to-READY pipeline."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from subprocess import SubprocessError

import numpy as np

from .concepts import GEOMETRY, registry, summarize
from .core import SCHEMA, checksum, config, digest, dump, encoded, load, read_table, write_table
from .data import normalize, split_dataset
from .teachers import geometry, structure_batch

STAGES = ("prepare", "structures", "features", "package")
TABLES = ("measurements", "sequences", "splits", "structure_manifest", "residue_concepts",
          "pair_concepts", "global_concepts")


def artifact(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Artifact references must be internal and relative")
    return path


def intact(root, checksums):
    return all(artifact(root, name).is_file() and checksum(artifact(root, name)) == value
               for name, value in checksums.items())


def validate_ready(root):
    root = Path(root)
    manifest = load(root / "manifest.json")
    if manifest.get("status") != "READY" or manifest.get("schema_version") != SCHEMA:
        raise ValueError("Expected a compatible READY data package")
    fmt = manifest["table_format"]
    if fmt not in {"jsonl", "parquet"}:
        raise ValueError("Unknown manifest table format")
    required = {f"{table}.{fmt}" for table in TABLES} | {"audit.json", "teacher_qc.json"}
    if not required.issubset(manifest["artifacts"]) or not intact(root, manifest["artifacts"]):
        raise ValueError("READY package has missing or changed artifacts")
    ids = set()
    owner = {}
    for row in read_table(root, "splits", fmt):
        pid, group, split = row["protein_id"], row["group_id"], row["split"]
        if pid in ids or owner.setdefault(group, split) != split:
            raise ValueError("Duplicate sequence or group leakage in split table")
        ids.add(pid)
    if set(owner.values()) != {"train", "validation", "test"}:
        raise ValueError("All three splits must contain data")
    if ids != {row["protein_id"] for row in read_table(root, "sequences", fmt)}:
        raise ValueError("Split table and sequence table disagree")
    return manifest


def run(input_path, config_path, output, *, through="package", dry_run=False, allow_fold=False):
    cfg = config(config_path)
    fmt = cfg.get("table_format", "parquet")
    if fmt not in {"parquet", "jsonl"}:
        raise ValueError("table_format must be parquet or jsonl")
    path = Path(input_path)
    root = Path(output)
    options = cfg.get("structures", {})
    synthetic = bool(cfg.get("synthetic", False))
    limit = STAGES.index(through)
    files = {}
    source = options.get("directory") or options.get("msa_directory")
    if source:
        files = {p.name: checksum(p) for p in sorted(Path(source).iterdir())
                 if p.is_file() and p.suffix in {".pdb", ".cif", ".a3m"}}
    signature = digest(encoded([SCHEMA, checksum(path), cfg, files, registry()]))
    plan = dict(stages=list(STAGES[:limit+1]), signature=signature, backend=options.get("backend", "none"))
    if dry_run:
        return plan
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    manifest = load(manifest_path) if manifest_path.exists() else {}
    if manifest.get("signature") == signature and manifest.get("status") == "READY":
        try:
            return validate_ready(root)
        except ValueError:
            pass
    if manifest.get("signature") != signature:
        manifest = dict(schema_version=SCHEMA, signature=signature, status="INCOMPLETE", stages={},
                        raw_checksum=checksum(path), table_format=fmt, config=cfg,
                        column_mapping=cfg.get("aliases", {}), concept_registry=registry(),
                        synthetic=synthetic, training_transforms="fit by training command using training groups only")
    manifest["status"] = "INCOMPLETE"
    manifest.pop("error", None)
    dump(manifest_path, manifest)

    def table(name):
        return read_table(root, name, fmt)

    def write(name, rows):
        return write_table(root, name, rows, fmt).name

    def prepare():
        rows = normalize(path, cfg.get("aliases", {}))
        seqs, splits, audit = split_dataset(rows, cfg.get("grouping", {}))
        dump(root / "audit.json", audit)
        return [write("measurements", rows), write("sequences", seqs), write("splits", splits), "audit.json"]

    def structures():
        train = {r["protein_id"] for r in table("splits") if r["split"] == "train"}
        included = [p for p in table("sequences") if p["protein_id"] in train or options.get("transductive", False)]
        result = structure_batch(included, root, options, synthetic, allow_fold)
        paths = []
        for row in result:
            if row.get("path"):
                paths.append(row["path"])
        return [write("structure_manifest", result), *paths]

    def features():
        models = {r["protein_id"]: r for r in table("structure_manifest")}
        residue, pairs, glob = [], [], []
        qc = dict(by_status={}, errors={})
        entries = registry()
        for p in table("sequences"):
            pid = p["protein_id"]
            structure = models.get(pid, {"status": "excluded_inductive"})
            status = structure["status"]
            try:
                labels, edges, mapping = geometry(p, root, structure, int(options.get("degree_cap", 32)),
                                                   float(options.get("minimum_confidence", .5)))
            except (ValueError, ImportError, OSError) as exc:
                labels, edges, mapping = [], [], []
                status = "mapping_or_parser_failed"
                qc["errors"][pid] = str(exc)
            qc["by_status"][status] = qc["by_status"].get(status, 0) + 1
            for row in labels:
                residue.append(dict(protein_id=pid, **row, evidence=structure["evidence"]))
            pairs.extend(dict(protein_id=pid, **edge, evidence=structure["evidence"]) for edge in edges)
            targets = {key: np.asarray([r[key] for r in labels], dtype=float) for key in GEOMETRY} if labels else {}
            values = summarize(p["sequence"], targets, entries)
            glob.append(dict(protein_id=pid, values=[float(v) if np.isfinite(v) else None for v in values],
                             masks=np.isfinite(values).tolist(), structural_mapping=mapping))
        qc["labeled_residues"] = len(residue)
        qc["concept_coverage"] = {entry["concept_id"]: sum(r["masks"][i] for r in glob) / len(glob)
                                  for i, entry in enumerate(entries)}
        dump(root / "teacher_qc.json", qc)
        return [write("residue_concepts", residue), write("pair_concepts", pairs),
                write("global_concepts", glob), "teacher_qc.json"]

    invalidated = False
    try:
        for name, stage in zip(STAGES[:min(3, limit+1)], (prepare, structures, features)):
            old = manifest["stages"].get(name)
            if invalidated or not old or not intact(root, old):
                invalidated = True
                # Remove receipts for dependent stages before running so a failed
                # stage cannot leave stale downstream files marked reusable.
                for later in STAGES[STAGES.index(name):]:
                    manifest["stages"].pop(later, None)
                dump(manifest_path, manifest)
                manifest["stages"][name] = {n: checksum(root / n) for n in stage()}
                dump(manifest_path, manifest)
        if through == "package":
            qc = load(root / "teacher_qc.json")
            if options.get("required") and not qc["labeled_residues"]:
                manifest["stages"].pop("structures", None)
                raise ValueError("Required structure supervision produced no valid labels")
            manifest["audit"] = load(root / "audit.json")
            manifest["feature_coverage"] = qc["concept_coverage"]
            manifest["artifacts"] = {n: h for stage in manifest["stages"].values() for n, h in stage.items()}
            manifest["generated_utc"] = datetime.now(timezone.utc).isoformat()
            manifest["status"] = "READY"
            validate_candidate(root, manifest)
        dump(manifest_path, manifest)
    except (ValueError, OSError, ImportError, KeyError, SubprocessError) as exc:
        manifest["status"] = "INCOMPLETE"
        manifest["error"] = str(exc)
        dump(manifest_path, manifest)
        raise
    return manifest


def validate_candidate(root, manifest):
    ids = {row["protein_id"] for row in read_table(root, "sequences", manifest["table_format"])}
    for table in ("splits", "measurements", "global_concepts"):
        rows = read_table(root, table, manifest["table_format"])
        if {row["protein_id"] for row in rows} != ids:
            raise ValueError(f"Coverage mismatch in {table}")
    if not intact(root, manifest["artifacts"]):
        raise ValueError("Artifacts changed during preprocessing")
