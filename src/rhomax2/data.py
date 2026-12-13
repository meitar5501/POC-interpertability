"""Lossless CSV normalization and group-aware split construction."""
from __future__ import annotations

import csv
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

from .core import canonical, digest, encoded, positive, protein_id, reciprocal, substitute

CONDITIONS = ("pH", "temperature_c", "chromophore", "assay_or_state", "notes")


def normalize(path, aliases):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        source = csv.DictReader(stream, strict=True)
        required = {"sequence", "lambda_max_nm"}
        fields = source.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError("Duplicate CSV headers")
        if any(aliases.get(key, key) not in fields for key in required):
            raise ValueError("CSV requires sequence and lambda_max_nm (explicit nm units)")
        records = []
        occurrences = Counter()
        for line, row in enumerate(source, 2):
            def get(key):
                return (row.get(aliases.get(key, key)) or "").strip() or None

            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("Ragged CSV row")
                raw = row[aliases.get("sequence", "sequence")]
                sequence = canonical(raw)
                wavelength = positive(get("lambda_max_nm"))
                row_hash = digest(encoded(row))
                occurrences[row_hash] += 1
                mutations = get("mutation_list")
                records.append(dict(
                    measurement_id=f"{row_hash}:{occurrences[row_hash]}", raw_row=line,
                    raw_sequence=raw, protein_id=protein_id(sequence), sequence=sequence,
                    lambda_max_nm=wavelength, energy_eV=reciprocal(wavelength),
                    cluster_id=get("cluster"), source_id=get("source_id"), doi=get("doi"),
                    supplied_measurement_id=get("measurement_id"), parent_wt_id=get("parent_wt_id"),
                    mutation_list=[item.strip() for item in mutations.split(";")] if mutations else None,
                    conditions={key: get(key) for key in CONDITIONS}, metadata_json=encoded(row).decode(),
                    quality_flags=[],
                ))
                if occurrences[row_hash] > 1:
                    records[-1]["quality_flags"].append("duplicate_raw_row")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"CSV row {line}: {exc}") from exc
    if not records:
        raise ValueError("CSV has no measurements")
    verify_parents(records)
    return records


def verify_parents(rows):
    ids = {}
    for row in rows:
        for key in (row["measurement_id"], row["protein_id"], row["supplied_measurement_id"]):
            if key is None:
                continue
            if key in ids and ids[key]["protein_id"] != row["protein_id"]:
                raise ValueError(f"Identifier refers to multiple proteins: {key}")
            ids[key] = row
    for row in rows:
        if row["parent_wt_id"] is None:
            if row["mutation_list"]:
                row["quality_flags"].append("unverified_mutation_list")
            continue
        if row["parent_wt_id"] not in ids or not row["mutation_list"]:
            row["quality_flags"].append("unverified_parent")
            continue
        parent = ids[row["parent_wt_id"]]
        sequence = parent["sequence"]
        positions = set()
        try:
            for mutation in row["mutation_list"]:
                position = mutation[1:-1]
                if position in positions:
                    raise ValueError("Repeated mutation position")
                positions.add(position)
                sequence = substitute(sequence, mutation)
            if sequence != row["sequence"] or sequence == parent["sequence"]:
                raise ValueError("Substitutions do not reproduce mutant")
            row["verified_parent_protein_id"] = parent["protein_id"]
        except ValueError:
            row["quality_flags"].append("unverified_mutation_list")
    for row in rows:
        row.setdefault("verified_parent_protein_id", None)


def similarity(left, right):
    """Global edit similarity; exact dynamic programming, linear memory."""
    if left == right:
        return 1.0
    if len(right) > len(left):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, first in enumerate(left, 1):
        current = [i]
        for j, second in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j-1] + (first != second)))
        previous = current
    return 1 - previous[-1] / len(left)


class Groups:
    def __init__(self, ids):
        self.parent = {key: key for key in ids}

    def find(self, key):
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def join(self, left, right):
        low, high = sorted((self.find(left), self.find(right)))
        self.parent[high] = low


def homology_edges(sequences, method, identity, coverage, limit, executable="mmseqs"):
    if method == "edit":
        if len(sequences) > limit:
            raise ValueError("Edit grouping exceeds configured size limit; configure MMseqs2")
        ids = sorted(sequences)
        for i, left in enumerate(ids):
            for right in ids[:i]:
                short, long = sorted((len(sequences[left]), len(sequences[right])))
                if short / long >= identity and similarity(sequences[left], sequences[right]) >= identity:
                    yield left, right
        return
    if method != "mmseqs":
        raise ValueError(f"Unknown grouping method: {method}")
    with TemporaryDirectory(prefix="rhomax-mmseqs-") as temp:
        root = Path(temp)
        fasta = root / "all.fasta"
        fasta.write_text("".join(f">{key}\n{value}\n" for key, value in sorted(sequences.items())))
        target = root / "matches.tsv"
        env = None
        if os.name == "nt" and Path(executable).is_absolute():
            # The native Windows release bundles its shell utilities alongside the executable.
            env = dict(os.environ, PATH=str(Path(executable).parent) + os.pathsep + os.environ.get("PATH", ""))
        subprocess.run(
            [executable, "easy-search", str(fasta), str(fasta), str(target), str(root / "tmp"),
             "--min-seq-id", str(identity), "-c", str(coverage), "--cov-mode", "0",
             "--max-seqs", str(len(sequences)), "-s", "7.5", "--format-output", "query,target"],
            check=True, env=env,
        )
        for line in target.read_text().splitlines():
            left, right = line.split("\t")
            yield left, right


def split_dataset(rows, options):
    sequences = {r["protein_id"]: r["sequence"] for r in rows}
    grouping = Groups(sequences)
    supplied = {}
    method = options.get("method", "edit")
    identity = float(options.get("identity", 0.7))
    coverage = float(options.get("coverage", 0.8))
    if not (0 < identity <= 1 and 0 < coverage <= 1):
        raise ValueError("Homology identity and coverage must be in (0, 1]")
    edge_count = 0
    matches = homology_edges(sequences, method, identity, coverage, options.get("edit_limit", 500),
                             options.get("executable", "mmseqs"))
    for left, right in matches:
        grouping.join(left, right)
        edge_count += left != right
    parent_ids = {key: r["protein_id"] for r in rows for key in
                  (r["measurement_id"], r["protein_id"], r["supplied_measurement_id"]) if key}
    for row in rows:
        key = row["protein_id"]
        if row["cluster_id"]:
            grouping.join(key, supplied.setdefault(row["cluster_id"], key))
        # Keep even supplied but unresolved relationships out of opposing partitions.
        if row["parent_wt_id"]:
            parent = row["parent_wt_id"]
            grouping.join(key, supplied.setdefault(("background", parent), key))
            if parent in parent_ids:
                grouping.join(key, parent_ids[parent])
        if row["verified_parent_protein_id"]:
            grouping.join(key, row["verified_parent_protein_id"])
    membership = {key: grouping.find(key) for key in sequences}
    groups = sorted(set(membership.values()))
    fractions = [float(options.get(name, 0.2)) for name in ("test", "validation")]
    if min(fractions) <= 0 or sum(fractions) >= 1 or len(groups) < 3:
        raise ValueError("Need at least three independent groups and positive train/validation/test fractions")
    random.Random(options.get("seed", 0)).shuffle(groups)
    n_test = max(1, min(len(groups)-2, round(len(groups) * fractions[0])))
    n_val = max(1, min(len(groups)-n_test-1, round(len(groups) * fractions[1])))
    assignments = dict(zip(groups, ["test"] * n_test + ["validation"] * n_val +
                           ["train"] * (len(groups)-n_test-n_val)))
    splits = [dict(protein_id=key, group_id=group, split=assignments[group]) for key, group in sorted(membership.items())]
    records = [dict(protein_id=key, sequence=value) for key, value in sorted(sequences.items())]
    for row in rows:
        row["cluster_source"] = "reconciled" if row["cluster_id"] else "computed"
    observations = defaultdict(list)
    for r in rows:
        key = (r["protein_id"], encoded(r["conditions"]).decode(), r["source_id"], r["doi"])
        observations[key].append(r["lambda_max_nm"])
    replicates = [dict(protein_id=k[0], conditions_json=k[1], source_id=k[2], doi=k[3],
                       count=len(v), spread_nm=max(v)-min(v))
                  for k, v in observations.items() if len(v) > 1]
    backgrounds = defaultdict(set)
    for r in rows:
        if r["verified_parent_protein_id"]:
            backgrounds[r["verified_parent_protein_id"]].add(r["protein_id"])
    audit = dict(measurements=len(rows), unique_sequences=len(records), resolved_groups=len(groups),
                 groups_by_split=dict(Counter(assignments.values())), split_overlap=0, method=method,
                 min_identity=identity, min_coverage=coverage if method == "mmseqs" else None,
                 homology_matches=edge_count, verified_backgrounds=len(backgrounds),
                 mutant_counts=sorted(map(len, backgrounds.values())), replicate_sets=replicates,
                 quality_flags=dict(Counter(flag for r in rows for flag in r["quality_flags"])))
    return records, splits, audit


def verified_pairs(rows):
    """Only explicitly related, assay-matched WT/mutant observations."""
    by_id = defaultdict(list)
    for index, row in enumerate(rows):
        by_id[row["protein_id"]].append(index)
    for mi, mutant in enumerate(rows):
        parent = mutant["verified_parent_protein_id"]
        if not parent or not mutant["conditions"]["assay_or_state"]:
            continue
        keys = ("source_id", "doi", "conditions")
        for wi in by_id[parent]:
            if all(rows[wi][key] == mutant[key] for key in keys):
                yield wi, mi
