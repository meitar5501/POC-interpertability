"""Experimental retinal contacts, homology split, and frozen embedding cache."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen
import random
import re

import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.Data.PDBData import protein_letters_3to1

from ..core import atomic, canonical, checksum, config, dump, protein_id

REGIONS = ("ring", "chain", "schiff_base_end")
REGION_ATOMS = (
    {f"C{i}" for i in (1, 2, 3, 4, 5, 6, 16, 17, 18)},
    {f"C{i}" for i in (7, 8, 9, 10, 11, 12, 13, 19, 20)},
    {"C14", "C15"},
)
BINS = (4.0, 6.0, 8.0, 12.0)
RETINAL_CODES = ("RET",)
# RCSB Chemical Component Dictionary LYR, with numbering reversed relative to RET.
LYR_REGIONS = (
    {"C11", "C12", "C13", "C14", "C15", "C16", "C17", "C18", "C19"},
    {"C3", "C4", "C5", "C6", "C7", "C8", "C80", "C9", "C10"},
    {"C1", "C2"},
)
# Heavy-atom counts without terminal OXT. Incomplete residues have unknown labels.
HEAVY_COUNTS = dict(zip("ACDEFGHIKLMNPQRSTVWY", (5, 6, 8, 9, 11, 4, 10, 8, 9, 8,
                                                          8, 8, 7, 9, 11, 6, 7, 7, 14, 12)))


def read_atoms(cif):
    columns = [
        "label_asym_id", "label_entity_id", "label_seq_id", "label_comp_id",
        "label_atom_id", "type_symbol", "label_alt_id", "occupancy",
        "Cartn_x", "Cartn_y", "Cartn_z", "pdbx_PDB_model_num",
    ]
    sites = defaultdict(lambda: defaultdict(list))
    for chain, entity, pos, comp, atom, element, alt, occ, x, y, z, model in zip(
        *(cif[f"_atom_site.{col}"] for col in columns), strict=True
    ):
        if model != "1" or element.upper() in {"H", "D"} or float(occ) <= 0:
            continue
        xyz = [float(x), float(y), float(z)]
        if np.isfinite(xyz).all():
            sites[chain, entity, pos, comp][atom].append((alt, float(occ), xyz))
    for ident, atoms in sites.items():
        alt_score = defaultdict(float)
        for observations in atoms.values():
            for alt, occ, _ in observations:
                if alt not in {".", "?"}:
                    alt_score[alt] += occ
        selected = max(sorted(alt_score), key=alt_score.get) if alt_score else "."
        yield ident, {
            name: max(eligible, key=lambda row: row[1])[2]
            for name, observations in atoms.items()
            if (eligible := [row for row in observations if row[0] in {".", "?", selected}])
        }


def min_distance(left, right):
    return float(np.linalg.norm(np.asarray(left)[:, None] - np.asarray(right)[None, :], axis=-1).min())


def labels_from_cif(path, spec, cutoff):
    cif = MMCIF2Dict(str(path))
    if not any("DIFFRACTION" in method or "ELECTRON MICROSCOPY" in method
               for method in cif.get("_exptl.method", ())):
        raise ValueError("Expected experimental diffraction or electron microscopy")
    polymers = {}
    for entity, polymer, sequence in zip(cif["_entity_poly.entity_id"], cif["_entity_poly.type"],
                                         cif["_entity_poly.pdbx_seq_one_letter_code_can"], strict=True):
        if polymer == "polypeptide(L)":
            try:
                polymers[entity] = canonical(sequence)
            except ValueError:
                continue
    codes = set(spec.get("retinal_codes", RETINAL_CODES))
    ligands, chains, attached = [], defaultdict(dict), defaultdict(list)
    for (chain, entity, pos, comp), atoms in read_atoms(cif):
        if comp in codes and entity not in polymers and (not spec.get("ligand_chain") or chain == spec["ligand_chain"]):
            # The retinal carbon skeleton is invariant for the supported naming convention.
            if set.union(*REGION_ATOMS).issubset(atoms):
                ligands.append((chain, comp, atoms, REGION_ATOMS, "C15"))
        if entity in polymers and pos.isdigit() and (not spec.get("chain") or chain == spec["chain"]):
            idx = int(pos)
            sequence = polymers[entity]
            if not 0 < idx <= len(sequence):
                continue
            if comp == "LYR" and sequence[idx-1] == "K":
                ligand_names = set.union(*LYR_REGIONS)
                if ligand_names.issubset(atoms) and "NZ" in atoms:
                    distance = min_distance([atoms["NZ"]], [atoms["C1"]])
                    attached[chain, entity].append((distance, idx, chain, comp, atoms, LYR_REGIONS))
                atoms = {name: xyz for name, xyz in atoms.items() if name not in ligand_names}
                comp = "LYS"
            if protein_letters_3to1.get(comp) == sequence[idx - 1]:
                chains[chain, entity][idx] = atoms
    rows = []
    for (chain, entity), residues in sorted(chains.items()):
        sequence = polymers[entity]
        candidates = [
            (min_distance([atoms["NZ"]], [lig[link]]), idx, lchain, code, lig, groups)
            for idx, atoms in residues.items() if sequence[idx-1] == "K" and "NZ" in atoms
            for lchain, code, lig, groups, link in ligands
        ] + attached[chain, entity]
        candidates.sort(key=lambda row: row[0])
        if not candidates or candidates[0][0] > 2.0 or (len(candidates) > 1 and candidates[1][0] < 2.0):
            continue
        bond, lysine, ligand_chain, code, ligand, atom_groups = candidates[0]
        # Count retinal atoms only. The Schiff-base nitrogen belongs to Lys in these files.
        carbon = [ligand[name] for name in sorted(set.union(*atom_groups))]
        distances, regions = [], []
        for i, aa in enumerate(sequence, 1):
            atoms = list(residues.get(i, {}).values())
            count = len(set(residues.get(i, {})) - {"OXT"})
            if count != HEAVY_COUNTS[aa]:
                distances.append(None)
                regions.append(None)
            else:
                distances.append(min_distance(atoms, carbon))
                regions.append([int(min_distance(atoms, [ligand[name] for name in sorted(region)]) <= cutoff)
                                for region in atom_groups])
        if distances[lysine-1] is not None and sum(d is not None and d <= cutoff for d in distances) >= 3:
            resolution = next(iter(cif.get("_refine.ls_d_res_high",
                                           cif.get("_em_3d_reconstruction.resolution", []))), None)
            rows.append(dict(id=f'{spec["pdb"]}:{chain}', pdb=spec["pdb"], chain=chain, family=spec["family"],
                             ligand_chain=ligand_chain, ligand_code=code, lysine=lysine,
                             bond_angstrom=bond, resolution_angstrom=resolution, distance=distances,
                             regions=regions, sequence=sequence, structure_sha256=checksum(path)))
    if not rows:
        raise ValueError("No unambiguous retinal/C15–lysine/NZ pair with enough complete residues")
    return rows


def prepare(settings, root, offline=False):
    root = Path(root)
    rows, rejected = [], []
    cutoff = float(settings["contact_angstrom"])
    if not 0 < cutoff <= BINS[-1]:
        raise ValueError("Invalid retinal contact cutoff")
    for spec in settings["references"]:
        pdb = spec["pdb"].upper()
        if not re.fullmatch(r"[0-9A-Z]{4}", pdb):
            raise ValueError(f"Invalid PDB ID: {pdb}")
        path = Path(spec.get("file", root / "structures" / f"{pdb}.cif"))
        try:
            if not path.exists() and not offline and "file" not in spec:
                with urlopen(f"https://files.rcsb.org/download/{pdb}.cif", timeout=30) as stream:
                    raw = stream.read(25_000_001)
                if len(raw) > 25_000_000 or not raw.startswith(b"data_"):
                    raise ValueError(f"Unexpected mmCIF response for {pdb}")
                atomic(path, raw)
            rows.extend(labels_from_cif(path, dict(spec, pdb=pdb), cutoff))
        except (KeyError, OSError, ValueError) as exc:
            rejected.append(dict(pdb=pdb, reason=str(exc)))
    unique = {}
    for row in rows:
        previous = unique.get(row["sequence"])
        if previous and previous["family"] != row["family"]:
            raise ValueError(f'Conflicting family labels for identical sequences: {row["id"]}')
        if previous is None or sum(x is not None for x in row["distance"]) > sum(
            x is not None for x in previous["distance"]
        ):
            unique[row["sequence"]] = row
    duplicate_count = len(rows) - len(unique)
    rows = list(unique.values())
    assign_groups(rows, float(settings["identity"]), float(settings["alignment_coverage"]))
    output = dict(schema=1, contact_angstrom=cutoff, records=rows, rejected=rejected,
                  duplicate_chains_or_sequences=duplicate_count)
    dump(root / "labels.json", output)
    if not rows:
        raise ValueError(f"No usable structures. See {root / 'labels.json'}")
    return output


def aligner():
    result = PairwiseAligner(mode="global")
    result.substitution_matrix = substitution_matrices.load("BLOSUM62")
    result.open_gap_score = -10
    result.extend_gap_score = -0.5
    return result


def similarity(alignment):
    a, b = alignment.indices
    matched = (a >= 0) & (b >= 0)
    if not matched.any():
        return 0.0, 0.0
    identity = sum(alignment.target[i] == alignment.query[j] for i, j in zip(a[matched], b[matched]))
    return identity / int(matched.sum()), float(matched.sum() / max(len(alignment.target), len(alignment.query)))


def assign_groups(rows, threshold, coverage):
    from ..data import Groups

    if not 0 < threshold <= 1 or not 0 < coverage <= 1:
        raise ValueError("Identity and coverage thresholds must be in (0, 1]")
    groups = Groups(row["id"] for row in rows)
    matcher = aligner()
    for i, left in enumerate(rows):
        for right in rows[:i]:
            identity, overlap = similarity(matcher.align(left["sequence"], right["sequence"])[0])
            if left["pdb"] == right["pdb"] or (identity >= threshold and overlap >= coverage):
                groups.join(left["id"], right["id"])
    for row in rows:
        row["group"] = groups.find(row["id"])


def splits(rows, seed, held_out=None):
    groups = sorted({row["group"] for row in rows})
    random.Random(seed).shuffle(groups)
    if len(groups) < 3:
        raise ValueError("At least three independent groups are needed for train, validation, and test")
    if held_out is not None:
        test = {r["group"] for r in rows if r["family"] == held_out}
        if not test or len(set(groups) - test) < 2:
            raise ValueError(f"Cannot hold out family {held_out!r} with enough remaining groups")
    else:
        test = set(groups[:max(1, round(len(groups) * .2))])
    left = [g for g in groups if g not in test]
    validation = set(left[:max(1, round(len(left) * .2))])
    return {key: [r for r in rows if r["group"] in group_set] for key, group_set in (
        ("train", set(left) - validation), ("validation", validation), ("test", test)
    )}


class Embeddings:
    def __init__(self, root, encoder_settings):
        from ..core import digest, encoded

        relevant = {k: v for k, v in encoder_settings.items() if k not in {"device", "local_files_only"}}
        self.root = Path(root) / digest(encoded(relevant))
        self.config = encoder_settings
        self.encoder = None

    def get(self, sequence):
        from ..models import Encoder
        from io import BytesIO

        path = self.root / f"{protein_id(sequence)}.npy"
        if path.exists():
            result = np.load(path, allow_pickle=False)
            if result.ndim != 2 or result.shape[0] != len(sequence) or not np.isfinite(result).all():
                raise ValueError(f"Invalid embedding cache file: {path}")
            return result
        if self.encoder is None:
            self.encoder = Encoder(self.config)
        values = self.encoder.encode(sequence).astype(np.float16)
        stream = BytesIO()
        np.save(stream, values, allow_pickle=False)
        atomic(path, stream.getvalue())
        return values


def encoder_settings(path, settings, device=None):
    encoder = config(Path(path).parent / settings["encoder_config"])
    if device is not None:
        encoder["device"] = device
    if "layer" in settings:
        encoder["layer"] = int(settings["layer"])
    return encoder
