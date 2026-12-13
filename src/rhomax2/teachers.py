"""Offline structure providers and masked geometric labels."""
from __future__ import annotations

import math
import shutil
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from time import monotonic

import numpy as np

from .core import atomic, checksum, digest, dump, encoded, load

THREE = dict(zip("ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),
                 "ACDEFGHIKLMNPQRSTVWY"))


class StructureProvider(ABC):
    @abstractmethod
    def generate(self, protein, target):
        """Return structure provenance. Raise for unavailable or invalid input."""

    def fingerprint(self, protein):
        return None


class Existing(StructureProvider):
    def __init__(self, cfg):
        self.directory = Path(cfg["directory"])
        self.kind = cfg.get("evidence", "predicted")
        self.version = cfg.get("version")
        if self.kind not in {"predicted", "experimental"} or not self.version:
            raise ValueError("Existing structures require evidence (predicted/experimental) and version")

    def source(self, protein):
        prefix = protein["protein_id"]
        return next((self.directory / (prefix + ext) for ext in (".pdb", ".cif")
                     if (self.directory / (prefix + ext)).is_file()), None)

    def fingerprint(self, protein):
        source = self.source(protein)
        return checksum(source) if source else None

    def generate(self, protein, target):
        source = self.source(protein)
        if not source:
            raise FileNotFoundError(f"No PDB/mmCIF for {protein['protein_id']}")
        name = "structure" + source.suffix
        atomic(target / name, source.read_bytes())
        return dict(path=name, evidence=self.kind, version=self.version, source_checksum=checksum(source))


class Mock(StructureProvider):
    def generate(self, protein, target):
        # Generated only for exercising the data contracts.
        points = [[2.3 * math.cos(i), 2.3 * math.sin(i), i * 1.5 + (i % 3) * .1]
                  for i in range(len(protein["sequence"]))]
        dump(target / "mock.json", points)
        return dict(path="mock.json", evidence="synthetic", version="mock-1")


class ColabFold(StructureProvider):
    def __init__(self, cfg):
        self.cfg = cfg
        self.command = shutil.which("colabfold_batch")
        if not self.command or not shutil.which("nvidia-smi"):
            raise ValueError("ColabFold requires colabfold_batch and a CUDA GPU")
        subprocess.run(["nvidia-smi", "-L"], check=True, capture_output=True)
        self.weights = Path(cfg["weights_directory"]).resolve()
        if not any(self.weights.rglob("params_*.npz")):
            raise ValueError("No local ColabFold weights found")
        self.msa = Path(cfg["msa_directory"])
        if not self.msa.is_dir() or not cfg.get("version") or not cfg.get("resource_policy_confirmed"):
            raise ValueError("Declare local A3M files, backend version and confirmed resource/licensing policy")

    def fingerprint(self, protein):
        path = self.msa / (protein["protein_id"] + ".a3m")
        return checksum(path) if path.is_file() else None

    def generate(self, protein, target):
        pid = protein["protein_id"]
        path = (self.msa / (pid + ".a3m")).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing local MSA: {pid}.a3m")
        query = next((line.strip() for line in path.read_text().splitlines() if line and not line.startswith(">")), "")
        if query != protein["sequence"]:
            raise ValueError("A3M query must exactly match the canonical sequence")
        start = monotonic()
        result = target / "colabfold"
        result.mkdir(exist_ok=True)
        with (target / "colabfold.log").open("w") as log:
            subprocess.run([self.command, str(path), str(result.resolve()), "--data", str(self.weights),
                            "--random-seed", str(self.cfg.get("seed", 0)), "--num-models", "1"],
                           check=True, stdout=log, stderr=subprocess.STDOUT)
        models = sorted(result.glob("*_unrelaxed_rank_001*.pdb"))
        if not models:
            raise ValueError("ColabFold did not emit a rank-1 PDB")
        return dict(path=str(models[0].relative_to(target)), evidence="predicted",
                    version=self.cfg["version"], msa_checksum=checksum(path),
                    seed=self.cfg.get("seed", 0), folding_seconds=monotonic()-start,
                    templates=False, pae_paths=[str(p.relative_to(target)) for p in sorted(result.glob("*pae*.json"))])


def structure_batch(proteins, root, cfg, synthetic, allow_fold):
    backend = cfg.get("backend", "none")
    if backend == "none":
        return [dict(protein_id=p["protein_id"], status="missing", backend="none") for p in proteins]
    if backend == "mock" and not synthetic:
        raise ValueError("Mock structures require synthetic: true")
    if backend == "colabfold" and not allow_fold:
        raise ValueError("ColabFold requires --allow-fold and a configured pilot cap")
    providers = {"existing": Existing, "mock": lambda _: Mock(), "colabfold": ColabFold}
    if backend not in providers:
        raise ValueError(f"Unknown structure backend {backend}")
    if backend == "colabfold" and not 0 < int(cfg.get("pilot_cap", 0)) >= len(proteins):
        raise ValueError("Eligible sequences exceed the configured ColabFold pilot cap")
    provider = providers[backend](cfg)
    records = []
    for protein in proteins:
        pid = protein["protein_id"]
        key = digest(encoded([pid, cfg, provider.fingerprint(protein)]))
        folder = root / "structures" / key
        folder.mkdir(parents=True, exist_ok=True)
        receipt = folder / "receipt.json"
        record = load(receipt) if receipt.exists() else {}
        if record.get("status") == "ok":
            path = folder / record["path"]
            if not path.exists() or checksum(path) != record["structure_checksum"]:
                record = {}
        if record.get("status") != "ok":
            start = monotonic()
            try:
                record = provider.generate(protein, folder)
                record.update(status="ok", structure_checksum=checksum(folder / record["path"]))
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                record = dict(status="failed", error=str(exc))
            record.update(runtime_seconds=monotonic()-start, backend=backend, protein_id=pid)
            dump(receipt, record)
        row = {**record, "cache_key": key}
        if row.get("path"):
            row["path"] = str((folder / row["path"]).relative_to(root))
        records.append(row)
    return records


def ca_atoms(path):
    if path.suffix == ".cif":
        from Bio.PDB import MMCIFParser

        model = next(MMCIFParser(QUIET=True).get_structure("teacher", str(path)).get_models())
        for chain in model:
            for residue in chain:
                if residue.resname in THREE and "CA" in residue:
                    atom = residue["CA"]
                    yield chain.id, residue.id, THREE[residue.resname], atom.coord, float(atom.bfactor)
        return
    for line in path.read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if (line.startswith("ATOM  ") and line[12:16].strip() == "CA"
                and line[16] in " A" and line[17:20] in THREE):
            yield (line[21], line[22:27], THREE[line[17:20]],
                   [float(line[i:i+8]) for i in (30, 38, 46)], float(line[60:66].strip() or "0"))


def geometry(protein, root, structure, degree_cap, min_confidence):
    seq = protein["sequence"]
    if structure["status"] != "ok":
        return [], [], []
    path = root / structure["path"]
    evidence = structure["evidence"]
    if evidence == "synthetic":
        xyz = np.asarray(load(path))
        mapping = [str(i + 1) for i in range(len(seq))]
        confidence = np.ones(len(seq))
    else:
        chains = {}
        for chain, position, aa, coordinate, quality in ca_atoms(path):
            chains.setdefault(chain, {}).setdefault(position, (aa, coordinate, quality))
        matches = [(chain, items) for chain, items in chains.items()
                   if "".join(aa for aa, _, _ in items.values()) == seq]
        if len(matches) != 1:
            raise ValueError("Need one exactly mapped Cα chain; ambiguous or incomplete mapping is masked")
        chain, items = matches[0]
        mapping = [f"{chain}:{pos}" for pos in items]
        xyz = np.asarray([coordinate for _, coordinate, _ in items.values()])
        confidence = (np.clip([quality for _, _, quality in items.values()], 0, 100) / 100
                      if evidence == "predicted" else np.ones(len(seq)))
    if not np.isfinite(xyz).all() or not np.isfinite(confidence).all():
        raise ValueError("Non-finite structure coordinates or confidence")
    available = confidence >= min_confidence
    residues, edges, degrees = [], [], np.zeros(len(seq), int)
    indices = np.arange(len(seq))
    for i, point in enumerate(xyz):
        distances = np.linalg.norm(xyz - point, axis=1)
        separation = np.abs(indices - i)
        row = dict(position=i+1, structure_position=mapping[i], confidence=float(confidence[i]))
        for name, cutoff in (("ca_contact_density", 3), ("ca_long_range_density", 12)):
            eligible = (separation >= cutoff) & available
            row[name] = float(np.mean(distances[eligible] <= 8)) if available[i] and eligible.any() else None
        residues.append(row)
        if available[i]:
            for j in np.flatnonzero((indices > i+2) & available & (distances <= 8)):
                if degrees[i] < degree_cap and degrees[j] < degree_cap:
                    edges.append(dict(i=i+1, j=int(j)+1, distance_angstrom=float(distances[j]),
                                      confidence=float(min(confidence[i], confidence[j]))))
                    degrees[i] += 1
                    degrees[j] += 1
    return residues, edges, mapping
