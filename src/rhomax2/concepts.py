"""Versioned, bounded concepts used by the spectral head."""
from __future__ import annotations

import numpy as np

from .core import AA

# Kyte–Doolittle hydropathy; normalized to [-1, 1].
HYDROPATHY = dict(zip(AA, (1.8, 2.5, -3.5, -3.5, 2.8, -.4, -3.2, 4.5, -3.9, 3.8,
                         1.9, -3.5, -1.6, -3.5, -4.5, -.8, -.7, 4.2, -.9, -1.3)))
# Residue van der Waals volume scale (Å³, rounded; divided by 230 for modeling).
VOLUME = dict(zip(AA, (89, 109, 111, 138, 190, 60, 153, 167, 169, 167,
                      163, 114, 113, 144, 174, 89, 116, 140, 228, 194)))
SETS = {
    "aromatic": "FWY", "polar": "NQST", "donor_capacity": "C KNRQSTWHY".replace(" ", ""),
    "acceptor_capacity": "CDEHNQSTY", "acidic": "DE", "basic": "KR",
    "titratable": "CDEHKRY", "glycine": "G", "proline": "P",
}
EXACT = {
    "hydropathy": ("surface_chemistry", "scaled KD index", -1.0, 1.0),
    "volume": ("size", "Å³ / 230", 0.0, 1.0),
    "aromatic": ("surface_chemistry", "fraction", 0.0, 1.0),
    "polar": ("polar_chemistry", "fraction", 0.0, 1.0),
    "donor_capacity": ("polar_chemistry", "fraction", 0.0, 1.0),
    "acceptor_capacity": ("polar_chemistry", "fraction", 0.0, 1.0),
    "acidic": ("charge_class", "fraction", 0.0, 1.0),
    "basic": ("charge_class", "fraction", 0.0, 1.0),
    "titratable": ("charge_class", "fraction", 0.0, 1.0),
    "glycine": ("backbone_context", "fraction", 0.0, 1.0),
    "proline": ("backbone_context", "fraction", 0.0, 1.0),
}
GEOMETRY = {
    "ca_contact_density": ("packing", "fraction", 0.0, 1.0),
    "ca_long_range_density": ("packing", "fraction", 0.0, 1.0),
}


def exact_values(sequence):
    result = {
        "hydropathy": np.array([HYDROPATHY[aa] / 4.5 for aa in sequence]),
        "volume": np.array([VOLUME[aa] / 230 for aa in sequence]),
    }
    result.update({key: np.array([float(aa in members) for aa in sequence]) for key, members in SETS.items()})
    return result


def registry():
    entries = []
    for ident, (group, unit, low, high) in {**EXACT, **GEOMETRY}.items():
        source = "exact_from_sequence" if ident in EXACT else "predicted_from_sequence"
        if ident in GEOMETRY:
            definition = "Fraction of eligible Cα neighbors within 8 Å; exclude sequence separation "
            definition += "< 3" if ident == "ca_contact_density" else "< 12"
        else:
            definition = f"Residue lookup for {ident.replace('_', ' ')} under a reference identity convention"
        for part in ("whole", "center"):
            entries.append(dict(concept_id=f"{part}.{ident}", residue_concept=ident, group=group,
                                region=part, scope="sequence_region", unit=unit, lower=low, upper=high,
                                evidence_category=source, definition=definition,
                                normalization="Mean over available residues in region; values are bounded"))
    return entries


def region(sequence_length, name):
    if name == "center":
        return slice(sequence_length // 4, sequence_length - sequence_length // 4)
    return slice(None)


def summarize(sequence, geometry, entries):
    values = {**exact_values(sequence), **geometry}
    result = []
    for entry in entries:
        field = values.get(entry["residue_concept"])
        selected = np.asarray([]) if field is None else field[region(len(sequence), entry["region"])]
        valid = selected[np.isfinite(selected)]
        result.append(float(np.mean(valid)) if len(valid) else np.nan)
    return np.asarray(result)
