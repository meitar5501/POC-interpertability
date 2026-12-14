"""Sequence and side-chain context from predicted retinal region weights."""
from __future__ import annotations

import numpy as np

PACKING = {
    "volume_spread": ("Å³ / 230", 0., .5, "Weighted standard deviation of the residue volume lookup values."),
    "top3_weighted_volume": (
        "weighted volume sum", 0., 3., "Sum of the three largest products of volume and predicted region weight."
    ),
}
RESIDUE_GROUPS = {
    "hydroxyl_fraction": "STY",
    "aspartate_fraction": "D",
    "glutamate_fraction": "E",
    "histidine_fraction": "H",
}
IDENTITY = {
    name: ("fraction", 0., 1., f"Predicted region-weighted fraction of residues in {residues}.")
    for name, residues in RESIDUE_GROUPS.items()
}
NEIGHBOR_PAIRS = {
    "acid_base_sequence_neighbors": ("acidic", "basic"),
    "donor_acceptor_sequence_neighbors": ("donor_capacity", "acceptor_capacity"),
    "polar_aromatic_sequence_neighbors": ("polar", "aromatic"),
}
NEIGHBORHOOD = {
    name: ("fraction", 0., 1., f"Weighted co-occurrence of {pair[0]} and {pair[1]} residues "
           "separated by 3 or 4 positions along the sequence.")
    for name, pair in NEIGHBOR_PAIRS.items()
}
CONTEXT_GROUPS = {"packing": PACKING, "identity": IDENTITY, "sequence_neighbors": NEIGHBORHOOD}


def identity_fields(sequence):
    return {name: np.array([aa in residues for aa in sequence], dtype=float)
            for name, residues in RESIDUE_GROUPS.items()}


def sequence_neighbor_scores(chemistry, weights):
    numerators = dict.fromkeys(NEIGHBOR_PAIRS, 0.)
    total = 0.
    for lag in (3, 4):
        pair_weights = weights[:-lag] * weights[lag:]
        total += pair_weights.sum()
        for name, (first, second) in NEIGHBOR_PAIRS.items():
            a, b = chemistry[first] > 0, chemistry[second] > 0
            matches = (a[:-lag] & b[lag:]) | (b[:-lag] & a[lag:])
            numerators[name] += pair_weights[matches].sum()
    return {name: value / total if total > 1e-10 else np.nan for name, value in numerators.items()}


def region_context(chemistry, identities, weights, groups):
    if weights.sum() < 1.0:
        return dict.fromkeys((name for group in groups for name in CONTEXT_GROUPS[group]), np.nan)
    result = {}
    if "packing" in groups:
        volume = chemistry["volume"]
        mean = np.average(volume, weights=weights)
        result["volume_spread"] = float(np.sqrt(np.average((volume - mean)**2, weights=weights)))
        result["top3_weighted_volume"] = float(np.sort(volume * weights)[-3:].sum())
    if "identity" in groups:
        result.update({name: np.average(field, weights=weights) for name, field in identities.items()})
    if "sequence_neighbors" in groups:
        result.update(sequence_neighbor_scores(chemistry, weights))
    return result
