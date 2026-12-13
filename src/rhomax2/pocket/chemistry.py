"""Chemical propensity features from a sequence and predicted region weights."""
from __future__ import annotations

import numpy as np

# Rounded reference side-chain pKa values for aqueous amino acids.
# These are fixed conventions, independent of the predicted pocket environment.
ACID_PKA = {"D": 3.9, "E": 4.2, "C": 8.3, "Y": 10.1}
BASE_PKA = {"H": 6.0, "K": 10.5, "R": 12.5}


def reference_charge(aa, ph):
    if aa in ACID_PKA:
        return -1 / (1 + 10 ** (ACID_PKA[aa] - ph))
    if aa in BASE_PKA:
        return 1 / (1 + 10 ** (ph - BASE_PKA[aa]))
    return 0.0


REFERENCE_CHARGE = {aa: reference_charge(aa, 7) for aa in ACID_PKA | BASE_PKA}
REFERENCE_CHARGE_SWING = {aa: reference_charge(aa, 6) - reference_charge(aa, 8)
                          for aa in REFERENCE_CHARGE}

HYDROGEN_WATER = {
    "donor_acceptor_pair_propensity": (
        "fraction", 0., 1., "Co-presence of distinct donor-capable and acceptor-capable side chains."
    ),
    "water_compatible_pair_propensity": (
        "fraction", 0., 1., "Co-presence of distinct side chains capable of hydrogen bonding to water."
    ),
}
CHARGE_PROTONATION = {
    "acid_base_pair_propensity": (
        "fraction", 0., 1., "Co-presence of distinct Asp/Glu and Lys/Arg side chains."
    ),
    "reference_charge_ph7": (
        "reference charge / residue", -1., 1., "Mean independent side-chain charge at reference pH 7."
    ),
    "reference_charge_swing_ph6_to_8": (
        "reference charge change / residue", 0., 1.,
        "Mean charge at reference pH 6 minus pH 8 using independent side-chain pKa values."
    ),
}


def distinct_pair_fraction(weights, first, second, pair_mass):
    if pair_mass <= 1e-10:
        return np.nan
    shared = np.dot(weights * weights, first * second)
    return float(np.clip((np.dot(weights, first) * np.dot(weights, second) - shared) / pair_mass, 0, 1))


def reference_charge_values(sequence):
    return (
        np.array([REFERENCE_CHARGE.get(aa, 0.) for aa in sequence]),
        np.array([REFERENCE_CHARGE_SWING.get(aa, 0.) for aa in sequence]),
    )


def region_proxies(chemistry, reference, weights):
    total = weights.sum()
    if total < 1.0:
        return dict.fromkeys(HYDROGEN_WATER | CHARGE_PROTONATION, np.nan)
    donors, acceptors = chemistry["donor_capacity"], chemistry["acceptor_capacity"]
    water_compatible = np.maximum(donors, acceptors)
    pair_mass = total**2 - np.dot(weights, weights)
    return {
        "donor_acceptor_pair_propensity": distinct_pair_fraction(weights, donors, acceptors, pair_mass),
        "water_compatible_pair_propensity": distinct_pair_fraction(weights, water_compatible,
                                                                  water_compatible, pair_mass),
        "acid_base_pair_propensity": distinct_pair_fraction(weights, chemistry["acidic"],
                                                          chemistry["basic"], pair_mass),
        "reference_charge_ph7": float(np.dot(weights, reference[0]) / total),
        "reference_charge_swing_ph6_to_8": float(np.dot(weights, reference[1]) / total),
    }
