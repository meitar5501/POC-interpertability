"""Compare a chemistry-only spectral head to soft retinal-pocket chemistry."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .data import REGIONS, aligner, similarity
from ..concepts import EXACT, exact_values
from ..core import checksum, dump, substitute
from ..data import verified_pairs
from ..models import fit_head, terms
from ..training import dataset, metrics

POCKET_CHEMISTRY = {"hydropathy", "polar", "aromatic", "acidic", "basic",
                    "volume", "donor_capacity", "acceptor_capacity", "titratable"}

def entries(regions):
    records = []
    for location in ("whole", "center", *regions):
        for name, (group, unit, lower, upper) in EXACT.items():
            if location in regions and name not in POCKET_CHEMISTRY:
                continue
            records.append(dict(concept_id=f"{location}.{name}", region=location, name=name, unit=unit,
                                group=group if location in ("whole", "center") else location,
                                lower=lower, upper=upper))
    return records


def features(sequence, registry, pocket=None):
    chemistry = exact_values(sequence)
    curve = None if pocket is None else pocket["region_probabilities"]
    weights = {} if pocket is None else {"pocket": np.asarray(pocket["probability"])}
    if curve is not None:
        weights.update({name: values for name, values in zip(REGIONS, np.asarray(curve).T, strict=True)})
    values = []
    for item in registry:
        field = chemistry[item["name"]]
        region = item["region"]
        if region == "whole":
            values.append(field.mean())
        elif region == "center":
            quarter = len(field) // 4
            values.append(field[quarter:len(field)-quarter].mean())
        else:
            mask = weights[region]
            values.append(np.average(field, weights=mask) if mask.sum() > 1e-10 else np.nan)
    return np.array(values)


def independent(rows, development):
    matcher = aligner()
    sequences = sorted({sequence for _, sequence in development})

    @lru_cache(maxsize=None)
    def near_development(seq):
        for ref in sequences:
            if min(len(seq), len(ref)) / max(len(seq), len(ref)) < .8:
                continue
            identity, coverage = similarity(matcher.align(ref, seq)[0])
            if identity >= .7 and coverage >= .8:
                return True
        return False

    excluded = {r["group_id"] for r in rows if near_development(r["sequence"])}
    return [r for r in rows if r["group_id"] not in excluded], sorted(excluded)


def compare(data, predictor, pocket_checkpoint, output, penalty=.2):
    manifest, rows, _ = dataset(data)
    train = [r for r in rows if r["split"] == "train"]
    test, excluded = independent([r for r in rows if r["split"] == "test"], predictor.checkpoint["development"])
    pockets = {seq: predictor.predict(seq) for seq in sorted({r["sequence"] for r in train+test})}
    region_names = ["pocket"]
    if predictor.checkpoint["architecture"] != "linear":
        region_names.extend(REGIONS)
    models, report = {}, {}
    pairs = list(verified_pairs(test))
    train_energy = np.array([r["energy_eV"] for r in train])
    test_nm = np.array([r["lambda_max_nm"] for r in test])
    test_energy = np.array([r["energy_eV"] for r in test])
    for name, groups in (("global_chemistry", []), ("global_and_pocket", region_names)):
        registry = entries(groups)
        x = np.stack([features(r["sequence"], registry, pockets[r["sequence"]]) for r in train])
        mean = np.array([col[np.isfinite(col)].mean() if np.isfinite(col).any() else 0 for col in x.T])
        x = np.where(np.isfinite(x), x, mean)
        head = fit_head(x, train_energy, train, registry, penalty, list(verified_pairs(train)), 1.0, [])
        models[name] = dict(head=head, registry=registry)
        prediction = [terms(features(r["sequence"], registry, pockets[r["sequence"]]), registry, [], head)
                      for r in test]
        nm = np.array([p["lambda_max_nm"] for p in prediction])
        energy = np.array([p["energy_eV"] for p in prediction])
        report[name] = dict(
            wavelength=metrics(test_nm, nm, test, 17, 200),
            energy=metrics(test_energy, energy, test, 17, 200),
            mutation_wavelength=metrics(np.array([test_nm[b]-test_nm[a] for a, b in pairs]),
                                        np.array([nm[b]-nm[a] for a, b in pairs]),
                                        [test[b] for _, b in pairs], 17, 200),
            mutation_energy=metrics(np.array([test_energy[b]-test_energy[a] for a, b in pairs]),
                                    np.array([energy[b]-energy[a] for a, b in pairs]),
                                    [test[b] for _, b in pairs], 17, 200),
        )
    result = dict(schema=1, pocket_sha256=checksum(pocket_checkpoint), spectra_signature=manifest["signature"],
                  models=models, comparison=report, test_groups=len({r["group_id"] for r in test}),
                  mutation_pairs=len(pairs), excluded_test_groups=excluded)
    dump(output, result)
    return result


def explain(sequence, mutation, predictor, fitted):
    variant = substitute(sequence, mutation)
    registry, head = fitted["registry"], fitted["head"]
    wt, mut = predictor.predict(sequence), predictor.predict(variant)
    values = [features(s, registry, p) for s, p in ((sequence, wt), (variant, wt), (variant, mut))]
    reference, chemistry, full = [terms(row, registry, [], head) for row in values]
    delta = full["energy_eV"] - reference["energy_eV"]
    return dict(wt=reference, mutant=full, delta_eV=delta,
                delta_nm=full["lambda_max_nm"]-reference["lambda_max_nm"],
                chemistry_at_fixed_weights_eV=chemistry["energy_eV"]-reference["energy_eV"],
                weight_change_after_chemistry_eV=full["energy_eV"]-chemistry["energy_eV"],
                interpretation="Ordered decomposition of model predictions; weights estimate pocket membership.")
