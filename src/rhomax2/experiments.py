"""Compare user-supplied candidates and complete model double-mutant cycles."""
import csv

from .core import canonical, substitute


def cycle(predictor, sequence, first, second):
    seq = canonical(sequence)
    if first[1:-1] == second[1:-1]:
        raise ValueError("Double-mutant cycles require distinct positions")
    a, b = substitute(seq, first), substitute(seq, second)
    ab = substitute(a, second)
    predictions = {name: predictor.predict(s) for name, s in zip(("WT", "A", "B", "AB"), (seq, a, b, ab))}
    contrasts = {}
    for unit in ("energy_eV", "lambda_max_nm"):
        contrasts[unit] = (predictions["AB"][unit] - predictions["A"][unit]
                           - predictions["B"][unit] + predictions["WT"][unit])
    return dict(epistasis_eV=contrasts["energy_eV"], wavelength_cycle_nm=contrasts["lambda_max_nm"],
                predictions={name: {unit: p[unit] for unit in contrasts} for name, p in predictions.items()},
                evidence_category="model_counterfactual")


def rank(candidates, predictors):
    with open(candidates, newline="", encoding="utf-8") as stream:
        selected = list(csv.DictReader(stream))
    result = []
    for i, row in enumerate(selected, 2):
        seq = canonical(row["sequence"])
        mutant = substitute(seq, row["mutation"])
        if row.get("second_mutation"):
            estimates = [cycle(p, seq, row["mutation"], row["second_mutation"]) for p in predictors]
            deltas = [v["epistasis_eV"] for v in estimates]
            unit = "eV"
            threshold = None
        else:
            deltas = [p.predict(mutant)["lambda_max_nm"]-p.predict(seq)["lambda_max_nm"] for p in predictors]
            unit = "nm"
            radii = [p.checkpoint["calibration"]["paired_radius_nm"] for p in predictors]
            threshold = sum(sorted(radii)[-2:]) if len(radii) >= 2 and None not in radii else None
        spread = max(deltas)-min(deltas) if len(deltas) >= 2 else None
        result.append(dict(csv_row=i, mutation=row["mutation"], second_mutation=row.get("second_mutation"),
                           role=row.get("role"), comparison_set=row.get("comparison_set"),
                           estimates=deltas, unit=unit, disagreement=spread,
                           exceeds_interval_threshold=spread > threshold if threshold is not None else None))
    # Rank within a unit; epistasis and wavelength magnitudes are not comparable.
    return sorted(result, key=lambda item: (item["unit"], -(item["disagreement"] or 0), item["csv_row"]))
