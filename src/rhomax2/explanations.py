"""Exact mutation contrasts, evidence validation and deterministic EN/HE text."""
from __future__ import annotations

from math import isclose, isfinite
from typing import Literal, TypedDict

import numpy as np

from .core import TOL, canonical, reciprocal, substitute
from .data import similarity



class SpectralContrast(TypedDict):
    wt_E: float
    mut_E: float
    delta_E: float
    wt_lambda: float
    mut_lambda: float
    delta_lambda: float
    energy_unit: Literal["eV"]
    wavelength_unit: Literal["nm"]
    evidence_category: Literal["model_counterfactual"]


class Uncertainty(TypedDict):
    paired_interval_nm: list[float] | None
    ensemble_delta_range_nm: list[float] | None
    OOD: bool
    nearest_train_edit_similarity: list[float]
    OOD_threshold: float
    direction_class: Literal["red", "blue", "indeterminate"]
    direction_threshold_nm: float


class EvidenceLedger(TypedDict):
    mutation: dict
    predictions: SpectralContrast
    uncertainty: Uncertainty
    concept_changes: list[dict]
    groups_eV: dict[str, float]
    interactions: dict[str, float]
    latent_changes: list[dict]
    latent_eV: float
    latent_status: Literal["disabled"]
    interventions: dict
    alternative_explanations: list[dict]
    experiment_match: dict | None
    mechanism: Literal["abstain"]
    claims: list[dict]
    synthetic: bool


def delta_map(before, after):
    if before.keys() != after.keys():
        raise ValueError("WT and mutant term sets differ")
    return {key: after[key]-before[key] for key in before}


def explain(predictor, sequence, notation, language="en"):
    sequence = canonical(sequence)
    mutant = substitute(sequence, notation)
    wt_values, mut_values = predictor.features(sequence), predictor.features(mutant)
    wt = predictor.evaluate_features(wt_values)
    mut = predictor.evaluate_features(mut_values)
    delta_e = mut["energy_eV"] - wt["energy_eV"]
    delta_nm = mut["lambda_max_nm"] - wt["lambda_max_nm"]
    group_deltas = delta_map(wt["groups_eV"], mut["groups_eV"])
    interactions = delta_map(wt["interactions_eV"], mut["interactions_eV"])
    concepts = []
    for before, after, ef, em in zip(wt["concepts"], mut["concepts"], wt["features_eV"], mut["features_eV"]):
        present = before["mask"] and after["mask"]
        concepts.append(dict(
            after, delta=after["value"]-before["value"] if present else None, mask=present,
            contribution_eV=em-ef, wt_value=before["value"], mut_value=after["value"],
            fidelity_status="deterministic" if after["evidence_category"] == "exact_from_sequence"
            else "absolute_and_delta_unvalidated", stability=None,
            warnings=[] if present else ["A concept value is masked"],
        ))
    patching = {}
    member_deltas = []
    for before, after in zip(predictor.ensemble(wt_values), predictor.ensemble(mut_values)):
        member_deltas.append(after-before)
    for group in sorted(group_deltas, key=lambda key: (-abs(group_deltas[key]), key))[:3]:
        patch = mut_values.copy()
        for i, entry in enumerate(predictor.entries):
            if entry["group"] == group:
                patch[i] = wt_values[i]
        patched = predictor.evaluate_features(patch)
        patching[group] = dict(delta_from_mutant_eV=patched["energy_eV"]-mut["energy_eV"],
                               evidence_category="model_concept_intervention",
                               warning="Hybrid concept state may be off the training manifold")
    ckpt = predictor.checkpoint
    radius = ckpt["calibration"]["paired_radius_nm"]
    ensemble_range = [min(member_deltas), max(member_deltas)] if member_deltas else None
    interval = [delta_nm-radius, delta_nm+radius] if radius is not None else None
    refs = ckpt["train_sequences"]
    scores = [max((similarity(s, ref) for ref in refs), default=0.0) for s in (sequence, mutant)]
    threshold = float(ckpt["encoder"].get("minimum_ood_similarity", .3))
    ood = min(scores) < threshold
    dead_band = float(ckpt["encoder"].get("direction_threshold_nm", 0))
    direction = "indeterminate"
    if interval and not ood:
        if interval[0] > dead_band:
            direction = "red"
        elif interval[1] < -dead_band:
            direction = "blue"
    ledger: EvidenceLedger = dict(
        mutation=dict(notation=notation, numbering="1-based sequence", validation="verified"),
        predictions=dict(wt_E=wt["energy_eV"], mut_E=mut["energy_eV"], delta_E=delta_e,
                         wt_lambda=wt["lambda_max_nm"], mut_lambda=mut["lambda_max_nm"], delta_lambda=delta_nm,
                         energy_unit="eV", wavelength_unit="nm", evidence_category="model_counterfactual"),
        uncertainty=dict(paired_interval_nm=interval, ensemble_delta_range_nm=ensemble_range, OOD=ood,
                         nearest_train_edit_similarity=scores, OOD_threshold=threshold,
                         direction_class=direction, direction_threshold_nm=dead_band),
        concept_changes=concepts, groups_eV=group_deltas, interactions=interactions,
        latent_changes=[], latent_eV=mut["latent_eV"]-wt["latent_eV"], latent_status="disabled",
        interventions=patching, alternative_explanations=[], experiment_match=None, mechanism="abstain",
        claims=[
            dict(claim_id="prediction", text_key="prediction", evidence_ids=["predictions", "uncertainty"],
                 permitted_strength="model_counterfactual"),
            dict(claim_id="groups", text_key="groups", evidence_ids=["groups_eV", "interactions", "latent_eV"],
                 permitted_strength="terms_of_model"),
            dict(claim_id="evidence", text_key="abstain", evidence_ids=["concept_changes", "experiment_match"],
                 permitted_strength="abstention"),
        ],
        synthetic=ckpt["synthetic"],
    )
    validate(ledger)
    text = render(ledger, language)
    validate(ledger, text, language)
    return dict(ledger=ledger, narrative=text)


def validate(ledger, narrative=None, language="en"):
    """Validate ledger invariants and admit only renderings from approved templates."""
    p = ledger["predictions"]
    if p["energy_unit"] != "eV" or p["wavelength_unit"] != "nm":
        raise ValueError("Unit mismatch")
    if not (isclose(p["wt_lambda"], reciprocal(p["wt_E"]), abs_tol=TOL) and
            isclose(p["mut_lambda"], reciprocal(p["mut_E"]), abs_tol=TOL) and
            isclose(p["mut_E"]-p["wt_E"], p["delta_E"], abs_tol=TOL) and
            isclose(p["mut_lambda"]-p["wt_lambda"], p["delta_lambda"], abs_tol=TOL)):
        raise ValueError("Predictions or contrasts are inconsistent")
    residual = ledger["latent_eV"]
    if (ledger["latent_status"] != "disabled" or ledger["latent_changes"] or residual != 0):
        raise ValueError("This schema version accepts only a disabled latent branch")
    total = sum(ledger["groups_eV"].values()) + sum(ledger["interactions"].values()) + residual
    if not isclose(total, p["delta_E"], abs_tol=TOL, rel_tol=0):
        raise ValueError("Energy contributions do not close")
    by_group = {key: 0.0 for key in ledger["groups_eV"]}
    for c in ledger["concept_changes"]:
        if c["evidence_category"] not in {"exact_from_sequence", "predicted_from_sequence"}:
            raise ValueError("Unrecognized concept evidence")
        if c["mask"] and not isclose(c["mut_value"]-c["wt_value"], c["delta"], abs_tol=TOL):
            raise ValueError("Concept delta is inconsistent")
        by_group[c["group"]] += c["contribution_eV"]
    if any(not isclose(v, ledger["groups_eV"][k], abs_tol=TOL) for k, v in by_group.items()):
        raise ValueError("Per-concept deltas do not close to groups")
    u = ledger["uncertainty"]
    interval = u["paired_interval_nm"]
    if interval and (len(interval) != 2 or not all(map(isfinite, interval)) or
                     not interval[0] <= p["delta_lambda"] <= interval[1]):
        raise ValueError("Invalid interval")
    expected = "indeterminate"
    if interval and not u["OOD"]:
        threshold = u["direction_threshold_nm"]
        if interval[0] > threshold and p["delta_lambda"] > 0:
            expected = "red"
        elif interval[1] < -threshold and p["delta_lambda"] < 0:
            expected = "blue"
    if u["direction_class"] != expected or ledger["mechanism"] != "abstain":
        raise ValueError("Unsupported direction or mechanistic claim")
    for claim in ledger["claims"]:
        if any(key not in ledger for key in claim["evidence_ids"]):
            raise ValueError("Claim has an unresolved evidence reference")
    if narrative is not None and narrative != render(ledger, language):
        raise ValueError("Narrative is inconsistent with approved ledger rendering")
    return True


HE_GROUPS = dict(surface_chemistry="כימיית שיירים", size="נפח שיירים", polar_chemistry="קוטביות",
                 charge_class="סיווג מטען", backbone_context="הקשר שלד", packing="אריזה חזויה")


def render(ledger, language):
    if language not in {"en", "he"}:
        raise ValueError("Supported languages are en and he")
    p, u = ledger["predictions"], ledger["uncertainty"]
    ranked = sorted(ledger["groups_eV"].items(), key=lambda item: (-abs(item[1]), item[0]))[:3]
    labels = HE_GROUPS if language == "he" else {}
    contributions = ", ".join(f"{labels.get(key, key.replace('_', ' '))} {value:+.6f} eV"
                              for key, value in ranked)
    cross = ", ".join(f"{key} {value:+.6f} eV" for key, value in ledger["interactions"].items())
    interval = u["paired_interval_nm"]
    shift = f"{p['delta_lambda']:+.2f} nm ({p['delta_E']:+.6f} eV)"
    bounds = f"[{interval[0]:+.2f}, {interval[1]:+.2f}] nm" if interval else None
    direction = u["direction_class"]
    if language == "en":
        pred = f"Predicted WT {p['wt_lambda']:.2f} nm and mutant {p['mut_lambda']:.2f} nm. Shift {shift}, {direction}."
        uncertainty = f" Calibrated shift interval {bounds}." if bounds else " Paired interval unavailable."
        warning = " Outside the sequence-similarity screening threshold." if u["OOD"] else ""
        evidence = ("Sequence chemistry is computed directly. Any geometry terms are sequence predictions. "
                    "The available evidence does not support naming a molecular mechanism.")
        model = f"Largest model contributions {contributions}. Learned residual {ledger['latent_eV']:+.6f} eV."
        if cross:
            model += f" Interaction contributions {cross}."
        return "\n\n".join([pred+uncertainty+warning, model, evidence])
    direction = {"red": "היסט לאדום", "blue": "היסט לכחול", "indeterminate": "כיוון לא מוכרע"}[direction]
    pred = f"תחזית לזן הבר {p['wt_lambda']:.2f} nm ולמוטנט {p['mut_lambda']:.2f} nm. שינוי {shift}, {direction}."
    uncertainty = f" רווח מכויל לשינוי {bounds}." if bounds else " אין רווח מכויל לזוג התחזיות."
    warning = " הרצף מחוץ לסף הדמיון לנתוני האימון." if u["OOD"] else ""
    model = f"התרומות הגדולות במודל: {contributions}. רכיב שיורי נלמד {ledger['latent_eV']:+.6f} eV."
    if cross:
        model += f" תרומות אינטראקציה {cross}."
    evidence = "הכימיה חושבה ישירות מהרצף. רכיבי גאומטריה, אם הופעלו, נחזו מהרצף. אין די ראיות לקביעת מנגנון מולקולרי."
    return "\n\n".join([pred+uncertainty+warning, model, evidence])
