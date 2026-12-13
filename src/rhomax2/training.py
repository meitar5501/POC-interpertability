"""Grouped baseline fitting, cross-fitted concepts, uncertainty and evaluation."""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .core import SCHEMA, checksum, config, dump, load, read_table, reciprocal
from .data import verified_pairs
from .models import Encoder, Predictor, concept_values, fit_head, fit_student, group_weights, ridge
from .preprocessing import validate_ready


def dataset(root):
    root = Path(root)
    manifest = validate_ready(root)
    fmt = manifest["table_format"]
    split = {r["protein_id"]: r for r in read_table(root, "splits", fmt)}
    rows = [dict(row, group_id=split[row["protein_id"]]["group_id"], split=split[row["protein_id"]]["split"])
            for row in read_table(root, "measurements", fmt)]
    labels = defaultdict(list)
    for row in read_table(root, "residue_concepts", fmt):
        labels[row["protein_id"]].append(row)
    return manifest, rows, labels


def student_bundle(manifest, rows, labels, encoder, cfg):
    train = {r["protein_id"]: r["sequence"] for r in rows if r["split"] == "train"}
    groups = {r["protein_id"]: r["group_id"] for r in rows if r["split"] == "train"}
    penalty = float(cfg.get("student_ridge", 1.0))
    active = fit_student(train, labels, encoder, penalty)
    crossfit = {}
    for group in sorted(set(groups.values())):
        held = {pid: seq for pid, seq in train.items() if groups[pid] == group}
        if active:
            pool = {pid: seq for pid, seq in train.items() if groups[pid] != group}
            predictor = fit_student(pool, labels, encoder, penalty)
            crossfit.update({pid: concept_values(seq, manifest["concept_registry"], predictor, encoder)
                             for pid, seq in held.items()})
    return active, crossfit


def fit_student_command(data, cfg_path, output):
    cfg = config(cfg_path)
    manifest, rows, labels = dataset(data)
    require_allowed(manifest, cfg)
    student, _ = student_bundle(manifest, rows, labels, Encoder(cfg), cfg)
    bundle = dict(student=student, config=cfg, data_signature=manifest["signature"], schema_version=SCHEMA)
    dump(output, bundle)
    return bundle


def require_allowed(manifest, cfg):
    if cfg.get("encoder") == "toy" and not manifest["synthetic"]:
        raise ValueError("Toy encoder requires a synthetic dataset")
    if float(cfg.get("pair_weight", 1)) < 0:
        raise ValueError("pair_weight must be nonnegative")
    if not 0 < float(cfg.get("alpha", .1)) < 1:
        raise ValueError("alpha must be in (0, 1)")


def select_interactions(cfg, entries):
    ids = {entry["concept_id"]: i for i, entry in enumerate(entries)}
    declared = cfg.get("interactions", [])
    if len(declared) > 3:
        raise ValueError("Declare at most three interactions")
    pairs = []
    for left, right in declared:
        pair = tuple(sorted((ids[left], ids[right])))
        if left == right or pair in pairs:
            raise ValueError("Interactions must be unique pairs of distinct concepts")
        pairs.append(pair)
    return pairs


def calibrate(errors, alpha):
    scores = np.sort(list(errors.values()))
    k = math.ceil((len(scores)+1)*(1-alpha))
    return float(scores[k-1]) if k <= len(scores) else None


def fit(data, cfg_path, output, *, student_path=None):
    cfg = config(cfg_path)
    manifest, all_rows, labels = dataset(data)
    require_allowed(manifest, cfg)
    train = [r for r in all_rows if r["split"] == "train"]
    validation = [r for r in all_rows if r["split"] == "validation"]
    encoder = Encoder(cfg)
    student, crossfit = student_bundle(manifest, all_rows, labels, encoder, cfg)
    if student_path:
        previous = load(student_path)
        if (previous["data_signature"] != manifest["signature"] or previous["config"] != cfg
                or previous["student"] != student):
            raise ValueError("Concept checkpoint does not match the reproducible train-only student")
        student = previous["student"]
    entries = []
    columns = []
    for i, entry in enumerate(manifest["concept_registry"]):
        exact = entry["evidence_category"] == "exact_from_sequence"
        crossfit_complete = crossfit and all(np.isfinite(v[i]) for v in crossfit.values())
        if exact or crossfit_complete:
            entries.append(entry)
            columns.append(i)
    matrix = np.vstack([
        (crossfit[r["protein_id"]][columns] if r["protein_id"] in crossfit else
         concept_values(r["sequence"], entries, student, encoder)) for r in train
    ])
    y = np.asarray([r["energy_eV"] for r in train])
    interactions = select_interactions(cfg, entries)
    penalty = float(cfg.get("ridge", .1))
    pair_weight = float(cfg.get("pair_weight", 1))
    head = fit_head(matrix, y, train, entries, penalty, list(verified_pairs(train)), pair_weight, interactions)
    rng = np.random.default_rng(cfg.get("seed", 0))
    by_group = defaultdict(list)
    for i, row in enumerate(train):
        by_group[row["group_id"]].append(i)
    group_ids = sorted(by_group)
    members = []
    for _ in range(int(cfg.get("ensemble", 0))):
        indices, sampled, member_pairs = [], [], []
        for draw, key in enumerate(rng.choice(group_ids, size=len(group_ids), replace=True)):
            block = [dict(train[i], group_id=f"{key}:{draw}") for i in by_group[key]]
            member_pairs.extend((a+len(indices), b+len(indices)) for a, b in verified_pairs(block))
            indices.extend(by_group[key])
            sampled.extend(block)
        members.append(fit_head(matrix[indices], y[indices], sampled, entries, penalty,
                                member_pairs, pair_weight, interactions))
    weights = group_weights(train)
    mean = float(np.average(y, weights=weights))
    order = np.argsort(y)
    median = float(y[order[np.searchsorted(np.cumsum(weights[order]), weights.sum()/2)]])
    chemistry = [i for i, e in enumerate(entries) if e["evidence_category"] == "exact_from_sequence"]
    offset, coefs = ridge(matrix[:, chemistry], y, weights, penalty)
    unrestricted = np.vstack([encoder.encode(r["sequence"]).mean(axis=0) for r in train])
    direct_offset, direct_coefs = ridge(unrestricted, y, weights, penalty)
    family_means = {}
    for family in sorted({r["cluster_id"] for r in train if r["cluster_id"]}):
        mask = np.array([r["cluster_id"] == family for r in train])
        family_means[family] = float(np.average(y[mask], weights=weights[mask]))
    checkpoint = dict(
        schema_version=SCHEMA, encoder=cfg, head=head, ensemble=members, registry=entries,
        interactions=interactions, student=student, synthetic=manifest["synthetic"],
        data_signature=manifest["signature"], training_rows=len(train), training_groups=len(group_ids),
        train_sequences=sorted({r["sequence"] for r in train}), base_mean=mean,
        baselines=dict(mean=mean, median=median, family_means=family_means,
                       chemistry=dict(offset=offset, coefficients=coefs.tolist()),
                       direct=dict(offset=direct_offset, coefficients=direct_coefs.tolist())),
    )
    predictor = Predictor(checkpoint)
    predictor.encoder = encoder
    preds = [predictor.predict(r["sequence"]) for r in validation]
    errors = defaultdict(float)
    for row, pred in zip(validation, preds):
        g = row["group_id"]
        errors[g] = max(errors[g], abs(row["lambda_max_nm"]-pred["lambda_max_nm"]))
    pair_errors = defaultdict(float)
    for a, b in verified_pairs(validation):
        g = validation[a]["group_id"]
        observed = validation[b]["lambda_max_nm"] - validation[a]["lambda_max_nm"]
        predicted = preds[b]["lambda_max_nm"] - preds[a]["lambda_max_nm"]
        pair_errors[g] = max(pair_errors[g], abs(observed-predicted))
    alpha = float(cfg.get("alpha", .1))
    checkpoint["calibration"] = dict(alpha=alpha, absolute_groups=len(errors), pair_groups=len(pair_errors),
                                     radius_nm=calibrate(errors, alpha),
                                     paired_radius_nm=calibrate(pair_errors, alpha))
    dump(output, checkpoint)
    run_manifest = dict(data_signature=manifest["signature"], config=cfg, config_checksum=checksum(cfg_path),
                        checkpoint=Path(output).name, checkpoint_checksum=checksum(output),
                        solver="one closed-form ridge fit per model", training_groups=len(group_ids),
                        student_concepts=sorted(student), calibration=checkpoint["calibration"])
    dump(Path(output).with_suffix(".run.json"), run_manifest)
    return checkpoint


def metrics(observed, predicted, rows, seed, repeats):
    if not len(observed):
        return None
    error = predicted-observed
    groups = sorted({r["group_id"] for r in rows})
    group_errors = np.array([np.mean(np.abs(error[[r["group_id"] == g for r in rows]])) for g in groups])
    rng = np.random.default_rng(seed)
    boot = (rng.choice(group_errors, size=(repeats, len(groups)), replace=True).mean(axis=1)
            if len(groups) > 1 and repeats else [])
    return dict(n=len(error), groups=len(groups), bias=float(np.mean(error)),
                mae=float(np.mean(np.abs(error))), median_ae=float(np.median(np.abs(error))),
                rmse=float(np.sqrt(np.mean(error**2))), group_mae=float(np.mean(group_errors)),
                bootstrap_group_mae_ci=np.quantile(boot, [.025, .975]).tolist() if len(boot) else None)


def evaluate(data, checkpoint, split, repeats=300, audit=False):
    manifest, rows, _ = dataset(data)
    if manifest["signature"] != checkpoint["data_signature"]:
        raise ValueError("Evaluation requires the checkpoint's original READY split package")
    selected = [r for r in rows if r["split"] == split]
    predictor = Predictor(checkpoint)
    columns = [i for i, e in enumerate(predictor.entries) if e["evidence_category"] == "exact_from_sequence"]
    values = [predictor.features(r["sequence"]) for r in selected]
    predicted = [predictor.evaluate_features(v) for v in values]
    base = checkpoint["baselines"]
    energy = np.array([r["energy_eV"] for r in selected])
    wavelength = np.array([r["lambda_max_nm"] for r in selected])
    estimates = dict(
        known=[p["energy_eV"] for p in predicted],
        mean=[base["mean"]] * len(selected), median=[base["median"]] * len(selected),
        family=[base["family_means"].get(r["cluster_id"], base["mean"]) for r in selected],
        chemistry=[base["chemistry"]["offset"] + v[columns] @ base["chemistry"]["coefficients"] for v in values],
        direct=[base["direct"]["offset"] + predictor.encoder.encode(r["sequence"]).mean(axis=0) @
                base["direct"]["coefficients"] for r in selected],
    )
    estimates = {key: np.maximum(1e-6, arr) for key, arr in estimates.items()}
    seed = checkpoint["encoder"].get("seed", 0)
    absolute = {key: dict(eV=metrics(energy, arr, selected, seed, repeats),
                          nm=metrics(wavelength, np.array([reciprocal(v) for v in arr]), selected, seed, repeats))
                for key, arr in estimates.items()}
    pairs = list(verified_pairs(selected))
    contrasted = {}
    for key, arr in estimates.items():
        pair_rows = [selected[a] for a, _ in pairs]
        model_nm = np.array([reciprocal(v) for v in arr])
        e_observed = np.array([energy[b]-energy[a] for a, b in pairs])
        e_predicted = np.array([arr[b]-arr[a] for a, b in pairs])
        nm_observed = np.array([wavelength[b]-wavelength[a] for a, b in pairs])
        nm_predicted = np.array([model_nm[b]-model_nm[a] for a, b in pairs])
        cutoff = checkpoint["calibration"]["paired_radius_nm"] if key == "known" else None
        determinate = np.abs(nm_predicted) > cutoff if cutoff is not None else np.zeros(len(pairs), bool)
        contrasted[key] = dict(eV=metrics(e_observed, e_predicted, pair_rows, seed, repeats),
                               nm=metrics(nm_observed, nm_predicted, pair_rows, seed, repeats),
                               direction_accuracy=float(np.mean(np.sign(nm_observed[determinate]) ==
                                                                  np.sign(nm_predicted[determinate])))
                               if determinate.any() else None,
                               direction_coverage=float(np.mean(determinate)) if pairs else None)
    report = dict(split=split, synthetic=checkpoint["synthetic"], absolute=absolute,
                  matched_pairs=len(pairs), mutation=contrasted,
                  calibration=checkpoint["calibration"], group_count=len({r["group_id"] for r in selected}))
    if audit:
        report.update(audit_features(data, selected, values, predicted, predictor, pairs))
    return report


def audit_features(data, selected, values, predicted, predictor, pairs):
    root = Path(data)
    manifest = validate_ready(root)
    teacher = {row["protein_id"]: row for row in read_table(
        root, "global_concepts", manifest["table_format"])}
    registry = {entry["concept_id"]: i for i, entry in enumerate(manifest["concept_registry"])}
    truth = np.array([[teacher[row["protein_id"]]["values"][registry[e["concept_id"]]] for e in predictor.entries]
                      for row in selected], dtype=float)
    pred = np.asarray(values)
    checks = {}
    for i, entry in enumerate(predictor.entries):
        valid = np.isfinite(truth[:, i]) & np.isfinite(pred[:, i])
        paired = [(a, b) for a, b in pairs if valid[a] and valid[b]]
        delta = [((pred[b, i]-pred[a, i])-(truth[b, i]-truth[a, i])) for a, b in paired]
        checks[entry["concept_id"]] = dict(
            n=int(valid.sum()), absolute_mae=float(np.mean(np.abs(pred[valid, i]-truth[valid, i])))
            if valid.any() else None, delta_n=len(delta),
            delta_mae=float(np.mean(np.abs(delta))) if delta else None,
        )
    replacement = []
    coarsening = []
    randomization = []
    closure = []
    rng = np.random.default_rng(predictor.checkpoint["encoder"].get("seed", 0))
    random_head = dict(predictor.checkpoint["head"])
    random_head["coefficients"] = (np.asarray(random_head["coefficients"]) *
                                   rng.choice([-1, 1], size=len(random_head["coefficients"]))).tolist()
    # Sign perturbation is compared in component space, where the positivity
    # constraint of a trained model is irrelevant.
    for vec, ref, result in zip(pred, truth, predicted):
        known = result["energy_eV"]
        closure.append(abs(known - result["intercept_eV"] - sum(result["groups_eV"].values()) -
                           sum(result["interactions_eV"].values()) - result["latent_eV"]))
        structural = np.array([e["evidence_category"] == "predicted_from_sequence" for e in predictor.entries])
        if (structural & np.isfinite(ref)).any():
            patched = np.where(structural & np.isfinite(ref), ref, vec)
            replacement.append(predictor.evaluate_features(patched)["energy_eV"]-known)
        rounded = np.where(structural, np.round(vec, 1), vec)
        coarsening.append(predictor.evaluate_features(rounded)["energy_eV"]-known)
        factor = np.sign(random_head["coefficients"][:len(vec)] *
                         np.array(predictor.checkpoint["head"]["coefficients"][:len(vec)]))
        randomization.append(float(np.sum(np.abs((1-factor)*np.array(result["features_eV"])))))
    return dict(concept_validation=checks, audits=dict(
        closure_max_eV=max(closure, default=None), replacement_energy_delta_eV=replacement,
        precision_rounding_energy_delta_eV=coarsening, weight_sign_randomization_l1_eV=randomization,
        teacher_access="transductive labels present" if manifest["config"].get("structures", {}).get("transductive")
        else "inductive; held-out teacher labels unavailable in this package",
        mechanism_gate="blocked pending independent concept deltas and stability validation"))
