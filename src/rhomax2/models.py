"""Frozen encoders, a structure-label student and an energy-space bottleneck."""
from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache

import numpy as np

from .concepts import GEOMETRY, summarize
from .core import AA, TOL, canonical, reciprocal


class Encoder:
    def __init__(self, cfg):
        self.kind = cfg.get("encoder", "esm2")
        if self.kind == "toy":
            return
        if self.kind != "esm2":
            raise ValueError(f"Unknown encoder {self.kind}")
        revision = cfg.get("revision", "")
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("ESM-2 requires revision set to its immutable 40-character model commit")
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = cfg.get("device", "cpu")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("Requested CUDA is unavailable")
        kwargs = dict(revision=revision, local_files_only=cfg.get("local_files_only", True),
                      trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(cfg["checkpoint"], **kwargs)
        self.model = AutoModel.from_pretrained(cfg["checkpoint"], **kwargs).to(self.device).eval()
        if self.model.config.model_type != "esm":
            raise ValueError("Expected an ESM checkpoint")
        self.model.requires_grad_(False)
        self.layer = cfg.get("layer")
        if self.layer is not None and not 0 <= self.layer <= self.model.config.num_hidden_layers:
            raise ValueError("ESM layer is outside the model's range")
        self.window = min(int(cfg.get("window", 1022)), self.model.config.max_position_embeddings-2)
        self.overlap = int(cfg.get("overlap", 128))
        if not 0 <= self.overlap < self.window:
            raise ValueError("Require 0 <= ESM overlap < window")

    @lru_cache(maxsize=64)
    def encode(self, sequence):
        if self.kind == "toy":
            states = np.eye(len(AA))[[AA.index(aa) for aa in sequence]]
            left = np.vstack((states[:1], states[:-1]))
            right = np.vstack((states[1:], states[-1:]))
            return np.column_stack((states, (left+right)/2, np.linspace(0, 1, len(sequence))))
        count = np.zeros(len(sequence))
        states = np.zeros((len(sequence), self.model.config.hidden_size))
        stride = self.window - self.overlap
        for start in range(0, len(sequence), stride):
            fragment = sequence[start:start+self.window]
            tokens = self.tokenizer(" ".join(fragment), return_tensors="pt").to(self.device)
            if tokens["input_ids"].shape[-1] != len(fragment) + 2:
                raise ValueError("ESM tokenization failed to map every residue")
            with self.torch.inference_mode():
                output = self.model(**tokens, output_hidden_states=self.layer is not None)
                hidden = output.last_hidden_state if self.layer is None else output.hidden_states[self.layer]
                values = hidden[0, 1:-1].cpu().float().numpy()
            states[start:start+len(fragment)] += values
            count[start:start+len(fragment)] += 1
            if start+len(fragment) == len(sequence):
                break
        return states / count[:, None]


def ridge(x, y, weights, penalty, pairs=(), pair_weight=0.0):
    if len(x) == 0 or penalty <= 0:
        raise ValueError("Ridge requires observations and a positive penalty")
    avg = np.average(x, axis=0, weights=weights)
    offset = float(np.average(y, weights=weights))
    root = np.sqrt(np.asarray(weights) / np.sum(weights))
    design = (x-avg) * root[:, None]
    target = (y-offset) * root
    if pairs and pair_weight:
        left, right = np.asarray(pairs).T
        scale = np.sqrt(pair_weight / len(pairs))
        design = np.vstack((design, (x[right]-x[left])*scale))
        target = np.r_[target, (y[right]-y[left])*scale]
    coefficients = np.linalg.solve(design.T @ design + penalty*np.eye(x.shape[1]), design.T @ target)
    return float(offset - avg @ coefficients), coefficients


def fit_student(sequences, residues, encoder, penalty):
    # Each protein has equal total weight before masking; confidence weights
    # within it remain proportional to the teacher's confidence.
    models = {}
    for concept in GEOMETRY:
        states, targets, weights = [], [], []
        for pid, sequence in sequences.items():
            selected = [r for r in residues.get(pid, ()) if r[concept] is not None and r["confidence"] > 0]
            if not selected:
                continue
            states.extend(encoder.encode(sequence)[[r["position"]-1 for r in selected]])
            targets.extend(r[concept] for r in selected)
            weights.extend(r["confidence"]/len(sequence) for r in selected)
        if states:
            offset, coefs = ridge(np.asarray(states), np.asarray(targets), weights, penalty)
            models[concept] = dict(offset=offset, coefficients=coefs.tolist())
    return models


def concept_values(sequence, entries, student, encoder):
    geometry = {}
    if student:
        states = encoder.encode(sequence)
        for ident, model in student.items():
            geometry[ident] = np.clip(model["offset"] + states @ model["coefficients"], 0, 1)
    return summarize(sequence, geometry, entries)


def group_weights(rows):
    counts = defaultdict(int)
    for row in rows:
        counts[row["group_id"]] += 1
    return np.array([1/counts[row["group_id"]] for row in rows])


def design(values, center, interactions):
    centered = np.asarray(values)-center
    if not interactions:
        return centered
    extras = np.stack([centered[..., a]*centered[..., b] for a, b in interactions], axis=-1)
    return np.concatenate([centered, extras], axis=-1)


def fit_head(values, target, rows, entries, penalty, pairs, pair_weight, interactions):
    weights = group_weights(rows)
    center = np.average(values, axis=0, weights=weights)
    matrix = design(values, center, interactions)
    intercept, coefficients = ridge(matrix, target, weights, penalty, pairs, pair_weight)
    # Bound the worst-case energy over the entire registry range, including
    # interventions that zero a term. Keep decomposition linear in eV.
    bounds = [(item["lower"]-c, item["upper"]-c) for item, c in zip(entries, center)]
    for a, b in interactions:
        products = [u*v for u in bounds[a] for v in bounds[b]]
        bounds.append((min(products), max(products)))
    floor = sum(min(0, low*w, high*w) for (low, high), w in zip(bounds, coefficients))
    if intercept <= 0:
        raise ValueError("Nonpositive intercept; try a more strongly regularized additive head")
    if floor < -.95 * intercept:
        coefficients *= -.95 * intercept / floor
    return dict(center=center.tolist(), intercept=intercept, coefficients=coefficients.tolist())


def terms(values, entries, interactions, head, disable=()):
    center = np.array(head["center"])
    raw = np.nan_to_num(values, nan=0.0)
    raw = np.where(np.isfinite(values), raw, center)
    for i, item in enumerate(entries):
        if item["group"] in disable:
            raw[i] = center[i]
    vector = design(raw, center, interactions) * head["coefficients"]
    by_group = defaultdict(float)
    for item, value in zip(entries, vector):
        by_group[item["group"]] += float(value)
    cross = {f"{entries[a]['concept_id']} * {entries[b]['concept_id']}": float(value)
             for (a, b), value in zip(interactions, vector[len(entries):])}
    intercept = head["intercept"]
    energy = intercept + sum(by_group.values()) + sum(cross.values())
    if not np.isclose(intercept + vector.sum(), energy, rtol=0, atol=TOL):
        raise ValueError("Energy contributions do not close")
    return dict(energy_eV=energy, lambda_max_nm=reciprocal(energy), intercept_eV=intercept,
                groups_eV=dict(by_group), interactions_eV=cross, latent_eV=0.0,
                features_eV=vector[:len(entries)].tolist())


class Predictor:
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.encoder = Encoder(checkpoint["encoder"])
        self.entries = checkpoint["registry"]
        self.interactions = checkpoint["interactions"]

    def features(self, sequence):
        return concept_values(canonical(sequence), self.entries, self.checkpoint["student"], self.encoder)

    def predict(self, sequence, disable=()):
        result = self.evaluate_features(self.features(sequence), disable)
        return result

    def evaluate_features(self, values, disable=()):
        head = self.checkpoint["head"]
        result = terms(values, self.entries, self.interactions, head, disable)
        result["concepts"] = [dict(item, value=float(v) if np.isfinite(v) else None,
                                   mask=bool(np.isfinite(v)),
                                   uncertainty=None if item["evidence_category"] != "exact_from_sequence" else 0.0)
                              for item, v in zip(self.entries, values)]
        return result

    def ensemble(self, values):
        return [terms(values, self.entries, self.interactions, head)["lambda_max_nm"]
                for head in self.checkpoint["ensemble"]]
