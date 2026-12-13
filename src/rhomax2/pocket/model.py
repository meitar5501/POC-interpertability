"""Train and score a retinal pocket classifier with a frozen sequence encoder."""
from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import BINS, REGIONS, Embeddings, aligner, similarity, splits
from ..core import checksum, dump


class PocketHead(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        if kind not in {"linear", "mlp", "cnn"}:
            raise ValueError(f"Unknown pocket head {kind}")
        self.kind = kind
        self.project = nn.Sequential(nn.Linear(width, 128), nn.LayerNorm(128), nn.GELU(),
                                     nn.Dropout(.2)) if kind != "linear" else nn.Identity()
        out_width = width if kind == "linear" else 128
        if kind == "cnn":
            self.local = nn.Conv1d(128, 64, 5, padding=2)
            self.residue = nn.Conv1d(64, 64, 3, padding=1)
            out_width = 64
        self.pocket = nn.Linear(out_width, 1)
        if kind != "linear":
            self.distance = nn.Linear(out_width, len(BINS) + 1)
            self.region = nn.Linear(out_width, len(REGIONS))

    def forward(self, embeddings, mask):
        x = self.project(embeddings)
        if self.kind == "cnn":
            pad = mask.unsqueeze(1)
            local = F.gelu(self.local(x.transpose(1, 2) * pad)) * pad
            x = (local + F.gelu(self.residue(local))).transpose(1, 2)
        pocket = self.pocket(x).squeeze(-1)
        if self.kind == "linear":
            return pocket, None, None
        return pocket, self.distance(x), self.region(x)


def batch(rows, cache, device):
    embs = [cache.get(row["sequence"]) for row in rows]
    lengths = [len(x) for x in embs]
    embeddings = np.zeros((len(rows), max(lengths), embs[0].shape[1]), np.float32)
    mask = np.arange(max(lengths))[None, :] < np.array(lengths)[:, None]
    d = np.full(mask.shape, np.nan, np.float32)
    regions = np.zeros((*mask.shape, len(REGIONS)), np.float32)
    for i, (row, values) in enumerate(zip(rows, embs)):
        embeddings[i, :len(values)] = values
        if "distance" in row:
            d[i, :len(values)] = np.array(row["distance"], dtype=np.float32)
            for j, region in enumerate(row["regions"]):
                if region is not None:
                    regions[i, j] = region
    return [torch.as_tensor(a, device=device) for a in (embeddings, mask, d, regions)]


def targets(row, cutoff):
    distance = np.asarray(row["distance"], dtype=float)
    return np.isfinite(distance), distance <= cutoff


def scores_report(items, threshold):
    def one(labels, scores):
        predicted = scores >= threshold
        tp = int((predicted & labels).sum())
        fp = int((predicted & ~labels).sum())
        fn = int((~predicted & labels).sum())
        tn = len(labels) - tp - fp - fn
        denom = float(np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))))
        order = np.argsort(-scores, kind="stable")
        ranked = labels[order]
        # Sum gain in recall over tied scores, including template predictions with many ties.
        tie_ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(labels) - 1]
        cum = np.cumsum(ranked)[tie_ends]
        ap = float(np.dot(np.diff(np.r_[0, cum]), cum / (tie_ends + 1)) / max(1, sum(labels)))
        top = {}
        for k in (10, 20):
            n = min(k, len(ranked))
            boundary = scores[order][n-1]
            above = scores > boundary
            tied = scores == boundary
            top[f"precision_at_{k}"] = float((labels[above].sum() + (n - above.sum()) *
                                             labels[tied].mean()) / n)
        return dict(precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
                    f1=2 * tp / max(1, 2 * tp + fp + fn), average_precision=ap,
                    mcc=(tp * tn - fp * fn) / denom if denom else 0.0,
                    brier=float(np.mean((scores-labels)**2)), **top)

    results = [one(labels, scores) for labels, scores in items if labels.size]
    return {key: float(np.mean([row[key] for row in results])) for key in results[0]} if results else {}


def with_targets(rows, predictions, cutoff, omit_lysine=False):
    pairs = []
    for row, pred in zip(rows, predictions, strict=True):
        mask, known = targets(row, cutoff)
        if omit_lysine:
            mask[row["lysine"]-1] = False
        pairs.append((known[mask], pred[mask]))
    return pairs


def template_score(sequence, refs, cutoff, min_identity=.3, min_coverage=.65):
    matcher = aligner()
    scores = []
    for ref in refs:
        trace = matcher.align(ref["sequence"], sequence)[0]
        identity, coverage = similarity(trace)
        if identity >= min_identity and coverage >= min_coverage:
            scores.append((identity * coverage, ref, trace))
    if not scores:
        return np.zeros(len(sequence)), False
    _, ref, trace = max(scores, key=lambda item: item[0])
    ref_pos, res_pos = trace.indices
    valid = (ref_pos >= 0) & (res_pos >= 0)
    _, pocket = targets(ref, cutoff)
    pred = np.zeros(len(sequence))
    pred[res_pos[valid]] = pocket[ref_pos[valid]]
    return pred, True


def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -60, 60)))


def calibration(rows, logits, cutoff):
    pairs = with_targets(rows, logits, cutoff)
    y = torch.tensor(np.concatenate([x[0] for x in pairs]), dtype=torch.float64)
    x = torch.tensor(np.concatenate([x[1] for x in pairs]), dtype=torch.float64)
    weight = torch.tensor(np.concatenate([np.full(len(a), 1 / len(a)) for a, _ in pairs]),
                          dtype=torch.float64)
    params = torch.tensor([0., 0.], dtype=torch.float64, requires_grad=True)
    solver = torch.optim.LBFGS([params], max_iter=40, line_search_fn="strong_wolfe")

    def closure():
        solver.zero_grad()
        loss = F.binary_cross_entropy_with_logits(x * params[0].clamp(-4, 4).exp() + params[1], y,
                                                  weight=weight) + .001 * params.square().sum()
        loss.backward()
        return loss

    solver.step(closure)
    scale = float(params[0].detach().clamp(-4, 4).exp())
    bias = float(params[1].detach())
    calibrated = with_targets(rows, [sigmoid(x * scale + bias) for x in logits], cutoff)
    threshold = max(np.linspace(.05, .95, 19), key=lambda t: scores_report(calibrated, t)["f1"])
    return dict(scale=scale, bias=bias, threshold=float(threshold))


def get_logits(model, rows, cache, device):
    model.eval()
    with torch.inference_mode():
        return [model(*batch([row], cache, device)[:2])[0][0].cpu().numpy() for row in rows]


def train_head(kind, settings, partition, cache, device, cutoff):
    torch.manual_seed(int(settings["seed"]))
    rng = np.random.default_rng(settings["seed"])
    train = partition["train"]
    validation = partition["validation"]
    width = cache.get(train[0]["sequence"]).shape[1]
    model = PocketHead(width, kind).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(settings["learning_rate"]))
    pos = sum((np.asarray([d for d in r["distance"] if d is not None]) <= cutoff).sum() for r in train)
    n = sum(sum(d is not None for d in r["distance"]) for r in train)
    weight = torch.tensor(float(np.clip((n - pos) / max(1, pos), 1, 50)), device=device)
    best_ap, best_state, best_epoch = -1., None, 0
    bins = torch.tensor(BINS, device=device)
    batch_size = int(settings["batch_size"])
    if batch_size < 1 or int(settings["epochs"]) < 1 or int(settings["patience"]) < 1:
        raise ValueError("epochs, patience, and batch_size must be positive")
    for epoch in range(int(settings["epochs"])):
        model.train()
        order = rng.permutation(len(train))
        for start in range(0, len(order), batch_size):
            emb, mask, dist, region = batch([train[i] for i in order[start:start+batch_size]], cache, device)
            p, d, r = model(emb, mask)
            known = torch.isfinite(dist) & mask
            loss = F.binary_cross_entropy_with_logits(p, (dist <= cutoff).float(),
                                                      pos_weight=weight, reduction="none")
            if d is not None:
                loss += .4 * F.cross_entropy(d.transpose(1, 2), torch.bucketize(dist.nan_to_num(), bins, right=True),
                                              reduction="none")
                loss += .4 * F.binary_cross_entropy_with_logits(r, region, reduction="none").mean(-1)
            value = ((loss * known).sum(1) / known.sum(1).clamp_min(1)).mean()
            optimizer.zero_grad()
            value.backward()
            optimizer.step()
        logits = get_logits(model, validation, cache, device)
        ap = scores_report(with_targets(validation, logits, cutoff), .0)["average_precision"]
        if ap > best_ap + 1e-8:
            best_epoch, best_ap = epoch, ap
            best_state = {key: val.detach().cpu().clone() for key, val in model.state_dict().items()}
        elif epoch - best_epoch >= int(settings["patience"]):
            break
    model.load_state_dict(best_state)
    cal = calibration(validation, get_logits(model, validation, cache, device), cutoff)
    return dict(state=best_state, width=width, architecture=kind, calibration=cal, best_epoch=best_epoch+1,
                validation_ap=best_ap)


def save(checkpoint, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            torch.save(checkpoint, stream)
            stream.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def train(settings, encoder, data, label_file, output, cache_dir, held_out=None):
    device = encoder.get("device", "cpu")
    partition = splits(data["records"], settings["seed"], held_out)
    cache = Embeddings(cache_dir, encoder)
    output = Path(output)
    candidates = []
    for kind in settings["architectures"]:
        result = train_head(kind, settings, partition, cache, device, data["contact_angstrom"])
        result.update(schema=1, encoder=encoder, cutoff=data["contact_angstrom"], labels_sha=checksum(label_file),
                      splits={key: [r["id"] for r in values] for key, values in partition.items()},
                      development=[(r["id"], r["sequence"]) for key in ("train", "validation") for r in partition[key]])
        save(result, output / f"{kind}.pt")
        candidates.append(result)
    best = max(candidates, key=lambda row: row["validation_ap"])
    save(best, output / "best_model.pt")
    return candidates


class Predictor:
    def __init__(self, checkpoint, cache_dir, device=None):
        self.checkpoint = torch.load(checkpoint, map_location="cpu", weights_only=True)
        ck = self.checkpoint
        self.device = device or ck["encoder"].get("device", "cpu")
        self.cache = Embeddings(cache_dir, dict(ck["encoder"], device=self.device))
        self.model = PocketHead(ck["width"], ck["architecture"]).to(self.device).eval()
        self.model.load_state_dict(ck["state"])

    def predict(self, sequence, mc_samples=0):
        ck = self.checkpoint
        if mc_samples and not 2 <= mc_samples <= 100:
            raise ValueError("Specify between 2 and 100 dropout draws")
        x, mask = batch([dict(sequence=sequence)], self.cache, self.device)[:2]
        with torch.inference_mode():
            pocket, distance, regions = self.model(x, mask)
        cal = ck["calibration"]
        prob = sigmoid(pocket[0].cpu().numpy() * cal["scale"] + cal["bias"])
        spread = None
        if mc_samples and ck["architecture"] != "linear":
            self.model.train()
            try:
                with torch.inference_mode():
                    draws = [self.model(x, mask)[0][0].cpu().numpy() for _ in range(mc_samples)]
                spread = sigmoid(np.stack(draws) * cal["scale"] + cal["bias"]).std(axis=0, ddof=1).tolist()
            finally:
                self.model.eval()
        return dict(sequence=sequence, probability=prob.tolist(),
                    indices=[int(i+1) for i in np.flatnonzero(prob >= cal["threshold"])],
                    threshold=cal["threshold"], contact_angstrom=ck["cutoff"],
                    dropout_probability_sd=spread,
                    distance_bins=None if distance is None else distance[0].softmax(-1).cpu().tolist(),
                    region_probabilities=None if regions is None else regions[0].sigmoid().cpu().tolist(),
                    region_names=REGIONS, distance_boundaries_angstrom=BINS)


def evaluate(path, data, label_file, cache, device):
    predictor = Predictor(path, cache, device)
    saved = predictor.checkpoint
    if saved["labels_sha"] != checksum(label_file):
        raise ValueError("Checkpoint was trained with a different labels file")
    by_id = {row["id"]: row for row in data["records"]}
    train = [by_id[i] for i in saved["splits"]["train"]]
    test = [by_id[i] for i in saved["splits"]["test"]]
    predictions = [predictor.predict(row["sequence"]) for row in test]
    prob = [np.array(pred["probability"]) for pred in predictions]
    cutoff, threshold = saved["cutoff"], saved["calibration"]["threshold"]
    baseline = [template_score(row["sequence"], train, cutoff) for row in test]
    labels = with_targets(test, prob, cutoff)
    bins = []
    flat_true, flat_scores = (np.concatenate(x) for x in zip(*labels))
    for low in np.arange(10) / 10:
        mask = (flat_scores >= low) & ((flat_scores < low+.1) | ((low >= .9) & (flat_scores <= 1)))
        if mask.any():
            bins.append(dict(low=float(low), n=int(mask.sum()), confidence=float(flat_scores[mask].mean()),
                             observed=float(flat_true[mask].mean())))
    channels = {}
    if predictions[0]["distance_bins"] is not None:
        masks = [targets(row, cutoff)[0] for row in test]
        channels["distance_bin_accuracy"] = float(np.mean([
            (np.asarray(pred["distance_bins"])[mask].argmax(1) == np.searchsorted(
                BINS, np.asarray(row["distance"], dtype=float)[mask], side="right")).mean()
            for row, pred, mask in zip(test, predictions, masks)]))
        channels["regions"] = {
            key: scores_report([
                (np.asarray([r for r in row["regions"] if r is not None], dtype=bool)[:, i],
                 np.asarray(pred["region_probabilities"])[mask, i])
                for row, pred, mask in zip(test, predictions, masks)], .5)
            for i, key in enumerate(REGIONS)
        }
    return dict(architecture=saved["architecture"], test_ids=saved["splits"]["test"],
                test_groups=len({r["group"] for r in test}), metrics=scores_report(labels, threshold),
                without_linking_lysine=scores_report(with_targets(test, prob, cutoff, True), threshold),
                alignment=scores_report(with_targets(test, [p for p, _ in baseline], cutoff), .5),
                alignment_coverage=float(np.mean([covered for _, covered in baseline])),
                calibration_bins=bins, auxiliary=channels,
                by_family={family: scores_report([p for row, p in zip(test, labels) if row["family"] == family],
                                                 threshold) for family in sorted({r["family"] for r in test})})


def benchmark(settings, encoder, data, label_file, output, cache, device):
    root = Path(output)
    result = {"folds": {}, "unavailable": {}}
    for i, family in enumerate(sorted({r["family"] for r in data["records"]})):
        try:
            splits(data["records"], settings["seed"], family)
        except ValueError as error:
            result["unavailable"][family] = str(error)
            continue
        print(f"Holding out {family}", flush=True)
        folder = root / f"fold-{i+1}"
        choices = train(settings, encoder, data, label_file, folder, cache, family)
        result["folds"][family] = {
            row["architecture"]: evaluate(folder / f"{row['architecture']}.pt", data, label_file, cache, device)
            for row in choices
        }
        dump(root / "metrics.json", result)
    if not result["folds"]:
        dump(root / "metrics.json", result)
        raise ValueError("No family fold has enough independent groups")
    result["mean"] = {
        kind: {metric: float(np.mean([fold[kind]["metrics"][metric] for fold in result["folds"].values()]))
               for metric in next(iter(result["folds"].values()))[kind]["metrics"]}
        for kind in settings["architectures"]
    }
    dump(root / "metrics.json", result)
    return {key: value for key, value in result.items() if key != "folds"}
