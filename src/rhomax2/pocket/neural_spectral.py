"""Nonlinear energy regression and integrated gradients on named features."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..core import reciprocal
from ..data import verified_pairs
from ..models import group_weights

HIDDEN = (64, 32, 16)
DROPOUT = .1
ENERGY_SCALE = .25
IG_TOLERANCE = 1e-8


def normalize(values, center, scale):
    values = np.where(np.isfinite(values), values, center)
    return torch.as_tensor((values - center) / scale)


def energy(raw, offset):
    return F.softplus(offset + ENERGY_SCALE * raw.squeeze(-1)) + 1e-6


class RegionAttention(nn.Module):
    """One self-attention block over projections of the features in each region."""

    def __init__(self, region_columns, width=24, heads=3):
        super().__init__()
        self.region_columns = region_columns
        self.tokenizers = nn.ModuleList(nn.Linear(len(columns), width) for columns in region_columns)
        self.attention_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=DROPOUT, batch_first=True)
        self.ff_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                          nn.Dropout(DROPOUT), nn.Linear(2 * width, width))
        self.dropout = nn.Dropout(DROPOUT)
        self.output_norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, 1)

    def forward(self, values):
        tokens = torch.stack([projection(values[..., columns])
                              for columns, projection in zip(self.region_columns, self.tokenizers, strict=True)],
                             dim=-2)
        hidden = self.attention_norm(tokens)
        mixed, _ = self.attention(hidden, hidden, hidden, need_weights=False)
        tokens = tokens + self.dropout(mixed)
        tokens = tokens + self.dropout(self.feed_forward(self.ff_norm(tokens)))
        return self.readout(self.output_norm(tokens.mean(dim=-2)))


def fit_neural_head(train_x, train, val_x, validation, registry, *, epochs=250, seed=17, kind="mlp"):
    weights = group_weights(train)
    observed_weights = np.isfinite(train_x) * weights[:, None]
    total = observed_weights.sum(axis=0)
    center = np.divide((np.where(np.isfinite(train_x), train_x, 0) * observed_weights).sum(axis=0),
                       total, out=np.zeros(train_x.shape[1]), where=total > 0)
    centered = np.where(np.isfinite(train_x), train_x - center, 0)
    variance = np.divide((centered**2 * observed_weights).sum(axis=0), total,
                         out=np.zeros_like(center), where=total > 0)
    # Suppress inputs with no training variation and limit amplification of rare features.
    width = np.array([item["upper"] - item["lower"] for item in registry])
    active = variance > 1e-16
    scale = np.maximum(np.sqrt(variance), np.maximum(.02 * width, 1e-8))
    reference = max(1e-6, float(np.average([r["energy_eV"] for r in train], weights=weights)) - 1e-6)
    offset = reference + math.log(-math.expm1(-reference))

    def batch(values, rows):
        left, right = np.asarray(list(verified_pairs(rows)), dtype=int).reshape(-1, 2).T
        x = normalize(values, center, scale).float() * torch.as_tensor(active)
        y = torch.tensor([r["energy_eV"] for r in rows], dtype=torch.float32)
        w = group_weights(rows)
        return x, y, torch.tensor(w / w.sum(), dtype=torch.float32), left, right

    def loss(network, data):
        x, y, w, left, right = data
        residual = (energy(network(x), offset) - y) / ENERGY_SCALE
        absolute = (residual.square() * w).sum()
        if len(left):
            return absolute + (residual[right] - residual[left]).square().mean()
        return absolute

    training = batch(train_x, train)
    checking = batch(val_x, validation) if validation else None
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if kind == "mlp":
            layers = []
            sizes = (train_x.shape[1], *HIDDEN)
            for inputs, outputs in zip(sizes, sizes[1:]):
                layers.extend((nn.Linear(inputs, outputs), nn.GELU(), nn.Dropout(DROPOUT)))
            readout = nn.Linear(HIDDEN[-1], 1)
            network = nn.Sequential(*layers, readout)
        elif kind == "attention":
            columns_by_region = {}
            for column, item in enumerate(registry):
                columns_by_region.setdefault(item["region"], []).append(column)
            attention_config = dict(region_columns=list(columns_by_region.values()), width=24, heads=3)
            network = RegionAttention(**attention_config)
            readout = network.readout
        else:
            raise ValueError(f"Unknown spectral architecture {kind!r}")
        network.float()
        nn.init.zeros_(readout.weight)
        nn.init.zeros_(readout.bias)
        optimizer = torch.optim.AdamW(network.parameters(), lr=.002, weight_decay=.02)
        best = math.inf
        best_epoch, best_state = 0, None
        for epoch in range(1, epochs + 1):
            network.train()
            optimizer.zero_grad()
            objective = loss(network, training)
            if not torch.isfinite(objective):
                raise ValueError("Nonfinite neural spectral training loss")
            objective.backward()
            optimizer.step()
            if checking is None and epoch != epochs:
                continue
            network.eval()
            with torch.no_grad():
                score = float(loss(network, checking if checking is not None else training))
            if score < best - 1e-6:
                best, best_epoch = score, epoch
                best_state = {key: tensor.clone() for key, tensor in network.state_dict().items()}
            if checking is not None and epoch - best_epoch >= 25:
                break
    if best_state is None:
        raise ValueError("Neural spectral fitting failed to produce a finite checkpoint")
    head = dict(kind=kind, center=center.tolist(), scale=scale.tolist(), active=active.tolist(), offset=offset,
                training=dict(seed=seed, best_epoch=best_epoch, epochs_run=epoch,
                              parameters=sum(p.numel() for p in network.parameters()),
                              validation_rows=len(validation), validation_groups=len({r["group_id"] for r in validation})))
    if kind == "attention":
        head["attention"] = attention_config
        head["state"] = {key: tensor.tolist() for key, tensor in best_state.items()}
    else:
        head["layers"] = [dict(weight=best_state[f"{i}.weight"].tolist(), bias=best_state[f"{i}.bias"].tolist())
                          for i, layer in enumerate(network) if isinstance(layer, nn.Linear)]
    return head


@lru_cache(maxsize=6)
def quadrature(steps):
    nodes, weights = np.polynomial.legendre.leggauss(steps)
    return torch.from_numpy((nodes + 1) / 2), torch.from_numpy(weights / 2)


class NeuralSpectrum:
    def __init__(self, head):
        self.center = np.asarray(head["center"], dtype=float)
        self.scale = np.asarray(head["scale"], dtype=float)
        self.active = torch.tensor(head["active"], dtype=torch.bool)
        self.offset = head["offset"]
        if head.get("kind") == "attention":
            with torch.random.fork_rng(devices=[]):
                network = RegionAttention(**head["attention"]).double()
            network.load_state_dict({key: torch.tensor(values, dtype=torch.float64)
                                     for key, values in head["state"].items()})
            self.network = network.eval().requires_grad_(False)
        else:
            self.layers = [(torch.tensor(layer["weight"], dtype=torch.float64),
                            torch.tensor(layer["bias"], dtype=torch.float64)) for layer in head["layers"]]
            self.network = None

    def inputs(self, values):
        return normalize(values, self.center, self.scale) * self.active

    def forward(self, x):
        if self.network is not None:
            # MultiheadAttention with batch_first expects explicit batch dimensions.
            raw = self.network(x.unsqueeze(0))[0] if x.ndim == 1 else self.network(x)
            return energy(raw, self.offset)
        for weight, bias in self.layers[:-1]:
            x = F.gelu(F.linear(x, weight, bias))
        return energy(F.linear(x, *self.layers[-1]), self.offset)

    def predict(self, values):
        with torch.no_grad():
            return self.forward(self.inputs(values)).numpy()

    def attribute(self, before, after):
        with torch.enable_grad():
            start, end = self.inputs(before), self.inputs(after)
            difference = end - start
            with torch.no_grad():
                delta = float(self.forward(end) - self.forward(start))
            if not torch.any(difference):
                return np.zeros(len(self.center)), 0.0
            for steps in (16, 32, 64, 128, 256):
                nodes, weights = quadrature(steps)
                path = (start + nodes[:, None] * difference).requires_grad_()
                gradient, = torch.autograd.grad(self.forward(path).sum(), path)
                attribution = difference * (weights @ gradient)
                residual = delta - float(attribution.sum())
                if abs(residual) <= IG_TOLERANCE:
                    break
        return attribution.detach().numpy(), residual

    def terms(self, values, registry):
        intercept = float(self.predict(self.center))
        prediction = float(self.predict(values))
        attribution, residual = self.attribute(self.center, values)
        groups = {}
        for item, contribution in zip(registry, attribution, strict=True):
            group = item["group"]
            groups[group] = groups.get(group, 0.) + float(contribution)
        return dict(energy_eV=prediction, lambda_max_nm=reciprocal(prediction), intercept_eV=intercept,
                    groups_eV=groups, interactions_eV={}, latent_eV=0., features_eV=attribution.tolist(),
                    attribution_method="integrated_gradients", attribution_residual_eV=residual)
