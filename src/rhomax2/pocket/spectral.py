"""Fit spectral heads and compare families of sequence and pocket features."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .chemistry import CHARGE_PROTONATION, HYDROGEN_WATER, reference_charge_values, region_proxies
from .context import CONTEXT_GROUPS, identity_fields, region_context
from .data import BINS, REGIONS, aligner, similarity
from ..concepts import EXACT, exact_values
from ..core import HC, checksum, dump, substitute
from ..data import verified_pairs
from ..models import fit_head, group_weights, terms
from ..training import dataset, metrics

POCKET_CHEMISTRY = {"hydropathy", "polar", "aromatic", "acidic", "basic",
                    "volume", "donor_capacity", "acceptor_capacity", "titratable"}
SHELL_CHEMISTRY = ("hydropathy", "polar", "acidic", "basic", "volume")
HOTSPOT_CHEMISTRY = ("acidic", "polar", "aromatic")
DISTANCE_SHELLS = {"distance_lt_6": (None, 6.0), "distance_6_to_8": (6.0, 8.0)}
OUTER_SHELL = "distance_8_to_12"
SHELL_BOUNDS = {**DISTANCE_SHELLS, OUTER_SHELL: (8.0, 12.0)}
BASE_POCKET_MODEL = "global_and_pocket"
DISTANCE_MODEL = "global_pocket_distance"
HOTSPOT_MODEL = "global_pocket_hotspots"
COMBINED_MODEL = "global_pocket_distance_hotspots"
HYDROGEN_WATER_MODEL = "pocket_plus_hydrogen_hydration"
CHARGE_MODEL = "pocket_plus_charge_protonation"
ALL_PROXIES_MODEL = "pocket_plus_sequence_chemistry"
OUTER_SHELL_MODEL = "pocket_plus_outer_shell"
CONTEXT_MODELS = {
    "pocket_plus_volume_distribution": "packing",
    "pocket_plus_residue_identity": "identity",
    "pocket_plus_sequence_neighbors": "sequence_neighbors",
}
ALL_CONTEXT_MODEL = "pocket_plus_sequence_context"
MLP_MODEL = "pocket_plus_sequence_context_mlp"
ATTENTION_MODEL = "pocket_plus_sequence_context_attention"
NEURAL_MODELS = {"mlp": MLP_MODEL, "attention": ATTENTION_MODEL}
PROXY_GROUPS = {"hydrogen_hydration": HYDROGEN_WATER, "charge_protonation": CHARGE_PROTONATION}


def entries(regions, *, shells=False, hotspots=False, proxy_groups=(), outer_shell=False, context_groups=()):
    records = []
    for location in ("whole", "center", *regions):
        for name, (group, unit, lower, upper) in EXACT.items():
            if location in regions and name not in POCKET_CHEMISTRY:
                continue
            records.append(dict(concept_id=f"{location}.{name}", region=location, name=name, unit=unit,
                                group=group if location in ("whole", "center") else location,
                                lower=lower, upper=upper))
    shell_regions = list(DISTANCE_SHELLS) if shells else []
    if outer_shell:
        shell_regions.append(OUTER_SHELL)
    for region in shell_regions:
        for name in SHELL_CHEMISTRY:
            _, unit, lower, upper = EXACT[name]
            records.append(dict(concept_id=f"{region}.{name}", region=region, name=name, unit=unit,
                                group=region, lower=lower, upper=upper, min_weight=1.0))
    if hotspots:
        for region in regions:
            for name in HOTSPOT_CHEMISTRY:
                for aggregate, upper in (("max", 1.0), ("top3_sum", 3.0)):
                    records.append(dict(concept_id=f"{region}.{name}.{aggregate}", region=region, name=name,
                                        unit="predicted proximity score" if aggregate == "max" else "score sum",
                                        group=f"{region}_hotspots", lower=0.0, upper=upper,
                                        aggregate=aggregate))
    for proxy_group in proxy_groups:
        for region in regions:
            for name, (unit, lower, upper, definition) in PROXY_GROUPS[proxy_group].items():
                records.append(dict(concept_id=f"{region}.{name}", region=region, name=name, unit=unit,
                                    group=f"{region}_{proxy_group}", lower=lower, upper=upper,
                                    aggregate="chemistry_proxy",
                                    evidence_category="sequence_propensity_in_predicted_region",
                                    definition=definition))
    for context_group in context_groups:
        for region in regions:
            for name, (unit, lower, upper, definition) in CONTEXT_GROUPS[context_group].items():
                records.append(dict(concept_id=f"{region}.{name}", region=region, name=name, unit=unit,
                                    group=f"{region}_{context_group}", lower=lower, upper=upper,
                                    context_group=context_group,
                                    evidence_category="sequence_context_in_predicted_region",
                                    definition=definition))
    return records


def distance_weights(pocket, regions=DISTANCE_SHELLS):
    distribution = pocket.get("distance_bins")
    if distribution is None:
        return {}
    boundaries = list(pocket.get("distance_boundaries_angstrom", BINS))
    probabilities = np.asarray(distribution, dtype=float)
    return {
        region: probabilities[:, (0 if lower is None else boundaries.index(lower) + 1):
                              boundaries.index(upper) + 1].sum(axis=1)
        for region, (lower, upper) in SHELL_BOUNDS.items() if region in regions
    }


def features(sequence, registry, pocket=None):
    chemistry = exact_values(sequence)
    curve = None if pocket is None else pocket.get("region_probabilities")
    weights = {} if pocket is None else {"pocket": np.asarray(pocket["probability"])}
    if curve is not None:
        weights.update({name: values for name, values in zip(REGIONS, np.asarray(curve).T, strict=True)})
    shell_regions = SHELL_BOUNDS.keys() & {item["region"] for item in registry}
    if pocket is not None and shell_regions:
        weights.update(distance_weights(pocket, shell_regions))
    proxy_regions = {item["region"] for item in registry if item.get("aggregate") == "chemistry_proxy"}
    proxies = {}
    if proxy_regions:
        reference = reference_charge_values(sequence)
        proxies = {region: region_proxies(chemistry, reference, weights[region])
                   for region in proxy_regions & weights.keys()}
    requested_context = {}
    for item in registry:
        if "context_group" in item:
            requested_context.setdefault(item["region"], set()).add(item["context_group"])
    context = {}
    if requested_context:
        needs_identity = any("identity" in groups for groups in requested_context.values())
        identities = identity_fields(sequence) if needs_identity else {}
        context = {region: region_context(chemistry, identities, weights[region], groups)
                   for region, groups in requested_context.items() if region in weights}
    values = []
    for item in registry:
        region = item["region"]
        if item.get("aggregate") == "chemistry_proxy":
            values.append(proxies.get(region, {}).get(item["name"], np.nan))
            continue
        if "context_group" in item:
            values.append(context.get(region, {}).get(item["name"], np.nan))
            continue
        field = chemistry[item["name"]]
        if region == "whole":
            values.append(field.mean())
        elif region == "center":
            quarter = len(field) // 4
            values.append(field[quarter:len(field)-quarter].mean())
        else:
            weight = weights.get(region)
            if weight is None:
                values.append(np.nan)
            elif item.get("aggregate") == "max":
                values.append(weight[field > 0].max(initial=0.0))
            elif item.get("aggregate") == "top3_sum":
                values.append(np.sort(weight[field > 0])[-3:].sum())
            else:
                minimum = item.get("min_weight", 1e-10)
                values.append(np.average(field, weights=weight) if weight.sum() >= minimum else np.nan)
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


def compare(data, predictor, pocket_checkpoint, output, penalty=.2, *, epochs=250, seed=17,
            architecture="attention"):
    from .neural_spectral import NeuralSpectrum, fit_neural_head

    if epochs < 1:
        raise ValueError("Spectral epochs must be positive")
    if architecture == "both":
        neural_models = NEURAL_MODELS
    elif architecture in NEURAL_MODELS:
        neural_models = {architecture: NEURAL_MODELS[architecture]}
    else:
        raise ValueError(f"Unknown spectral architecture {architecture!r}")
    manifest, rows, _ = dataset(data)
    train = [r for r in rows if r["split"] == "train"]
    if not train:
        raise ValueError("Spectral fitting requires READY training measurements")
    development = predictor.checkpoint["development"]
    validation, excluded_validation = independent([r for r in rows if r["split"] == "validation"], development)
    test, excluded = independent([r for r in rows if r["split"] == "test"], development)
    pockets = {seq: predictor.predict(seq) for seq in sorted({r["sequence"] for r in train+validation+test})}
    region_names = ["pocket"]
    has_distance_head = predictor.checkpoint["architecture"] != "linear"
    if has_distance_head:
        region_names.extend(REGIONS)
    registries = {"global_chemistry": entries([]), BASE_POCKET_MODEL: entries(region_names),
                  HOTSPOT_MODEL: entries(region_names, hotspots=True)}
    if has_distance_head:
        registries[DISTANCE_MODEL] = entries(region_names, shells=True)
        registries[COMBINED_MODEL] = entries(region_names, shells=True, hotspots=True)
    for model_name, proxy_groups in (
        (HYDROGEN_WATER_MODEL, ("hydrogen_hydration",)),
        (CHARGE_MODEL, ("charge_protonation",)),
        (ALL_PROXIES_MODEL, tuple(PROXY_GROUPS)),
    ):
        registries[model_name] = entries(region_names, shells=has_distance_head, hotspots=True,
                                         proxy_groups=proxy_groups)
    context_base = dict(shells=has_distance_head, hotspots=True, proxy_groups=tuple(PROXY_GROUPS))
    if has_distance_head:
        registries[OUTER_SHELL_MODEL] = entries(region_names, **context_base, outer_shell=True)
    for model_name, group in CONTEXT_MODELS.items():
        registries[model_name] = entries(region_names, **context_base, context_groups=(group,))
    full_registry = registries[ALL_CONTEXT_MODEL] = entries(
        region_names, **context_base, outer_shell=has_distance_head, context_groups=tuple(CONTEXT_GROUPS))
    by_concept = {item["concept_id"]: i for i, item in enumerate(full_registry)}
    full_features = {seq: features(seq, full_registry, pocket) for seq, pocket in pockets.items()}
    models, report = {}, {}
    pairs = list(verified_pairs(test))
    train_energy = np.array([r["energy_eV"] for r in train])
    test_nm = np.array([r["lambda_max_nm"] for r in test])
    test_energy = np.array([r["energy_eV"] for r in test])
    train_weights = group_weights(train)
    train_pairs = list(verified_pairs(train))

    def compare_predictions(energy):
        nm = HC / energy
        return dict(
            wavelength=metrics(test_nm, nm, test, 17, 200),
            energy=metrics(test_energy, energy, test, 17, 200),
            mutation_wavelength=metrics(np.array([test_nm[b]-test_nm[a] for a, b in pairs]),
                                        np.array([nm[b]-nm[a] for a, b in pairs]),
                                        [test[b] for _, b in pairs], 17, 200),
            mutation_energy=metrics(np.array([test_energy[b]-test_energy[a] for a, b in pairs]),
                                    np.array([energy[b]-energy[a] for a, b in pairs]),
                                    [test[b] for _, b in pairs], 17, 200),
        )

    train_matrix = np.stack([full_features[r["sequence"]] for r in train])
    test_matrix = np.array([full_features[r["sequence"]] for r in test]).reshape(-1, len(full_registry))
    val_matrix = np.array([full_features[r["sequence"]] for r in validation]).reshape(-1, len(full_registry))
    for name, registry in registries.items():
        columns = [by_concept[item["concept_id"]] for item in registry]
        x = train_matrix[:, columns]
        observed = np.isfinite(x)
        weighted = observed * train_weights[:, None]
        total = weighted.sum(axis=0)
        mean = np.divide((np.where(observed, x, 0) * weighted).sum(axis=0), total,
                         out=np.zeros(len(registry)), where=total > 0)
        x = np.where(observed, x, mean)
        head = fit_head(x, train_energy, train, registry, penalty, train_pairs, 1.0, [])
        models[name] = dict(head=head, registry=registry)
        test_features = test_matrix[:, columns]
        energy = np.array([terms(values, registry, [], head)["energy_eV"] for values in test_features])
        report[name] = compare_predictions(energy)
        coverage = {}
        for group in sorted(SHELL_BOUNDS.keys() & {item["region"] for item in registry}):
            idx = next(i for i, item in enumerate(registry) if item["region"] == group)
            coverage[group] = dict(train=int(observed[:, idx].sum()),
                                   test=sum(int(np.isfinite(values[idx])) for values in test_features))
        if coverage:
            report[name]["distance_shell_coverage"] = coverage
        proxy_coverage, context_coverage = {}, {}
        for idx, item in enumerate(registry):
            if item.get("aggregate") == "chemistry_proxy" or "context_group" in item:
                feature_coverage = context_coverage if "context_group" in item else proxy_coverage
                feature_coverage[item["concept_id"]] = dict(
                    train=int(observed[:, idx].sum()),
                    test=sum(int(np.isfinite(values[idx])) for values in test_features),
                )
        if proxy_coverage:
            report[name]["sequence_chemistry_coverage"] = proxy_coverage
        if context_coverage:
            report[name]["sequence_context_coverage"] = context_coverage
    coverage = {key: value for key, value in report[ALL_CONTEXT_MODEL].items() if key.endswith("_coverage")}
    for kind, name in neural_models.items():
        head = fit_neural_head(train_matrix, train, val_matrix, validation, full_registry,
                               epochs=epochs, seed=seed, kind=kind)
        models[name] = dict(head=head, registry=full_registry)
        energy = NeuralSpectrum(head).predict(test_matrix) if len(test_matrix) else np.empty(0)
        report[name] = dict(**compare_predictions(energy), **coverage, training=head["training"])
    result = dict(schema=1, pocket_sha256=checksum(pocket_checkpoint), spectra_signature=manifest["signature"],
                  default_model=MLP_MODEL if architecture == "mlp" else ATTENTION_MODEL,
                  models=models, comparison=report,
                  unavailable_models={} if has_distance_head else {
                      name: "The linear pocket checkpoint has no distance head."
                      for name in (DISTANCE_MODEL, COMBINED_MODEL, OUTER_SHELL_MODEL)
                  },
                  train_rows=len(train), test_rows=len(test), test_groups=len({r["group_id"] for r in test}),
                  mutation_pairs=len(pairs), excluded_test_groups=excluded,
                  excluded_validation_groups=excluded_validation)
    dump(output, result)
    return result


def select_model(spectral, variant=None):
    name = variant or spectral.get("default_model", BASE_POCKET_MODEL)
    name = NEURAL_MODELS.get(name, name)
    if name not in spectral["models"]:
        choices = ", ".join(spectral["models"])
        raise ValueError(f"Spectral variant {name!r} is unavailable. Available variants: {choices}")
    return name, spectral["models"][name]


def spectral_prediction(sequence, pocket, fitted, *, contributions=True):
    registry, head = fitted["registry"], fitted["head"]
    values = features(sequence, registry, pocket)
    if head.get("kind") in NEURAL_MODELS:
        from .neural_spectral import NeuralSpectrum

        network = NeuralSpectrum(head)
        if not contributions:
            energy = float(network.predict(values))
            return dict(energy_eV=energy, lambda_max_nm=HC / energy)
        result = network.terms(values, registry)
    else:
        result = terms(values, registry, [], head)
        if not contributions:
            return result
    result["feature_contributions"] = [
        dict(item, value=float(value) if np.isfinite(value) else None,
             reference_value=center, contribution_eV=energy)
        for item, value, center, energy in zip(registry, values, head["center"], result["features_eV"], strict=True)
    ]
    return result


def explain(sequence, mutation, predictor, fitted, wt_pocket=None):
    variant = substitute(sequence, mutation)
    registry, head = fitted["registry"], fitted["head"]
    wt = predictor.predict(sequence) if wt_pocket is None else wt_pocket
    mut = predictor.predict(variant)
    values = [features(s, registry, p) for s, p in ((sequence, wt), (variant, wt), (variant, mut))]
    weights_only = features(sequence, registry, mut)
    attribution = {}
    if head.get("kind") in NEURAL_MODELS:
        from .neural_spectral import NeuralSpectrum

        network = NeuralSpectrum(head)
        reference, full = [network.terms(row, registry) for row in (values[0], values[2])]
        chemistry_energy, weights_energy = network.predict(np.stack((values[1], weights_only))).tolist()
        chemistry_features, chemistry_residual = network.attribute(values[0], values[1])
        weight_features, weight_residual = network.attribute(values[1], values[2])
        attribution = dict(attribution_method="integrated_gradients",
                           attribution_residuals_eV=dict(chemistry_at_fixed_weights=chemistry_residual,
                                                         weight_change_after_chemistry=weight_residual))
    else:
        reference, chemistry, full = [terms(row, registry, [], head) for row in values]
        chemistry_energy = chemistry["energy_eV"]
        weights_energy = terms(weights_only, registry, [], head)["energy_eV"]
        chemistry_features = np.subtract(chemistry["features_eV"], reference["features_eV"])
        weight_features = np.subtract(full["features_eV"], chemistry["features_eV"])
    delta = full["energy_eV"] - reference["energy_eV"]
    chemistry_delta = chemistry_energy - reference["energy_eV"]
    weight_delta = weights_energy - reference["energy_eV"]
    feature_changes = []
    group_changes = {}
    for i, item in enumerate(registry):
        chem, weight = float(chemistry_features[i]), float(weight_features[i])
        group = item["group"]
        group_changes[group] = group_changes.get(group, 0.) + chem + weight
        wt_value, fixed_weights_value, mutant_value = (row[i] for row in values)
        feature_changes.append(dict(
            item,
            wt_value=float(wt_value) if np.isfinite(wt_value) else None,
            chemistry_at_fixed_weights_value=float(fixed_weights_value) if np.isfinite(fixed_weights_value) else None,
            mutant_value=float(mutant_value) if np.isfinite(mutant_value) else None,
            reference_value=head["center"][i],
            chemistry_at_fixed_weights_eV=chem,
            weight_change_after_chemistry_eV=weight,
            delta_eV=chem+weight,
        ))
    feature_changes.sort(key=lambda item: abs(item["delta_eV"]), reverse=True)
    return dict(wt=reference, mutant=full, delta_eV=delta,
                delta_nm=full["lambda_max_nm"]-reference["lambda_max_nm"],
                chemistry_at_fixed_weights_eV=chemistry_delta,
                weight_change_after_chemistry_eV=full["energy_eV"]-chemistry_energy,
                weight_change_at_wt_chemistry_eV=weight_delta,
                chemistry_weight_interaction_eV=delta-chemistry_delta-weight_delta,
                feature_changes=feature_changes, group_changes_eV=group_changes, **attribution,
                interpretation="Feature contributions follow the chemistry change, then the pocket-weight change.")
