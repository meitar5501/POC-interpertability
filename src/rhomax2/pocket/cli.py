"""Retinal pocket data preparation, training, evaluation, and prediction CLI."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .data import encoder_settings, prepare
from ..core import canonical, checksum, config, dump, load


def fasta(value):
    if not value.lstrip().startswith(">"):
        yield "query", canonical(value)
        return
    name = None
    lines = []
    for line in value.splitlines():
        if line.startswith(">"):
            if name is not None:
                yield name, canonical("".join(lines))
            name, lines = line[1:].strip() or "query", []
        elif line.strip():
            lines.append(line.strip())
    if name is not None:
        yield name, canonical("".join(lines))


def records(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as source:
            yield from csv_records(source)
    else:
        yield from fasta(path.read_text())


def csv_records(source):
    reader = csv.DictReader(source)
    if "sequence" not in (reader.fieldnames or []):
        raise ValueError("CSV requires a sequence column")
    for i, row in enumerate(reader, 1):
        yield row.get("id") or str(i), canonical(row["sequence"] or "")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rhomax-pocket")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "train", "evaluate", "benchmark"):
        step = sub.add_parser(name)
        step.add_argument("--data", type=Path, default=Path("data/pocket"))
        if name in ("prepare", "train", "benchmark"):
            step.add_argument("--config", default="configs/pocket_predictor.yaml")
        if name == "prepare":
            step.add_argument("--offline", action="store_true")
        if name in ("train", "benchmark"):
            step.add_argument("--output", default="outputs/pocket" if name == "train" else "outputs/pocket-benchmark")
            step.add_argument("--epochs", type=int)
            step.add_argument("--layer", type=int)
        if name == "train":
            step.add_argument("--hold-out-family")
    for name in ("predict", "spectral", "explain", "ui"):
        step = sub.add_parser(name)
        if name in ("predict", "explain"):
            source = step.add_mutually_exclusive_group(required=True)
            source.add_argument("--input")
            source.add_argument("--sequence")
        if name == "spectral":
            step.add_argument("--ready", required=True)
            step.add_argument("--architecture", choices=("mlp", "attention", "both"), default="attention",
                              help="Which spectral networks to train (default: attention)")
            step.add_argument("--epochs", type=int, default=250, help="Maximum epochs per neural spectral head")
            step.add_argument("--seed", type=int, default=17, help="Training seed for the neural spectral heads")
        if name in ("predict", "explain", "ui"):
            step.add_argument("--spectral-model", required=name == "explain")
            step.add_argument("--spectral-variant", help="Choose mlp, attention, or a variant name from the artifact")
        if name == "explain":
            step.add_argument("--mutation", required=True)
        if name == "predict":
            step.add_argument("--mc-samples", type=int, default=0)
        if name == "ui":
            step.add_argument("--port", type=int, default=7860)
    for name in ("evaluate", "predict", "spectral", "explain", "ui"):
        sub.choices[name].add_argument("--checkpoint", default="outputs/pocket/best_model.pt")
    for name in ("train", "benchmark", "evaluate", "predict", "spectral", "explain", "ui"):
        step = sub.choices[name]
        step.add_argument("--device")
        step.add_argument("--cache", default="data/pocket/embeddings")
    for name in ("evaluate", "predict", "spectral", "explain"):
        sub.choices[name].add_argument("--output")
    args = parser.parse_args(argv)
    try:
        result = dispatch(args)
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as exc:
        parser.exit(2, f"rhomax-pocket: {exc}\n")
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


def dispatch(args):
    if args.command == "prepare":
        result = prepare(config(args.config), args.data, args.offline)
        return dict(structures=len(result["records"]), groups=len({r["group"] for r in result["records"]}),
                    rejected=result["rejected"], duplicate_chains_or_sequences=result["duplicate_chains_or_sequences"])
    from .model import Predictor, evaluate, train

    if args.command in ("train", "benchmark", "evaluate"):
        path = args.data / "labels.json"
        labels = load(path)
        if args.command in ("train", "benchmark"):
            settings = config(args.config)
            if args.epochs is not None:
                settings["epochs"] = args.epochs
            if args.layer is not None:
                settings["layer"] = args.layer
            encoder = encoder_settings(args.config, settings, args.device)
            if args.command == "benchmark":
                from .model import benchmark

                return benchmark(settings, encoder, labels, path, args.output, args.cache, args.device)
            result = train(settings, encoder, labels, path,
                           args.output, args.cache, args.hold_out_family)
            return [dict(architecture=row["architecture"], validation_ap=row["validation_ap"],
                         best_epoch=row["best_epoch"], splits=row["splits"]) for row in result]
        output = evaluate(args.checkpoint, labels, path, args.cache, args.device)
    else:
        predictor = Predictor(args.checkpoint, args.cache, args.device)
        if args.command == "spectral":
            from .spectral import compare

            path = args.output or "outputs/pocket/spectral.json"
            result = compare(args.ready, predictor, args.checkpoint, path, epochs=args.epochs, seed=args.seed,
                             architecture=args.architecture)
            return {key: value for key, value in result.items() if key != "models"}
        spectral = fitted = variant = None
        if args.spectral_model:
            from .spectral import select_model

            spectral = load(args.spectral_model)
            if spectral["pocket_sha256"] != checksum(args.checkpoint):
                raise ValueError("Spectral model requires the matching pocket checkpoint")
            variant, fitted = select_model(spectral, args.spectral_variant)
        elif args.spectral_variant:
            raise ValueError("--spectral-variant requires --spectral-model")
        if args.command == "ui":
            from .ui import start

            start(predictor, spectral, variant, args.port)
            return None
        if args.command == "explain":
            from .spectral import explain

            queries = list(records(args.input) if args.input else fasta(args.sequence))
            if len(queries) != 1:
                raise ValueError("Provide exactly one sequence for a mutation explanation")
            output = dict(spectral_variant=variant, **explain(queries[0][1], args.mutation, predictor, fitted))
        else:
            from .spectral import spectral_prediction

            source = records(args.input) if args.input else fasta(args.sequence)
            output = []
            for name, sequence in source:
                row = dict(id=name, **predictor.predict(sequence, args.mc_samples))
                if fitted is not None:
                    row["spectrum"] = dict(variant=variant, **spectral_prediction(sequence, row, fitted))
                output.append(row)
    if args.output:
        dump(args.output, output)
    return output


if __name__ == "__main__":
    main()
