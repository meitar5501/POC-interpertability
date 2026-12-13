"""Command-line entry points."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from subprocess import SubprocessError

from .core import config, dump, load
from .experiments import cycle, rank
from .explanations import explain
from .models import Predictor
from .preprocessing import STAGES, run, validate_ready
from .training import evaluate, fit, fit_student_command


def write_reports(data, checkpoint, out):
    out = Path(out)
    test = evaluate(data, checkpoint, "test", audit=True)
    manifest = validate_ready(data)
    blocks = {
        "dataset_audit": manifest["audit"],
        "teacher_qc": load(Path(data) / "teacher_qc.json"),
        "baseline_results": {key: test[key] for key in ("split", "absolute", "mutation", "matched_pairs", "synthetic")},
        "concept_validation": test["concept_validation"],
        "leakage_audit": test["audits"],
        "explanation_audit": dict(closure_max_eV=test["audits"]["closure_max_eV"], named_mechanism_coverage=0.0,
                                  gates="Independent delta concepts, stability and reliability pending"),
        "model_card": dict(synthetic=test["synthetic"], intended_use="Spectral prediction research only",
                           encoder=checkpoint["encoder"], latent_branch="disabled", calibration=test["calibration"],
                           dataset_signature=checkpoint["data_signature"]),
    }
    for name, payload in blocks.items():
        path = out / f"{name}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        warning = "Synthetic integration data. These values do not establish scientific performance.\n\n" if test["synthetic"] else ""
        path.write_text(f"# {name.replace('_', ' ').capitalize()}\n\n{warning}```json\n"
                        f"{json.dumps(payload, indent=2, allow_nan=False)}\n```\n", encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(prog="rhomax2")
    sub = p.add_subparsers(dest="command", required=True)
    preprocess = sub.add_parser("preprocess")
    preprocess.add_argument("--input", required=True)
    preprocess.add_argument("--config", required=True)
    preprocess.add_argument("--output", required=True)
    preprocess.add_argument("--through", choices=STAGES, default="package")
    preprocess.add_argument("--allow-fold", action="store_true")
    preprocess.add_argument("--dry-run", action="store_true")
    for name in ("train-spectral", "train-concepts"):
        parser = sub.add_parser(name)
        parser.add_argument("--data", required=True)
        parser.add_argument("--config", required=True)
        parser.add_argument("--output", default="outputs/" + ("checkpoint.json" if name == "train-spectral" else "student.json"))
        parser.add_argument("--dry-run", action="store_true")
        if name == "train-spectral":
            parser.add_argument("--student")
            parser.add_argument("--reports")
            parser.add_argument("--epochs", type=int, choices=[1], default=1, help="closed-form fit in one pass")
    for name in ("evaluate", "audit-leakage"):
        parser = sub.add_parser(name)
        parser.add_argument("--checkpoint", required=True)
        parser.add_argument("--data", required=True)
        parser.add_argument("--split", choices=["train", "validation", "test"], default="test")
        parser.add_argument("--config")
        parser.add_argument("--output")
    for name in ("predict", "explain", "cycle"):
        parser = sub.add_parser(name)
        parser.add_argument("--checkpoint", required=True)
        parser.add_argument("--sequence", required=True)
        parser.add_argument("--output")
        if name != "predict":
            parser.add_argument("--mutate", required=True)
        if name == "explain":
            parser.add_argument("--language", choices=["en", "he"], default="en")
        if name == "cycle":
            parser.add_argument("--second", required=True)
    design = sub.add_parser("design-experiments")
    design.add_argument("--checkpoint", action="append", required=True)
    design.add_argument("--candidates", required=True)
    design.add_argument("--output")
    args = p.parse_args(argv)
    try:
        result = dispatch(args)
        if args.command not in ("preprocess", "train-spectral", "train-concepts") and args.output:
            dump(args.output, result)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    except (ValueError, ImportError, OSError, KeyError, SubprocessError) as exc:
        p.exit(2, f"rhomax2: {exc}\n")


def dispatch(args):
    if args.command == "preprocess":
        result = run(args.input, args.config, args.output, through=args.through,
                     dry_run=args.dry_run, allow_fold=args.allow_fold)
        return {key: result[key] for key in ("status", "signature", "stages", "backend") if key in result}
    if args.command in ("train-spectral", "train-concepts"):
        if args.dry_run:
            return dict(status="planned", data_signature=validate_ready(args.data)["signature"],
                        config=config(args.config), output=args.output)
        if args.command == "train-concepts":
            student = fit_student_command(args.data, args.config, args.output)
            return dict(output=args.output, concepts=sorted(student["student"]))
        model = fit(args.data, args.config, args.output, student_path=args.student)
        if args.reports:
            write_reports(args.data, model, args.reports)
        return dict(output=args.output, groups=model["training_groups"], calibration=model["calibration"])
    if args.command == "design-experiments":
        return rank(args.candidates, [Predictor(load(p)) for p in args.checkpoint])
    checkpoint = load(args.checkpoint)
    if args.command in ("evaluate", "audit-leakage"):
        options = config(args.config) if args.config else {}
        return evaluate(args.data, checkpoint, args.split, int(options.get("bootstrap_replicates", 300)),
                        args.command == "audit-leakage")
    model = Predictor(checkpoint)
    if args.command == "predict":
        return model.predict(args.sequence)
    if args.command == "cycle":
        return cycle(model, args.sequence, args.mutate, args.second)
    return explain(model, args.sequence, args.mutate, args.language)


if __name__ == "__main__":
    main()
