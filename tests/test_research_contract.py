import copy
import csv
import shutil
import tempfile
import unittest
from pathlib import Path


from rhomax2.core import load, reciprocal
from rhomax2.data import normalize, split_dataset, verified_pairs
from rhomax2.experiments import cycle
from rhomax2.explanations import explain, validate
from rhomax2.models import Predictor
from rhomax2.preprocessing import run, validate_ready
from rhomax2.training import evaluate, fit

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/synthetic.csv"
PRE = ROOT / "configs/preprocessing.toy.yaml"
TRAIN = ROOT / "configs/training.toy.yaml"


class PipelineTest(unittest.TestCase):
    def test_relocatable_ready_to_validated_explanation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared = root / "first"
            status = run(RAW, PRE, prepared)
            self.assertEqual(status["status"], "READY")
            self.assertEqual(status, run(RAW, PRE, prepared))
            moved = root / "moved"
            prepared.rename(moved)
            checkpoint = fit(moved, TRAIN, root / "model.json")
            self.assertEqual(checkpoint, fit(moved, TRAIN, root / "again.json"))
            report = evaluate(moved, checkpoint, "test", audit=True)
            self.assertIsNotNone(report["absolute"]["known"]["nm"])
            self.assertEqual(report["matched_pairs"], 0)
            self.assertLess(report["audits"]["closure_max_eV"], 1e-9)
            self.assertGreater(load(moved / "teacher_qc.json")["labeled_residues"], 0)
            # An inference process only needs the checkpoint.
            shutil.rmtree(moved)
            model = Predictor(load(root / "model.json"))
            seq = "A" * 19 + "L"
            result = explain(model, seq, "L20V", "he")
            ledger = result["ledger"]
            validate(ledger, result["narrative"], "he")
            self.assertEqual(ledger["uncertainty"]["direction_class"], "indeterminate")
            self.assertIsNone(ledger["uncertainty"]["paired_interval_nm"])
            reverse = explain(model, "A" * 19 + "V", "V20L")["ledger"]
            self.assertAlmostEqual(ledger["predictions"]["delta_E"], -reverse["predictions"]["delta_E"])
            self.assertAlmostEqual(ledger["predictions"]["delta_lambda"], -reverse["predictions"]["delta_lambda"])
            prediction = model.predict(seq)
            disabled = model.predict(seq, disable=prediction["groups_eV"])
            self.assertAlmostEqual(disabled["energy_eV"], disabled["intercept_eV"])
            self.assertAlmostEqual(reciprocal(reciprocal(499)), 499)
            result = cycle(model, seq, "A1V", "L20V")
            self.assertAlmostEqual(result["epistasis_eV"], 0.0)
            self.assertNotEqual(result["wavelength_cycle_nm"], result["epistasis_eV"])
            with self.assertRaisesRegex(ValueError, "WT letter"):
                explain(model, seq, "V20L")
            with self.assertRaisesRegex(ValueError, "Narrative"):
                validate(ledger, "Observed hydrogen bond: +55 nm")
            invalid = copy.deepcopy(ledger)
            invalid["uncertainty"]["direction_class"] = "red"
            with self.assertRaisesRegex(ValueError, "direction"):
                validate(invalid)
            invalid = copy.deepcopy(ledger)
            invalid["latent_changes"] = [{"feature_id": "x", "label": "retinal electric field"}]
            with self.assertRaisesRegex(ValueError, "latent"):
                validate(invalid)

    def test_tamper_and_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run(RAW, PRE, root)
            (root / "splits.jsonl").write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "changed artifacts"):
                validate_ready(root)
            self.assertEqual(run(RAW, PRE, root)["status"], "READY")
            bad = root / "bad.csv"
            bad.write_text("sequence,lambda_max_nm\nAZ,500\n")
            with self.assertRaisesRegex(ValueError, "CSV row 2"):
                run(bad, PRE, root / "bad")
            self.assertEqual(load(root / "bad" / "manifest.json")["status"], "INCOMPLETE")

    def test_verified_pairs_replicates_and_reconciled_clusters(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "study.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("seq", "peak", "measurement_id", "parent_wt_id", "mutation_list", "assay_or_state", "cluster"))
                writer.writerows([
                    ("AAAA", 520, "wt", "", "", "dark", "a"),
                    ("AAAA", 521, "wt2", "", "", "dark", "b"),
                    ("VAAA", 523, "m", "wt", "A1V", "dark", ""),
                    ("VAAA", 600, "bad", "wt", "C1V", "dark", ""),
                    ("CCCC", 530, "c", "", "", "", "c"),
                    ("GGGG", 550, "g", "", "", "", "g"),
                ])
            rows = normalize(path, {"sequence": "seq", "lambda_max_nm": "peak"})
            self.assertEqual(list(verified_pairs(rows)), [(0, 2), (1, 2)])
            self.assertIn("unverified_mutation_list", rows[3]["quality_flags"])
            _, assignments, audit = split_dataset(rows, {"identity": .7})
            groups = {r["protein_id"]: r["group_id"] for r in assignments}
            self.assertEqual(groups[rows[0]["protein_id"]], groups[rows[2]["protein_id"]])
            self.assertEqual(audit["resolved_groups"], 3)
            self.assertEqual(audit["replicate_sets"][0]["count"], 2)


if __name__ == "__main__":
    unittest.main()
