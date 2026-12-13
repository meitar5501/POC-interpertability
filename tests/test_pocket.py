"""Regression checks for grouping, masked labels, and spectral attribution."""
import unittest

import numpy as np

try:
    import torch
    from rhomax2.pocket.data import assign_groups, splits
    from rhomax2.pocket.model import PocketHead, scores_report, targets
    from rhomax2.pocket.spectral import entries, explain, features, independent
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Install the science extra to test pocket models")
class PocketTests(unittest.TestCase):
    def test_masks_and_group_split(self):
        sequences = ["A"*20, "A"*19+"L", "C"*20, "G"*20, "Y"*20]
        rows = [dict(id=str(i), pdb=str(i), family="known" if i < 2 else aa[0], sequence=aa)
                for i, aa in enumerate(sequences)]
        assign_groups(rows, .7, .8)
        self.assertEqual(rows[0]["group"], rows[1]["group"])
        parts = splits(rows, 3, "known")
        self.assertEqual({r["id"] for r in parts["test"]}, {"0", "1"})
        mask, positive = targets(dict(distance=[None, 3.0, 9.0]), 5.0)
        np.testing.assert_array_equal(mask, [False, True, True])
        np.testing.assert_array_equal(positive, [False, True, False])
        report = scores_report([(np.array([True, False]), np.array([.5, .5]))], .5)
        self.assertEqual(report["average_precision"], .5)
        for row in rows:
            row["group_id"] = row["group"]
        included, excluded = independent(rows, [("reference", sequences[0])])
        self.assertEqual({r["id"] for r in included}, {"2", "3", "4"})
        self.assertEqual(excluded, [rows[0]["group"]])

    def test_cnn_does_not_look_at_padding(self):
        model = PocketHead(4, "cnn").eval()
        sequence = torch.rand(1, 7, 4)
        alone = model(sequence, torch.ones(1, 7, dtype=torch.bool))[0]
        padded = torch.cat([sequence, torch.rand(1, 10, 4)], dim=1)
        masked = model(padded, torch.arange(17).reshape(1, -1) < 7)[0]
        torch.testing.assert_close(alone, masked[:, :7])

    def test_spectral_attribution_closes(self):
        class FakePocket:
            def predict(self, sequence):
                return dict(probability=[.95 if aa == "V" else .02 for aa in sequence], region_probabilities=None)

        registry = entries(["pocket"])
        idx = next(i for i, term in enumerate(registry) if term["concept_id"] == "pocket.hydropathy")
        coeff = np.zeros(len(registry))
        coeff[idx] = .5
        model = dict(registry=registry, head=dict(center=[0.] * len(registry), intercept=2.5, coefficients=coeff))
        result = explain("DAML", "D1V", FakePocket(), model)
        self.assertAlmostEqual(result["delta_eV"], result["chemistry_at_fixed_weights_eV"] +
                               result["weight_change_after_chemistry_eV"])
        self.assertGreater(abs(result["weight_change_after_chemistry_eV"]), .1)
        self.assertTrue(np.isnan(features("AA", registry, dict(probability=[0, 0], region_probabilities=None))[idx]))


if __name__ == "__main__":
    unittest.main()
