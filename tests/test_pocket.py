"""Regression checks for grouping, masked labels, and spectral attribution."""
import unittest

import numpy as np

try:
    import torch
    from rhomax2.pocket.data import assign_groups, splits
    from rhomax2.pocket.model import PocketHead, scores_report, targets
    from rhomax2.pocket.spectral import entries, explain, features, independent, select_model, spectral_prediction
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
        named = result["feature_changes"]
        self.assertEqual(named[0]["concept_id"], "pocket.hydropathy")
        self.assertAlmostEqual(sum(row["delta_eV"] for row in named), result["delta_eV"])
        self.assertAlmostEqual(sum(result["group_changes_eV"].values()), result["delta_eV"])
        self.assertAlmostEqual(sum(row["chemistry_at_fixed_weights_eV"] for row in named),
                               result["chemistry_at_fixed_weights_eV"])
        self.assertAlmostEqual(sum(row["weight_change_after_chemistry_eV"] for row in named),
                               result["weight_change_after_chemistry_eV"])
        prediction = spectral_prediction("DAML", FakePocket().predict("DAML"), model)
        self.assertAlmostEqual(sum(row["contribution_eV"] for row in prediction["feature_contributions"])
                               + prediction["intercept_eV"], prediction["energy_eV"])

    def test_distance_shells_and_regional_hotspots(self):
        sequence = "DDQFDEK"
        pocket = dict(
            probability=[.9, .6, .8, .7, .3, .2, .5],
            region_probabilities=[[.3, 0, .8], [.1, 0, .4], [0, 0, .7], [.6, 0, .1],
                                  [0, 0, .2], [0, 0, .1], [0, 0, 0]],
            distance_bins=[[0, 1, 0, 0, 0], [.5, 0, .5, 0, 0], [.5, 0, 0, 0, .5],
                           [0, 0, .5, .5, 0], [0, 0, 0, 1, 0], [0, 0, 0, 1, 0], [0, 0, 0, 1, 0]],
            distance_boundaries_angstrom=[4, 6, 8, 12],
        )
        registry = entries(["pocket", "schiff_base_end", "ring"], shells=True, hotspots=True)
        by_name = {item["concept_id"]: value for item, value in zip(registry, features(sequence, registry, pocket))}
        self.assertAlmostEqual(by_name["distance_lt_6.acidic"], .75)
        self.assertAlmostEqual(by_name["distance_6_to_8.acidic"], .5)
        self.assertAlmostEqual(by_name["pocket.acidic.top3_sum"], 1.8)
        self.assertAlmostEqual(by_name["schiff_base_end.acidic.max"], .8)
        self.assertAlmostEqual(by_name["schiff_base_end.acidic.top3_sum"], 1.4)
        self.assertAlmostEqual(by_name["ring.aromatic.max"], .6)
        outer = entries(["pocket"], outer_shell=True)
        outer_values = dict(zip((item["concept_id"] for item in outer), features(sequence, outer, pocket)))
        self.assertAlmostEqual(outer_values["distance_8_to_12.acidic"], 4/7)
        self.assertNotIn("distance_8_to_12.acidic", by_name)
        sparse = dict(pocket, distance_bins=[[0, 0, .01, 0, .99]] * len(sequence), region_probabilities=None)
        values = dict(zip((item["concept_id"] for item in registry), features(sequence, registry, sparse)))
        self.assertTrue(np.isnan(values["distance_6_to_8.polar"]))
        self.assertTrue(np.isnan(values["schiff_base_end.acidic.max"]))
        self.assertEqual(values["pocket.aromatic.max"], .7)

    def test_spectral_model_selection_accepts_old_artifacts(self):
        original = {"models": {"global_and_pocket": {}}}
        self.assertEqual(select_model(original)[0], "global_and_pocket")
        with self.assertRaisesRegex(ValueError, "Available variants"):
            select_model(original, "global_pocket_distance")

    def test_sequence_chemistry_proxies(self):
        registry = entries(["pocket", "schiff_base_end"],
                           proxy_groups=("hydrogen_hydration", "charge_protonation"))
        ids = [item["concept_id"] for item in registry]
        pocket = dict(probability=[1, 1, 0], region_probabilities=[[0, 0, 0], [0, 0, 0], [0, 0, 1]])
        values = dict(zip(ids, features("DKH", registry, pocket)))
        self.assertAlmostEqual(values["pocket.donor_acceptor_pair_propensity"], .5)
        self.assertAlmostEqual(values["pocket.acid_base_pair_propensity"], .5)
        self.assertAlmostEqual(values["pocket.water_compatible_pair_propensity"], 1.)
        self.assertTrue(np.isnan(values["schiff_base_end.donor_acceptor_pair_propensity"]))
        self.assertAlmostEqual(values["schiff_base_end.reference_charge_ph7"], 1/11)
        self.assertAlmostEqual(values["schiff_base_end.reference_charge_swing_ph6_to_8"], .5 - 1/101)
        masked = dict(pocket, probability=[.2, .2, 0])
        missing = dict(zip(ids, features("DKH", registry, masked)))
        self.assertTrue(np.isnan(missing["pocket.reference_charge_ph7"]))

    def test_sequence_context_preserves_order_and_volume_distribution(self):
        registry = entries(["pocket"], context_groups=("packing", "identity", "sequence_neighbors"))
        ids = [item["concept_id"] for item in registry]
        pocket = dict(probability=[1] * 5)
        near = dict(zip(ids, features("DAAKA", registry, pocket)))
        rearranged = dict(zip(ids, features("DKAAA", registry, pocket)))
        self.assertAlmostEqual(near["pocket.acid_base_sequence_neighbors"], 1/3)
        self.assertEqual(rearranged["pocket.acid_base_sequence_neighbors"], 0.)
        self.assertAlmostEqual(near["pocket.volume_spread"], rearranged["pocket.volume_spread"])
        self.assertAlmostEqual(near["pocket.aspartate_fraction"], .2)
        self.assertAlmostEqual(near["pocket.top3_weighted_volume"], (169+111+89)/230)
        self.assertGreater(near["pocket.volume_spread"], 0.)
        short = dict(zip(ids, features("DK", registry, dict(probability=[1, 1]))))
        self.assertTrue(np.isnan(short["pocket.acid_base_sequence_neighbors"]))
        self.assertAlmostEqual(short["pocket.aspartate_fraction"], .5)


if __name__ == "__main__":
    unittest.main()
