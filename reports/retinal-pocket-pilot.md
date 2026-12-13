# Retinal pocket pilot

Seven experimental mmCIF structures were retrieved from RCSB and deduplicated at the sequence level. The pilot retained one unique protein in each of the seven curated families in the configuration. Six represented retinal as a separate RET component. Channelrhodopsin-2 represented it as LYR, a polymer residue containing both lysine and retinal. The carbon atom subsets for LYR were mapped against the RCSB Chemical Component Dictionary.

The frozen ESM-2 650M checkpoint used the pinned revision in `configs/training.yaml`. The CPU benchmark used seed 17, the last encoder layer, up to 25 epochs and patience of 10. Each of the seven folds held out one family and used a separate validation group. Group construction used 70% identity and 80% bidirectional coverage. The pilot checks execution on real structures and tests the initial comparison under its sampling limits.

| Model | Mean average precision | Mean F1 | Mean precision at 20 |
| --- | ---: | ---: | ---: |
| Alignment transfer | 0.828 | 0.896 | 0.875 |
| Frozen ESM-2 + linear classifier | 0.922 | 0.813 | 0.857 |
| Frozen ESM-2 + MLP | 0.982 | 0.914 | 0.943 |
| Frozen ESM-2 + residual CNN | 0.983 | 0.918 | 0.957 |

These are means over seven held-out proteins. They are sensitive to the choice of references and represent curated, experimentally tractable examples. They should not be taken as an estimate for an arbitrary input population or an uncharacterized family. The validation groups are too small for claims about probability calibration. The pilot also contains only one structure per family, so it cannot measure generalization to new members of a family already represented in the training fold.

On the separate single holdout of KR2 (6RF0), layer 16 gave precision at 20 of 0.80 for its validation-selected CNN. The last-layer CNN gave 0.95 on that same holdout with a slightly different epoch budget. A single structure cannot establish a preferred layer.

The downstream spectral comparison and mutation decomposition were verified with synthetic measurements. An independent comparison on measured spectra and verified pairs is still required to establish whether adding predicted pocket chemistry improves spectral accuracy.
