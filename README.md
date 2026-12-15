# RhoMax 2

RhoMax 2 is a research implementation for predicting rhodopsin absorption maxima from full amino-acid sequences and accounting for how the model's prediction changes after a substitution. The runnable example uses deliberately synthetic sequences, wavelengths and structures.

## Reproduce the integration run

Use Python 3.10 or newer.

```sh
python -m pip install -e .
python scripts/preprocess_all.py \
  --input data/raw/synthetic.csv \
  --config configs/preprocessing.toy.yaml \
  --output data/training_ready/toy
python scripts/train.py \
  --data data/training_ready/toy \
  --config configs/training.toy.yaml \
  --output outputs/toy.json --reports outputs/toy-reports
python -m rhomax2.cli explain --checkpoint outputs/toy.json \
  --sequence AAAAAAAAAAAAAAAAAAAL --mutate L20V --language he
python -m unittest discover -s tests -v
```

The smoke test runs in one fit pass using the closed-form ridge solution. It relocates the READY dataset, fits reproducibly, removes the dataset before inference, verifies contribution closure and checks that the claim validator rejects invalid text. The checkpoint is JSON and includes training sequences for its similarity diagnostic. Publish checkpoints only if those sequences may be shared.

## One-time setup on your computer

From the repository folder with Python 3.10+ and internet access, run:

```sh
python setup_rhomax.py
```

On Windows, use `py setup_rhomax.py` if your Python launcher is named `py`. The script creates `.venv`, installs PyTorch and the project's scientific dependencies, installs MMseqs2 for grouping, and caches the pinned ESM-2 650M snapshot (about 2.6 GB of weights). A working NVIDIA driver is required for CUDA. Setup tests whether CUDA is usable and selects it if available. Use `--device cpu` to prepare a CPU installation, or `--device cuda` to require CUDA.

Setup prints the preprocessing and training commands with the environment's Python executable. They use generated files under `.rhomax/` and can run offline on the same computer after setup. Keep the model cache and use those generated configuration files. Supply your own CSV. For a preview of the actions without downloads, use `--dry-run`.

The installer prepares the sequence-only training route. AlphaFold/ColabFold, folding weights, local MSAs and experimental data are separate inputs. See the structure-teacher options below if you want to run a folding pilot.

## Run with research inputs

Install `python -m pip install -e '.[science]'` for Parquet, frozen ESM-2 and mmCIF parsing. The default research config uses the frozen [ESM-2 650M checkpoint](https://huggingface.co/biohub/esm2_t33_650M_UR50D) at a pinned revision. The first run downloads about 2.6 GB of weights into the Transformers cache. For offline runs after caching, set `local_files_only: true` in `configs/training.yaml`. In a Colab or Kaggle session with a CUDA GPU, set `device: cuda` in the same file before training. The lightweight toy encoder is reserved for explicitly synthetic datasets.

The raw CSV must have `sequence` and `lambda_max_nm`. Column aliases are explicit mappings from canonical name to CSV header. Retained optional columns include `measurement_id`, `cluster`, `source_id`, `doi`, `parent_wt_id`, `mutation_list` (semicolon-delimited substitutions), `pH`, `temperature_c`, `chromophore`, `assay_or_state`, and `notes`. A parent refers to an in-table measurement ID or canonical-sequence SHA-256. The sequenced mutant must match every declared substitution against that parent, and pair evaluation requires matching condition and source fields with a supplied assay/state. Replicates remain separate.

```sh
python scripts/preprocess_all.py --input measurements.csv \
  --config configs/preprocessing.yaml --output data/training_ready/v1
python scripts/train.py --data data/training_ready/v1 \
  --config configs/training.yaml --output outputs/model.json --reports outputs/v1-reports
```

Preprocessing writes canonical records, split assignments, structure and concept tables, audits and the READY manifest. Runs resume from verified artifacts. Use `--dry-run` to print the stage plan, or the numbered stage scripts to stop after a specific stage. Parquet is the research default and JSONL is the lightweight test format. Group reconciliation merges supplied clusters, verified backgrounds and homology matches by connected components. The small-data fallback uses global edit similarity; use `grouping.method: mmseqs` with the MMseqs2 CLI for larger inputs. Both use explicit cutoffs. A package requires three or more independent groups.

A first audit can run with `structures.backend: none`. To use an offline geometry teacher, choose one of the following:

- `structures.backend: existing` with `directory`, `evidence` (`predicted` or `experimental`) and `version`. Supply PDB or mmCIF files named by canonical sequence SHA-256. The Cα plugin accepts an unambiguous exact chain match and masks absent or unreliable labels.
- `structures.backend: colabfold` with an installed `colabfold_batch`, available CUDA GPU, `weights_directory`, `msa_directory`, `version`, `resource_policy_confirmed: true`, and `pilot_cap`. Supply one local A3M per sequence SHA-256 and pass `--allow-fold`. The adapter does not deliberately submit sequences to a remote MSA server. Validate local ColabFold version, licensing, resource use and pilot outputs before expanding the run.
- `structures.backend: mock` only with `synthetic: true`.

Set `structures.required: true` to require labeled geometry before marking a package READY. By default, no structure labels are produced for validation or test proteins. Setting `structures.transductive: true` produces additional holdout labels for diagnostics. Training still uses only training groups.

## Prediction and evaluation

```sh
python -m rhomax2.cli evaluate --data data/training_ready/v1 --checkpoint outputs/model.json --split test
python -m rhomax2.cli audit-leakage --data data/training_ready/v1 --checkpoint outputs/model.json --split test
python -m rhomax2.cli train-concepts --data data/training_ready/v1 --config configs/training.yaml
python -m rhomax2.cli predict --checkpoint outputs/model.json --sequence YOUR_SEQUENCE
```

The student predicts per-residue Cα contact summaries where offline labels are available. The spectral model reads explicit sequence-chemistry and cross-fitted concept summaries. A frozen direct-embedding model is reported separately as a baseline. The main head fits energy in eV with an intercept, six possible groups, up to three predeclared concept interactions and a disabled latent branch. The head constrains term weights over the registered domain to keep energy positive. Explanations recompute both full sequences. Wavelength shifts are the difference of the two complete wavelength predictions. Group patching is a model intervention and may put the concept vector outside its training distribution.

Prediction reports include mean, median, family mean with global fallback, chemistry, direct embedding and strict bottleneck models. Absolute metrics use group bootstrap intervals when multiple groups are available. Shift uncertainty separates validation-group residual calibration from ensemble spread. Calibration may be unavailable with too few independent matched validation groups. The OOD field records a nearest-training edit-similarity screen with a declared threshold. It is a heuristic; empirical OOD calibration remains pending.

Use `cycle` with `--mutate` and `--second` to report an explicit WT/A/B/AB energy cycle. Use `design-experiments` with one or more `--checkpoint` values and a curated candidates CSV containing `sequence`, `mutation`, and optional `second_mutation`, `role`, and `comparison_set`. Results distinguish wavelength contrasts from energy epistasis and report between-model disagreement when multiple checkpoints are supplied. The caller supplies biological candidate selection and comparable model validation.

See [implementation status](reports/implementation_status.md) for the verified scope and inputs needed to complete the real-data research gates.

## Retinal pocket prediction

The pocket predictor scores positions in a protein sequence relative to retinal. It uses a frozen ESM-2 encoder and a small trainable head. Input positions and reported indices are **1-based** in the supplied sequence. It works independently of the spectral model.

Run the commands with the Python interpreter from the installed science environment. The first command downloads and caches the seven experimental PDB references in `configs/pocket_predictor.yaml`. Use `--offline` with already cached structures or with local mmCIF paths in the configuration.

```sh
python -m rhomax2.pocket.cli prepare
python -m rhomax2.pocket.cli train --device cuda
python -m rhomax2.pocket.cli evaluate --device cuda --output outputs/pocket/test.json
python -m rhomax2.pocket.cli predict --input sequences.fasta --device cuda --output outputs/pocket/predictions.json
python -m rhomax2.pocket.cli ui --device cuda
```

Use `--device cpu` on machines without CUDA. `predict` also accepts a CSV with a `sequence` column and an optional `id` column, or a single `--sequence`. Optional `--mc-samples 20` reports the spread across dropout draws for the MLP or CNN. This spread does not provide a calibrated confidence interval. The UI runs on loopback, accepts sequence text, FASTA, or CSV, and exports scores for all positions.

`prepare` also supports a custom reference list with `pdb`, `family`, and optional `file`, `chain`, or `ligand_chain` fields. Chain identifiers are mmCIF label asym IDs. Separate RET components are assigned by the geometry of the retinal C15–Lys NZ bond. Covalent LYR components use the PDB Chemical Component Dictionary atom naming. The target is minimum distance to the retinal carbon skeleton in the first deposited model. The 5 Å default defines positive contacts. Missing or incomplete side chains are masked and alternate conformations are resolved by occupancy. Exact duplicate sequences are reduced to the chain with the most complete labels. Different retinal states can have different contact patterns.

The train command compares a linear classifier, an MLP, and a residual CNN. The MLP and CNN also learn distance ranges and three regional scores. Frozen embeddings are cached by sequence and encoder configuration. Validation controls stopping, model selection, pocket probability calibration, and the reporting threshold. `evaluate` reports protein-level averages, an alignment baseline, contact scores with the linking Lys removed, reliability bins, and auxiliary head metrics. Entire homolog groups stay in the same split.

```sh
python -m rhomax2.pocket.cli benchmark --device cuda
python -m rhomax2.pocket.cli train --layer 16 --output outputs/pocket-layer16 --device cuda
```

`benchmark` leaves each curated family out of its own fold and saves all held-out metrics in `outputs/pocket-benchmark/metrics.json`. A single named family can be held out with `train --hold-out-family FAMILY`. Compare intermediate layers in isolated output folders with the same seed and reference list. The seven original structures are a pilot panel. Use more independent labeled structures to estimate performance and calibrate for deployment.

For spectral integration, prepare a READY package from your **measured** CSV using the existing preprocessing command, then run:

```sh
python -m rhomax2.pocket.cli spectral --ready data/training_ready/v1 --device cuda
python -m rhomax2.pocket.cli ui --spectral-model outputs/pocket/spectral.json --device cuda
```

The spectral command fits variants on shared READY splits. Every comparison uses the same held-out measurements. It excludes held-out spectral groups similar to any pocket training or validation sequence and reports absolute errors and paired mutation errors when verified pairs are available.

| Variant | Added features |
| --- | --- |
| `global_chemistry` | Baseline whole-sequence and central-region chemistry |
| `global_and_pocket` | Probability-weighted chemistry for the pocket and the available retinal regions |
| `global_pocket_distance` | Pocket features and separate weighted chemistry for predicted distances below 6 Å and from 6 to below 8 Å |
| `global_pocket_hotspots` | Pocket features and the maximum and top-three sum of proximity scores for acidic, polar, and aromatic residues in each available region |
| `global_pocket_distance_hotspots` | Both extensions |
| `pocket_plus_hydrogen_hydration` | Available pocket, distance, and hotspot features plus donor–acceptor and hydration propensities |
| `pocket_plus_charge_protonation` | Available pocket, distance, and hotspot features plus acidic–basic co-presence and reference protonation features |
| `pocket_plus_sequence_chemistry` | Both sequence chemistry additions |
| `pocket_plus_outer_shell` | Full sequence chemistry plus chemistry in the predicted 8–12 Å shell |
| `pocket_plus_volume_distribution` | Full sequence chemistry plus volume spread and the largest weighted volumes by region |
| `pocket_plus_residue_identity` | Full sequence chemistry plus hydroxyl-bearing residue, aspartate, glutamate, and histidine fractions by region |
| `pocket_plus_sequence_neighbors` | Full sequence chemistry plus chemical co-occurrence at sequence offsets of 3 and 4 |
| `pocket_plus_sequence_context` | All extensions supported by the supplied pocket checkpoint |

Each distance shell summarizes hydropathy, polarity, acidic and basic residue fractions, and volume, using the summed distance-bin probabilities as weights. A shell with less than one expected residue is treated as missing and receives the training-group mean at prediction time. The report includes shell coverage. A linear pocket checkpoint omits distance variants and applies the new sequence context features to the whole pocket.

The sequence chemistry features use the predicted whole-pocket and regional weights already available at inference. Pair scores measure weighted co-presence of two distinct residues within a predicted region. They do not assign a residue–residue distance or represent observed hydrogen bonds, waters, or salt bridges. The reference side-chain charges use independent aqueous pKa values. Reference pH 7 and the change from pH 6 to 8 are fixed descriptors that do not take the sample's pH as input or estimate pocket-specific pKa or Schiff-base protonation. Unavailable regional estimates are masked and coverage is included in the comparison report.

Sequence context features reuse the predicted region weights. Neighbor scores use the product of the two residue weights at offsets of 3 or 4 along the sequence and describe sequence proximity. Volume spread is the weighted standard deviation of tabulated residue volumes. The largest-volume feature sums the three largest volume and region-weight products. These features describe properties of the sequence and its predicted pocket. Coverage is reported for each feature.

`pocket_plus_sequence_context_mlp` takes the full named feature vector and learns a shared nonlinear energy prediction with GELU layers of widths 64, 32, and 16. The neural heads use group-weighted training, add a loss on energy shifts for verified pairs, and select the training epoch using the READY validation groups independent of the pocket model's development data. With no eligible validation groups they run the requested number of epochs. Use `spectral --epochs` to set the maximum and `spectral --seed` to repeat the comparison with another initialization.

`pocket_plus_sequence_context_attention` projects the features of each region to a 24-dimensional token. In the full registry, nine tokens represent the whole sequence, its center, the predicted pocket, the three retinal subregions, and the three distance shells. One residual block uses three self-attention heads to mix information across regions. A mean over the region tokens feeds the energy prediction. With 153 input features, the attention head has 8,833 trainable parameters and the MLP head has 12,481. The idea of tokenizing numerical features before attention comes from FT-Transformer. [Gorishniy et al., 2021](https://arxiv.org/abs/2106.11959)

The `spectral` command trains the Attention network by default. Pass `--architecture mlp` to train the MLP or `--architecture both` to fit both. When both are fitted, Attention is selected by default for prediction. The report compares the fitted heads with the matching Ridge variant, `pocket_plus_sequence_context`, on the same held-out rows and includes neural parameter counts.

Start `ui` with `--spectral-model` and select **MLP** or **Attention** under **Spectral model** before each prediction. The menu lists the networks in the loaded artifact. For `predict` and `explain`, pass `--spectral-variant mlp` or `--spectral-variant attention`. With `ui`, that flag sets the initial choice. The UI takes a sequence and an optional substitution such as `Q105L`. The spectral features reuse the pocket predictions.

For a substitution, expand **Contributions by feature** to see the features ranked by absolute contribution in eV. Both neural heads use Integrated Gradients on two paths through the spectral input. The first changes sequence chemistry while holding wild-type pocket weights fixed. The second updates the pocket weights for the mutant. The `explain` JSON gives the per-feature and group contributions and the numerical residual for each path. A single-sequence prediction attributes energy relative to the training reference. Missing feature values appear as null and use the training reference at inference. The neural heads ignore features that were constant or unavailable throughout training. [Sundararajan et al., 2017](https://arxiv.org/abs/1703.01365)

Four evaluations give a separate breakdown of the energy shift into chemistry at wild-type weights, weight change at wild-type chemistry, and their interaction. The interaction is the residual after subtracting both effects from the full predicted shift. Feature attributions describe the model on the chosen paths and can vary with the attribution reference or the handling of correlated features. The displayed wavelength shift is computed from the two complete wavelength predictions.

See [the experimental-structure pilot](reports/retinal-pocket-pilot.md) for the initial results and their limits.
