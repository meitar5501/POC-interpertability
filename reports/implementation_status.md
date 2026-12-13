# Implementation and research status

The synthetic integration path covers normalized measurements, reconciled homology groups, mock structural supervision, masked concept tables, a relocatable READY package, fitting, evaluation, sequence-only inference, and mutation explanation. The deterministic English and Hebrew templates abstain from naming a molecular mechanism. Toy measurements and structures are integration fixtures. No empirical spectral or mechanistic finding is reported.

| Work | Current status |
| --- | --- |
| P0–P1 data and preprocessing | Verified with the two-column fixture in both JSONL and Parquet; baseline reports agreed. MMseqs2, real PDB/mmCIF inputs and local ColabFold still require their optional dependencies and representative inputs. |
| P2 baselines | Toy execution covers naive, family, physicochemical, direct embedding and known-concept regressors. Frozen ESM-2 code requires a pinned locally available model. An aligned-property baseline needs a validated alignment. |
| P3–P4 teacher and head | Train-only frozen Cα student, grouped cross-fitting, a positive additive head, paired fitting when verified pairs are available, and exact energy accounting. Independent structure and mutation-contrast fidelity are pending. |
| P5 audits | Closure, matched replacement where labels exist, coarsening, sign randomization, and intervention diagnostics are available. Teacher sensitivity, residual and nuisance controls, comparable-model identifiability and reliability-versus-coverage remain to be completed. |
| P6 experiments | Explicit candidate ranking and energy cycles are available. Distinct within-WT, within-family and external-assay benchmarks, rescue validation and experimental falsification need additional implementation and verified inputs. |
| P7 discovery | Optional and deferred. |
| P8 explanation | Typed evidence ledger and deterministic EN/HE prototype. Named mechanisms remain gated. |

Provide the real sequence/peak CSV and available provenance, including verified WT/mutant relations and assay conditions. The structure pilot also needs a pinned frozen ESM-2 checkpoint, representative WT/mutant PDB or AF/ColabFold files and provenance, and GPU/VRAM, storage and local MSA details if structure generation is desired. Independent measured structural or concept contrasts, assay-matched spectra and complete double-mutant cycles are needed before drawing mechanistic conclusions.

The requested dataset, teacher, baseline, concept, leakage, explanation and model-card reports are generated under the selected `--reports` directory for a run. Their contents depend on the available inputs and are identified as synthetic when generated from the fixture.
