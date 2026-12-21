# CellPerturb-Audit (`v2.2.1`)

**CellPerturb-Audit: A Validated Four-Layer Framework and Reliability Audit of Cellular Perturbation Models Across External Human Perturb-seq Cohorts**

- **Authors:** Rashid Kadayil\* (ORCID: `0009-0009-6398-4557`, `rashidmstar@pondiuni.ac.in`), Sivaranjani Chanemougame (ORCID: `0009-0005-2014-5439`, `sivaranjanick4763@pondiuni.ac.in`) — Department of Biotechnology, Pondicherry University, Puducherry, 605014, India
- **Target Venue:** *Peer Community in Mathematical & Computational Biology* (PCI MCB) → *Peer Community Journal* (Diamond OA, \$0 APC)
- **Repository & Archive:** GitHub: https://github.com/Rashidmstar12/CellPerturb-Audit | Zenodo DOI: https://doi.org/10.5281/zenodo.25444253
- **License:** MIT (code); CC BY 4.0 (original tables, figures, and documentation); Apache 2.0 attribution retained for bundled Google Stage-2 decoders (`THIRD_PARTY_NOTICES.md`)

---

## Quickstart: Install & Run the Model-Agnostic Toolkit

`cellperturb-audit` (`src/cellperturb_audit/`) packages the validated four-layer audit framework as an installable, model-agnostic Python library and CLI usable on **any** perturbation predictor:

```bash
pip install -e .                    # Core CPU dependencies: numpy, scipy, pandas, scikit-learn
cellperturb-audit --help
```

### CLI Commands

```bash
# 1. Audit any model's predictions (.npz or .json) against an external cohort (.npz)
cellperturb-audit audit \
  --dataset cohort.npz \
  --predictions model_preds.npz \
  --model-name MyModel \
  --out audit_out/ \
  --with-controls

# 2. Run the six positive/negative framework validation controls (C1-C6) on any dataset
cellperturb-audit validate-controls --dataset cohort.npz --out controls_out/

# 3. Audit autoregressive signed-gene outputs (+GENE / -GENE) for truncation, contradictions, loops & mode collapse
cellperturb-audit parse-text --input generations.json --genes genes.txt --out text_audit/

# 4. Verify in-repo frozen SHA256 hashes, 13 decoders, v2.2.1 manifest & Tables S14-S19 offline
#    - On the full Zenodo release archive (includes 08_predictions/): exits 0.
#    - On a lean GitHub source clone (omits 08_predictions/): exits 1 until 08_predictions/
#      is copied from the Zenodo release archive (see below).
cellperturb-audit verify-paper --repo-root .
```

### Automated Test Suite

```bash
python -m pytest -q
python -m pytest 16_v2.2_revision/A2_framework_validation/test_a2_framework_controls.py \
                 16_v2.2_revision/A3_calibrated_bridge/test_a3_calibrated_bridge.py -q
```

---

## Study Overview & Repository Layout

CellPerturb-Audit evaluates three perturbation prediction architectures — **CellGemma-E4B** (`google/cellgemma-e4b@6212145e`), **PIE** (`arc-pie 1.0.1@f6da9607`), and **STATE** (`SE-600M` + Replogle checkpoints) — across **249 held-out perturbation targets (596 pairs)** in three non-cancer human Perturb-seq cohorts:

| Cohort | GEO Accession | Modality & Design | Held-Out Targets / Pairs |
| :--- | :--- | :--- | :---: |
| EndoC-βH1 pancreatic beta-cell line | `GSE273677` | CRISPRi (GWAS & RQC libraries) | 22 / 22 |
| Primary human CD4+ T cells (4 donors) | `GSE314342` | CRISPRi, leave-one-donor-out (LODO) | 60 / 240 |
| Primary human CD14+ macrophages (Ctrl, LPS) | `GSE327644` | CRISPR-Cas9 KO (cross-modality arm) | 167 / 334 |

### Key Directories

- `src/cellperturb_audit/` — Installable, model-agnostic four-layer audit package & CLI (`pyproject.toml`)
- `THIRD-PARTY-LICENSES/` — Bundled `APACHE-2.0.txt` and `CC-BY-4.0-NOTICE.txt` license texts referenced by `THIRD_PARTY_NOTICES.md`
- `00_protocol/` — Prospectively specified, locally version-locked protocol & SAP (`PROTOCOL_V1_4_LOCK_MANIFEST.json`, not externally preregistered)
- `04_splits/` — Target-disjoint confirmatory split manifests (immutable)
- `05_references/` — Leakage-free references & all 13 bundled Apache-2.0 official Google Stage-2 decoders
- `07_src/` — Original confirmatory evaluation pipelines & model runners (`baselines/`, `cellgemma/`, `comparators/`, `evaluation/`, `build_stage_c_s2_manifest_1592.py`)
- `08_predictions/stage_c_s2_frozen/` — Pre-unblinding SHA256-locked frozen predictions (1,592 CellGemma, 596 PIE, STATE; **Zenodo release archive only**, omitted from the lightweight GitHub repo)
- `12_tests/` — Automated pytest suite (data integrity, leakage, parity, and package invariants)
- `16_v2.2_revision/` — Post-confirmatory `v2.2.1` extensions (`A2_framework_validation` `Table S14`, `A3_cpu_robustness` `Tables S15–S16 & S19`, `A3_gpu_matched` `Table S17`, `A3_calibrated_bridge` `Table S18`, `A4_verification/V2_2_ARTIFACTS_SHA256.json`, `B1_figures`, `B1_manuscript`)
- `17_pci_mcb_submission_v2.2/` — Open-review PCI MCB / bioRxiv submission package (`Manuscript.{md,docx,pdf}` [`.docx`/`.pdf` in Zenodo archive], `Supplementary Material.{md,docx,pdf}`, `Figures/Figure 1–6`, `Graphic Abstract`, `Supplementary Tables/S1–S19.tsv`, `References.bib`)

### Retrieving Zenodo Data for Full Offline Reproduction from GitHub

If you cloned the lightweight **GitHub** repository (which omits large binary `.npz` files and frozen prediction archives), download the two Zenodo deposit files from https://doi.org/10.5281/zenodo.25444253 to run full offline verification and reproduction:

1. Extract `08_predictions/` from `CellPerturb-Audit-v2.2.1-Zenodo-Clean-Release.zip` into the repository root so `cellperturb-audit verify-paper --repo-root .` exits `0` (`7/7` frozen predictions, `26/26` decoders, `21/21` `v2.2.1` artifacts, `6/6` tables `S14–S19`).
2. Extract the 6 derived `.npz` matrices from `CellPerturb-Audit-Experimental-Data-NPZ-v2.1.1.zip` into `09_analysis/stage_c_inputs/` to run the complete offline `pytest` suite and evaluation scripts.

### Companion Experimental Matrices Archive Note

Complete offline CPU reproduction of confirmatory evaluation tables requires both (1) this code-and-prediction archive and (2) the companion derived experimental summary matrices archive (`CellPerturb-Audit-Experimental-Data-NPZ-v2.1.1.zip`, containing the 6 derived NPZ files). The **6 constituent NPZ matrices remain byte-identical** across `v1.6–v2.2.1`; differences between the historical `v1.6` ZIP container SHA256 (`fc3f81471e1a5b67...`) and the repackaged archive SHA256 (`9bc200e1afea830b...`) reflect container repackaging/manifest addition, not altered experimental data.
