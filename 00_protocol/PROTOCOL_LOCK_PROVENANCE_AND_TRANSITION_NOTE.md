# Protocol v1.4 Historical Lock Provenance, Transition Report, and Terminology Clarification

This note accompanies the **unmodified historical pre-unblinding lock manifest** (`00_protocol/PROTOCOL_V1_4_LOCK_MANIFEST.json`, created `2026-12-03T20:13:17Z` prior to any access to held-out custodian ground truth) and reconciles every locked artifact through release **v2.1.1**.

---

## 1. Registration Terminology Clarification (No Silent Edits to Historical Files)

To preserve historical fidelity, `00_protocol/research_protocol_v1.4.md` and `00_protocol/statistical_analysis_plan_v1.4.md` are retained **byte-for-byte unchanged** from their `2026-12-03` pre-unblinding lock. Those historical documents contain phrases such as `"LOCKED & REGISTERED"` and `"Pre-registered independent methodological audit"`.

**Clarification:** Those phrases denote a **prospectively specified and locally version-locked protocol** (cryptographically checksummed in `PROTOCOL_V1_4_LOCK_MANIFEST.json` prior to model inference and ground-truth unblinding). **No external public registry preregistration (e.g., OSF or ClinicalTrials.gov) is claimed.**

---

## 2. Complete Artifact-by-Artifact Hash Reconciliation (`20 / 20` Locked Artifacts)

In `v2.1.1`, the anonymous archive builder preserves exact original byte sequences (`CRLF` line endings) for all text files requiring zero redaction. As a result, **`19 / 20` historically locked artifacts match `PROTOCOL_V1_4_LOCK_MANIFEST.json` 100% bit-for-bit** across BOTH the attributed public Zenodo release and the anonymized reviewer twin (resolving the five line-ending-only `CRLF -> LF` hash shifts observed in the earlier `v2.0` anonymous ZIP).

| # | Locked Artifact Path | Historical Lock SHA256 (`2026-12-03`) | `v2.1.1` SHA256 (Public & Anon) | Status & Explanation |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `00_protocol/research_protocol_v1.4.md` | `8b65edf0c4700011...5e904629c` | **Exact match** | Bit-identical; zero content or scientific changes. |
| 2 | `00_protocol/statistical_analysis_plan_v1.4.md` | `475b0502deb191b2...755a5db57f` | **Exact match** | Bit-identical; zero content or scientific changes. |
| 3 | `04_splits/gse273677_locked_splits.tsv` | `3de83349fb58a2a9...a608b7fa4` | **Exact match** | Bit-identical. |
| 4 | `09_analysis/cohort_gse327644/gse327644_locked_splits.tsv` | `c447a73ef4514db0...86d9a7378` | **Exact match** | Bit-identical. |
| 5 | `09_analysis/cohort_gse314342_v12/gse314342_v12_outcome_blind_splits.tsv` | `96a71b2dbaf8c5eb...216e10fbaa` | **Exact match** | Bit-identical. |
| 6 | `04_splits/gse314342_v13_frozen_60_blind_targets.tsv` | `938efe5c009a8909...056244b5e8` | **Exact match** | Bit-identical; zero content changes. |
| 7 | `04_splits/stage_c_s2_frozen_100_stress_curve_conditions.tsv` | `7cb511fa7da81f86...c44263f945` | **Exact match** | Bit-identical; zero content changes. |
| 8 | `04_splits/stage_c_s2_executable_job_manifest_1592.tsv` | `27abad1f7a707389...8aae2b09c0` | **Exact match** | Bit-identical; zero content changes. |
| 9 | `05_references/pie_native_r0_replogle_nadig_mpc.npz` | `76ff1d1b...` *(full hash in manifest)* | **Exact match** | Bit-identical. |
| 10–12 | `09_analysis/stage_c_inputs/stage_c_gse{273677,327644,314342}_inputs_LEAKAGE_FREE.npz` | `60e30331...`, `35e6ba38...`, `99120aa5...` | **Exact match** *(in companion NPZ ZIP)* | All 6 constituent `.npz` files are 100% bit-identical from `v1.5`/`v1.6` through `v2.1.1` (outer ZIP container repackaged once at `v1.8` solely to rename `NPZ_BUNDLE_SHA256.tsv` to `NPZ-BUNDLE-SHA256.tsv`, container SHA256 `fc3f8147...` -> `9bc200e1...`, and byte-identical from `v1.8` through `v2.1.1`). |
| 13–15 | `09_analysis/stage_c_inputs/stage_c_gse{273677,327644,314342}_assembly_lineage.json` | *(in manifest)* | **Exact match** | Bit-identical. |
| 16 | `07_src/evaluation/stage_c_stats.py` | *(in manifest)* | **Exact match** | Bit-identical. |
| 17 | `07_src/cellgemma/modal_stage_c_runner.py` | *(in manifest)* | **Exact match** | Bit-identical. |
| 18 | `07_src/comparators/modal_stage_c_pie_state_runner.py` | *(in manifest)* | **Exact match** | Bit-identical. |
| 19 | `08_predictions/raw/stage_c1_dev_smoke_verified.json` | *(in manifest)* | **Exact match** | Bit-identical. |
| **20** | **`07_src/evaluation/evaluate_stage_c_confirmatory.py`** | `bdd191e39e455ad6a6be16aaf9343cb2fbbd1ead50f98012eef4ceb5bd7a0445` | `f2507c1f32c9088b89f52a81201e9a3df70be979a9b816d6854b0af887c96283` | **Documented post-unblinding bugfix (`v1.9.0`, Section 3 below).** |

---

## 3. Single Intentional Post-Unblinding Code Amendment (`evaluate_stage_c_confirmatory.py`)

Following an independent second-depth code audit after unblinding (`v1.9.0`), **only one locked script** (`07_src/evaluation/evaluate_stage_c_confirmatory.py`, mirrored identically in `07_src/evaluation/evaluate_stage_c_portable.py`) was updated to fix two secondary-arm bugs and one local-path portability bug:

1. **Secondary STATE scale bugfix (`P0-3`):** `modal_stage_c_pie_state_runner.py` feeds per-cell `log1p(CP10k)` controls (`mpc` scale) into pretrained STATE (`zeroshot/k562`) and predicts `mpc` deltas, whereas the original evaluator scored STATE against pseudobulk `obs_delta_pb` with unclipped `B02_R0`. Updated `eval_state_cohort_complete` to score STATE on its native `mpc` scale against clipped `B02_R0_native_mpc` and `B03_R5_mpc`, while retaining clipped `pb` results under `pb_sensitivity_clipped_refs`.
2. **Secondary Track B development-calibration bugfix (`P1-2`):** Fixed `D01` Track B dev-calibration so each held-out donor (`D1`–`D4`) uses strictly its own 3-donor LODO `dev3_pb_holdout_{donor}` residuals (previously applied `D1`'s residual distribution across all 4 donors), and fixed `D02_Pooled` Track B so `Ctrl` and `LPS` rows calibrate against state-matched `dev_delta_pb_{Ctrl,LPS}` (previously used `Ctrl`-only).
3. **Portability cleanup (`P2-3`):** Replaced a hardcoded local output path with relative `ROOT / "09_analysis" / "stage_c_confirmatory_results"`.

**Scientific Integrity Guarantee:**
- **Zero** frozen prediction files (`PREDICTION_FREEZE_SHA256.json`: `7 / 7` exact SHA256 match), **zero** splits, **zero** prompts, and **zero** experimental input/ground-truth NPZ arrays were modified.
- **Zero** primary Layer 2 `SP@50` results (`Family A`) changed.
- Re-running `evaluate_stage_c_portable.py` cleanly offline reproduces all **4,175 / 4,175** numeric leaves of the updated confirmatory JSON (`max_abs_diff = 0.0`).
