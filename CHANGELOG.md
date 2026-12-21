# Changelog

## [2.2.1] - 2026-12-19
### Fixed
- **P0-1 (Standalone package & CLI verification):** Upgraded `cellperturb-audit verify-paper` to verify strictly in-repo manifests by default (`7/7` frozen predictions, `26/26` Stage-2 decoders, `V2_2_ARTIFACTS_SHA256.json`, and `Tables S14–S19`), with `--check-external-v211` for external `v2.1.1` archive verification (`18/18`). Added default `--greedy-json` / `--temp07-json` paths to `analyze_a3_gpu_results.py`, and ensured the `v2.2.1` review ZIP includes all required in-repo files (`01_environment/`, `05_references/`, `08_predictions/run_logs/nb03_v1/cellgemma_kg_genes.json`, and `09_analysis/` excluding the 6 companion NPZs) for standalone Mode-A reproduction.
- **P0-2 (`model_recovery_fraction()` sign inversion):** Guarded `denom <= 1e-12` (instead of `abs(denom) <= 1e-12`) in `src/cellperturb_audit/calibrated.py`, preventing negative `D01` positive-control `wR^2 = -0.6285` from inverting into spurious positive recovery percentages. Added regression tests in `12_tests/test_cellperturb_audit_package.py`.
- **P0-3 (`Table S18` bracketed CIs & full 52-row decoder output):** Changed `ca_l2_raw_ci95_{lo,hi}` and `ca_l2_z_ci95_{lo,hi}` in `Table S18` from zero-centered offsets (`CA - 0.50`) to absolute bracketed intervals `[CA_lo, CA_hi]`, emitted JSON `null` for non-finite `drf`/`recovery`, and exported all 52 individual `CellGemma_dec_*` rows (`13 x 4`) into `Table S18.tsv`.
- **P0-4 (Declarations):** Restored `Ethics Approval and Consent to Participate` in `Manuscript.md` and restored self-funded compute-cost disclosure (`USD 9.86` A100 + free Kaggle T4) in Funding.
- **P1-1 (`Table S14` strict per-donor LODO `D01`):** Switched `run_a2_framework_validation.py` from 4-donor-averaged `dev_sd` to strict per-donor 3-donor LODO `dev_sd` per 60-row donor block on `D01`, aligning `Table S14` with `Table S12`.
- **P1-2..P1-6 & P2:** Disclosed deterministic `STOPPED_WALL_CAP` (`n = 24` paired vs locked `n = 36` sealed R5 in `Table S17`); synced `References.bib` to **41** exact entries matching `[1]–[41]` (added `choi2026auditcellv1` and `smyth2004linear`, removed 4 uncited orphans); reconciled `17,780` vs `17,887` PIE shared genes in `D01`; described the fixed-prior (`d0 = 4`) median-variance moderated *t*-test accurately citing Smyth (2004); trimmed Abstract to ~290 words; polished Figure 6B/6D legends and panel labels; updated `Manuscript.md` image links to `Figures/Figure%20X.png`; standardized companion archive name to `CellPerturb-Audit-Experimental-Data-NPZ-v2.1.1.zip`.

## [2.2.0] - 2026-12-19
### Added
- **Installable model-agnostic toolkit & CLI (`cellperturb-audit`):** Added `pyproject.toml` (MIT license) and `src/cellperturb_audit/` exposing Layers 1–4, `C1–C6` calibration controls, canonical autoregressive defect parsing, Systema-style centroid accuracy, DEG-weighted calibrated metrics & DRF, donor-level moderated-*t* DE auditing, JSON/Markdown Reliability Audit Cards, and `verify-paper` offline integrity checks.
- **Stage A0 (`A0_v211_freeze/`):** Verified 18/18 locked `v2.1.1` files and 7/7 frozen predictions bit-identical prior to post-confirmatory extensions.
- **Stage A1 (`A1_novelty_audit/`):** Audited 6 core anchors and 28 additional 2013–2026 studies/preprints; integrated concurrent `AuditCell V1/V2` (Dec 2026), `CAR-CellGemma` (Dec 2026), `Systema` (*Nat Biotechnol* 2026), and Miller et al. calibrated metrics (*Nat Biotechnol* Oct 2026).
- **Stage A2 (`Table S14`):** Six positive/negative framework validation controls (`C1–C6`) across all 4 cohort arms with 24 automated pytest invariants.
- **Stage A3-CPU (`Tables S15, S16, S19`):** Information-access-matched Ridge controls (`ShufTrain`, `AggTop50SD`, zero-shot cross-cohort transfers), 4-donor replicate-aware CD4+ T-cell moderated-*t* DE sensitivity (`n=3,157`), and mechanistic sparse-tail/downregulation-prior dissection of PIE's conditional `log2FC` reversal.
- **Stage A3-GPU (`Table S17`):** 24 outcome-blind paired full-8,192-token greedy (`T=0.0`) vs sampled (`T=0.7`, seed 42) sealed R5 runs on matched `2× Tesla T4` (emulated BF16, `bs=2`).
- **Stage A3-Calibrated Bridge (`Table S18`):** Systema-style perturbation-centered Centroid Accuracy (`CA/PDS` under L1, L2, cosine; raw & `z`-scored), DEG-weighted calibrated metrics (`WMSE`, `wR^2_delta`, weighted cosine), and biological cross-donor LODO / interpolated-duplicate Dynamic Range Fraction (`DRF`) across all models and all 13 bundled Google Stage-2 decoders.
- **Stage B1–B2 (`17_pci_mcb_submission_v2.2/`):** Reframed manuscript with `Figure 6`, updated `Graphic Abstract`, 43 live-verified references, `PCI_MCB_Cover_Note.md`, and `BIORXIV_AND_ZENODO_UPLOAD_CHECKLIST.md` targeting *Peer Community in Mathematical & Computational Biology* (Diamond OA, $0 APC).

## [2.1.1] - 2026-12-11
- Finalized `v2.1.1` confirmatory audit package with offline 13-decoder recomputation (`nb48`), CellGemma-specific `z`-scored pure-rank null, target-cluster pathway CIs, and verified 7/7 frozen prediction hashes.

## [0.1.0-phase0] - 2026-12-03
- Initialized CellPerturb-Audit repository structure and Phase 0 feasibility audits.
