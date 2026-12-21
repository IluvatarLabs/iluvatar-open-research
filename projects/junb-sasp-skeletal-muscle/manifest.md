# Manifest — Skeletal Muscle Aging

Per-cycle record of what went into each release: community contributions incorporated, datasets added, hypotheses published, revised, or retracted, and repository structure changes.

---

## Cycle 2

**Date:** 2026-12-04  
**Status:** Major synthesis update, claim-backed repository reorganization, and clean as-run code/result rebuild

### Community contributions incorporated

None (internal multi-modal verification and external perturbation/functional benchmarking cycle; public review open via Cycle 2 PR).

### Datasets used

**64 numbered catalog rows** in [sources.md](sources.md) across **nine analysis modules** (9 atlas/genetics, 13 endothelial perturbation/benchmark, 15 human exercise/myoblast/FAP/myobundle, 14 mouse in vivo/cautionary/refuted, and 13 clinical concordance cohorts; nine rows bundle 2–3 related studies and two studies span two rows; grouped into 36 thematic catalog entries `D01`–`D36` in `manuscript/supplementary_tables.zip` `S4_verified_primary_dataset_catalog.csv`), plus five literature-only comparators. Explicit negative, inconclusive, and cautionary comparators are retained alongside positive benchmarks. Full accessions, DOIs, sample counts, deposit-vs-publication count reconciliations, and uses are documented in [sources.md](sources.md).

### Hypotheses published, revised, and retracted

7 active/updated Cycle 2 evidence cards plus **all 8 original Cycle 1 cards preserved verbatim** (title, prediction, and original Cycle 1 confidence label) with explicit current dispositions in [hypotheses.md](hypotheses.md):

- **Active & updated Cycle 2 cards (Part I):**
  1. Vascular endothelial `JUNB` coupling holds directionally across two human atlases, with modality, geography, and collinearity caveats — **Preliminary / Supported with caveats** *(refines Cycle 1 Cards 1–2; superlative retracted)*
  2. Human endothelial TF perturbations show context-dependent cytokine and matrix shifts — **Established for deposited libraries; Inconclusive for glucose attribution and aged-muscle efficacy** *(new)*
  3. Tested linear and empirical transfer models did not clear +0.01 MSE gain out of preparation; shortened GEARS and scGPT runs yielded no valid model score — **Inconclusive for the retrospective 8-study historical transfer mean (0/8 cleared `+0.01`; 5/8 individual simultaneous 95% intervals excluded `+0.01`); No valid model score for the shortened GEARS and scGPT attempt (collapsed/undertrained fits); Open for stock-recipe GEARS, scGPT, CPA, and muscle screens** *(new)*
  4. Inflammatory RNA direction alone is unresolved as a surrogate for human muscle repair or contractile force — **Unresolved / Inconclusive for general surrogate validity** *(new)*
  5. Structural markers, cell viability, and clinical endpoints can diverge within individuals — **Preliminary / Supported with caveats for audited human series; prevalence inconclusive and retrospective 10% threshold unvalidated** *(new)*
  6. Human stromal perturbations link FAP matrix signals to myogenesis, with technical-replicate and disease-context limits — **Preliminary for human FAP C1q (mouse `GSE309478` concordant in direction while strict joint 9/9 unmet); Unvalidated / Inconclusive for `COL6A3` halfway recovery and aged-human efficacy** *(new)*
  7. Preclinical aged-mouse interventions establish separate-cohort functional benchmarks — **Established for measured cohort arithmetic; Inconclusive for population-wide joint recovery** *(new)*
- **Preserved Cycle 1 cards (Part II — all 8 reproduced verbatim from Cycle 1 commit `6929e52`):**
  - Cycle 1 Card 1 (Vascular endothelial SASP coupling; Cycle 1 Strong) — **Refined** (superlative & BML-260 lead retracted; see Cycle 2 Card 1).
  - Cycle 1 Card 2 (Three-compartment regulatory model; Cycle 1 Strong / High) — **Refined / Partially Refuted** (Kedlian FAP `CEBPB` −0.133; 36.8% zero cross-compartment target overlap).
  - Cycle 1 Card 3 (`KLF10` TGF-β bystander; Cycle 1 Strong) — **Inconclusive / Reclassified** (downgraded from Strong; data cannot assign causal driver or bystander role).
  - Cycle 1 Card 4 (Two vascular-to-FAP paracrine axes; Cycle 1 High) — **Unvalidated cross-sectional observation** (ANGPT2/Tie2 therapeutic claim retracted).
  - Cycle 1 Card 5 (FAP growth-factor compensation; Cycle 1 Moderate) — **Awaiting validation / Unvalidated cross-sectional observation** (`FGF7`/`HGF` did not clear BH FDR, q = 0.177).
  - Cycle 1 Card 6 (CDK4/6 satellite-cell safety; Cycle 1 Moderate) — **Refuted / Retracted**.
  - Cycle 1 Card 7 (JNK/AP-1/CDKN1A hierarchy; Cycle 1 Moderate) — **Refuted / Retracted** (cross-sectional collinearity on alternate 12-gene panel; internal sequence follow-up also confirmed canonical `Ala254`/`Pro254` rather than `Thr254`).
  - Cycle 1 Card 8 (BML-260 + ANGPT2 combination; Cycle 1 Moderate) — **Refuted / Retracted** (Lee SH et al. 2025, PMID 40263624).

### Repository reorganization & as-run provenance

- Replaced the 21 Cycle 1 directories in `code/` and `results/` (archived under GitHub tag `junb-sasp-skeletal-muscle/cycle-1` on Cycle 1 commit `6929e52`) with **nine thematic modules** (`01_` through `09_`) holding **137 scripts** (`136` Python, `1` R) in `code/` and **151 result files** (`108` JSON, `43` CSV) in `results/` with 1-to-1 folder parity documented in [code/README.md](code/README.md).
- Published claim-backing files plus explicit negative, refuted, inconclusive, and cautionary comparators: FUSION v6 endothelial eQTLs (`fusion_endothelial_eqtl`), adult-mouse `Junb` RNAi arrays (`junb_reduction_muscle_arrays`, `GSE18664`), mouse C1q FAP RNA-seq (`mouse_c1q_fap_rna`, `GSE309478`), older human myobundle tomatidine (`tomatidine_older_myobundle_cytokine_rna`, `GSE296683`), aged-mouse/human HSF1 (`hsf1_aged_grip_fibrosis_human_marker`, `GSE111017`), early-life mouse swimming (`early_life_swim_late_strength_matrix`), and aged-mouse UA-30 `Col1a1` RNA (`ua30_aged_col1a1_rna`, `GSE341601`). Also restored all Cycle 1 result files backing cited numbers into Module 01, archived the shortened GEARS/scGPT attempt (`standard_model_*` + `standard_model_gears_scgpt_results.json`, no valid model score) in Module 03, and restored Sarto 10-day lower-limb unloading (`unloading_ten_day_junb*`, `GSE211204`) into Module 04. The archival `standard_model_gears_scgpt_results.json` retains pre-audit scorer `decision: "REFUTED"` and post-hoc `oracle_rescaling_ceiling` keys that are superseded as invalid (`no valid model score`).
- Rebuilt the 137 scripts and 151 result files directly from the internal originals for as-run inspection: only private infrastructure paths and internal review comments/docstrings were stripped from scripts (leaving executed logic unchanged and verified programmatically against originals), and all measured values were preserved. Four undefined influence diagnostics in Module 01 use JSON `null` instead of `NaN`. One script (`09_genetics_and_physical_assay_design/junb_ala254_pro254_sequence_audit.py`) was withheld because it queried internal state; its canonical UniProt `Ala254`/`Pro254` sequence-audit result JSON (`junb_ala254_pro254_sequence_results.json`) is shipped in Module 09.
- In Module 01 the archived vascular comparison value of 0.9262 counted `PLAU` twice and omitted `PLAUR`. With the same 12 genes, the correlation was 0.9213 including `IL6`⁺ venular cells and 0.9287 excluding them. The archived `JUNB has independent signal` labels also misread the interval endpoints. After adjustment for `CDKN1A`, both vascular and muscle stem cell intervals include zero. See [code notes](code/README.md).
- Added the concise downloadable full manuscript PDF at [manuscript/junb-sasp-skeletal-muscle.pdf](manuscript/junb-sasp-skeletal-muscle.pdf) and updated publication figures in `figures/`.
- Corrected bibliographic and accession records in [sources.md](sources.md) (BML-260 Lee SH et al. 2025; Fan et al. 2026; Lavin, Dungan, and Nolt co-author lists; Muraine and Varshney volume/pages; `GSE87554` attributed to GEO submitters Xu, Jin, Ashton & Myers 2016 rather than Shen & Stanger; `GSE264285` explicitly separated as 5 younger RNA-seq donors aged 18–34 disjoint from the 3 older imaging lines).

### Key limitations acknowledged

- **Atlas confounding and motif pruning:** Primary muscle-atlas associations remain cross-sectional with overlapping country, muscle, and technology structure; pySCENIC cisTarget motif pruning was non-functional, so module scores reflect unpruned co-expression rather than verified binding.
- **Shortened deep perturbation attempt yielded no valid model score:** In a single shortened, subsampled training pass per model on `GSE210681` (GEARS: 8 epochs × 25 cells/perturbation, ~12% of the published 20-epoch full-data recipe; scGPT: 5 epochs × 12 cells/perturbation, ~5% of the published 15-epoch tutorial), all six GEARS checkpoints produced identical outputs across probes. Only one scGPT checkpoint was probed for specificity and its non-target predictions were nearly invariant. The five-study upper bounds for the models and their amplitude-matched Gaussian noise fell on the same side of +0.01 in each comparison. Without a working within-screen positive control, this attempt yields **no valid model score** and cannot separate model limits from undertraining. Stock-recipe benchmarking (GEARS, scGPT, CPA, and muscle-specific perturbation screens) remains **Open**.
- **Unlinked donor keys and separate cohorts:** Several external datasets lack donor or well linkage across assays (Muraine OPMD FAP `COL6A3` siRNA technical replicates; Lee rMETRNL separate day-5 histology and day-14 force cohorts; Conte DM1 unlinked staining and apoptosis panels; Mahmassani anonymous fusion traces; Parafati pooled myobundle chips).
- **No direct human muscle repair-plus-drift perturbation:** None of the human skeletal-muscle perturbation datasets reviewed here jointly measures specific contractile force and deposited/cross-linked collagen in the same aged donors.

### Open questions for the community

5 concrete experimental and computational validation targets listed on the [project page](https://iluvatarlabs.com/public-corpus/junb-sasp-skeletal-muscle/#open-questions-for-the-community) and in [manuscript/junb-sasp-skeletal-muscle.pdf](manuscript/junb-sasp-skeletal-muscle.pdf).

---

## Cycle 1

**Date:** 2026-05-15  
**Status:** Initial publication (archived under GitHub tag `junb-sasp-skeletal-muscle/cycle-1`)

### Community contributions incorporated

None (initial cycle).

### Datasets used

- Human Muscle Ageing Cell Atlas (Lai et al. 2024; raw CNGBdb `CNP0004394`, `CNP0004395`, `CNP0004494`, and `CNP0004495`, processed NGDC `OMIX004308`): 31 biopsy participants aged 15–99. The paper reports 387,444 cells and nuclei from 22 individuals after quality control. Our vascular RNA analysis used 23 sample labels of which 22 match the published donor inventory.
- Human Skeletal Muscle Aging Atlas (Kedlian et al. 2024; ArrayExpress `E-MTAB-13874` / CELLxGENE): 90,902 cells and 92,259 nuclei, 17 donors total (12 donors for endothelial and fibroblast replication)
- GTEx v8 bulk muscle (n = 803)
- OneK1K single-cell eQTL (n = 982)
- Open Targets Genetics Portal

Full provenance in [sources.md](sources.md).

### Hypotheses published

8 hypotheses preserved verbatim in Part II of [hypotheses.md](hypotheses.md) with their Cycle 2 dispositions:

1. Vascular JUNB–SASP dominance — Refined in Cycle 2
2. Three-compartment regulatory model — Refined / Partially Refuted in Cycle 2
3. `KLF10` TGF-β bystander — Reclassified as Inconclusive in Cycle 2
4. Two vascular-to-FAP paracrine axes — Unvalidated cross-sectional observation (therapeutic claim retracted)
5. FAP growth factor compensation inadequate — Awaiting validation (caveated)
6. CDK4/6 satellite-cell safety — Refuted / Retracted in Cycle 2
7. JNK/AP-1/CDKN1A hierarchy — Refuted / Retracted in Cycle 2
8. BML-260 + ANGPT2 blockade combination — Refuted / Retracted in Cycle 2

### Key limitations acknowledged

- All findings are correlational. Causal validation requires perturbation in primary human cells.
- pySCENIC cisTarget motif pruning was non-functional. Module-level claims use unpruned co-expression modules only and await motif validation.
- Country of origin (China vs. Spain) is a dominant confound in Lai et al., exceeding the marginal age correlation.
- Cross-atlas replication (Kedlian et al.) is directionally concordant with wide confidence intervals at n = 12 donors.
- Cross-species AP-1 polarity was not conserved across all compartments in Tabula Muris Senis.
