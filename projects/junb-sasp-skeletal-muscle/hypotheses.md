# Hypotheses — Skeletal Muscle Aging

Each card is a specific, testable hypothesis from this project's Cycle 2 synthesis, paired with explicit confidence classifications that match the underlying evidence boundaries. **Part I (Cards 1–7)** presents the seven active and updated Cycle 2 evidence domains. **Part II (Cycle 1 Cards 1–8)** preserves every original Cycle 1 card verbatim (title, prediction, and original Cycle 1 confidence label from commit `6929e52`) alongside its current Cycle 2 disposition (`Refined`, `Inconclusive / Reclassified`, `Unvalidated cross-sectional observation`, or `Refuted / Retracted`) so no prior prediction is silently altered or removed. "Contribute" links open a pre-filled GitHub issue.

Full narrative findings, figures, and open questions: [project page on the Public Corpus website](https://iluvatarlabs.com/public-corpus/junb-sasp-skeletal-muscle/) and [full manuscript PDF](manuscript/junb-sasp-skeletal-muscle.pdf).

---

## Part I — Active & Updated Cycle 2 Cards (1–7)

### 1. Vascular endothelial JUNB coupling holds directionally across two human atlases, with modality, geography, and collinearity caveats *(Refines Cycle 1 Cards 1–2)*

**Prediction:** Equally weighted sample- or donor-level `JUNB` expression tracks a 12-gene senescence-associated secretory phenotype (SASP) transcript score in human skeletal-muscle vascular endothelium across independent single-cell atlases, whereas fibro-adipogenic progenitor (FAP) `JUNB` shows wide, unconfirmed donor-level uncertainty and `KLF10` cannot be assigned a causal driver or bystander role from cross-sectional data alone.

**Evidence:** In the Lai Human Muscle Ageing Cell Atlas (`CNP0004394`, `CNP0004395`, `CNP0004494`, and `CNP0004495` / `OMIX004308`; 31 biopsy participants, 22 individuals reported after quality control, 23 distinct vascular RNA sample labels, of which 22 match the donor inventory), vascular endothelial `JUNB` (16,157 capillary, arterial, and venous cells after excluding `IL6`⁺ venular endothelium) correlates with the canonical 12-gene SASP score at ρ = 0.929 (95% Fisher-z CI 0.837–0.970, n = 23; pySCENIC unpruned co-expression-module AUCell ρ = 0.923; SenMayo 120-gene clean AUCell ρ = 0.857). This is comparable to Lai MuSC `JUNB` (ρ = 0.934, 95% CI 0.848–0.972, n = 23). Including `IL6`⁺ venular cells yields ρ = 0.9213. In the analysis excluding these cells, the minimum leave-one-sample-out ρ is 0.9185, and vascular `JUNB` correlates with `CDKN1A` (ρ = 0.9154 on the `IL6`-excluded subset; 0.927 on the partial-correlation panel) alongside activation markers (`ICAM1` 0.8544, `VCAM1` 0.7753, `SELE` 0.7702). Replacing first-observation technology coding with measured nuclear fraction (jointly adjusting for age and sex on an alternate 12-gene score) lowers vascular `JUNB` from 0.912 to 0.824 (MuSC 0.513 → 0.388; FAP +0.032 → −0.296). Restricting to 3,771 endothelial nuclei across 13 age-confirmed older labels yields pooled ρ = 0.787 (95% CI 0.416–0.933; within-China ρ = 0.464, n = 7; within-Spain ρ = 0.551, n = 6; both within-country intervals span zero, and pooled vascular `JUNB` tracks country at ρ = 0.626 vs. age at ρ = 0.042). In the independent Kedlian intercostal atlas (ArrayExpress `E-MTAB-13874`; n = 12 endothelial donors, 8,839 cells), endothelial `JUNB` replicates directionally across three panel definitions on identical donors: canonical 12-gene ρ = 0.720 (rank 2 in endothelium; 95% CI 0.250–0.916), original 11-gene ρ = 0.643 (95% CI 0.110–0.889), and z-scored 12-gene ρ = 0.776 (BH q = 0.071 across 114 factors; none cleared 5% FDR). The estimated FAP `JUNB` associations are imprecise, with ρ = −0.014 (95% CI −0.433 to +0.410, n = 22) in Lai (33,001 FAP subtype cells + 7,388 tenocytes = 40,389 observations; `RUNX2`⁺ subtype cell-level ρ = 0.086, n = 623) and ρ = 0.573 (95% CI −0.001 to +0.863, n = 12) in Kedlian fibroblasts; FAP `CEBPB` is 0.802 in Lai but −0.133 in Kedlian fibroblasts. Hypoxia gene-content overlap is zero for vascular aging-up genes (0 of 100 vascular aging-up genes overlap the 200-gene `HALLMARK_HYPOXIA` set; 5 of 531 HIF targets), while post-mortem ischemia confounds GTEx v8 bulk skeletal-muscle deconvolution (469 of 796 poor fits without a myofiber reference). Genetic cis-eQTL evidence did not reach discovery significance or remains unresolved: FUSION v6 single-nucleus endothelial eQTLs (268 donors) did not reach discovery significance for `JUNB` (Storey q = 0.701) or `CEBPB` (q = 0.604), leaving small or context-specific endothelial genetic effects inconclusive rather than refuted; OneK1K immune-cell eQTLs were non-significant for `JUNB` under study-wide FDR (`min FDR = 0.578`, with endothelial cis-regulation untested); GTEx v8 portal lists 10 bulk muscle `JUNB` eQTL pairs (`rs140038019`, p = 1.87 × 10⁻⁵) while eQTL Catalogue `QTD000281` (n = 702) × UK Biobank left-hand grip (`GCST90014019`, n = 406,552) shows low joint regional information (PP.H3 + PP.H4 = 0.052–0.135; PP.H4 = 0.0019–0.0209); Open Targets returns 0 of 54 muscle colocalizations. As a target-safety caution, in the only in vivo mouse `Junb`-reduction muscle array study our search identified (`GSE18664`, slide-confounded 4 vs. 4 adult mouse TA arrays), Raffaello et al. (2010) reported approximately 20% smaller mean fibre area at day 12 (3,486 vs. 4,557 µm²), and our reanalysis confirmed lower `Junb` and inflammatory subset RNA. (Modules 01, 07, 09.)

**Confidence:** Preliminary / Supported with caveats (cross-sectional directional coupling across two atlases based on single-pass analyses assuming independence of sample labels or donors; country-stratified, pure-age, causal, and genetic inference remain unresolved)

**Validation needed:** Physical qualification of endothelial nuclear phospho-Jun / total c-Jun and within-donor biopsy handling variance in aged human skeletal muscle (conditional normal-model planning: n = 9, 18, or 49 donors for 95% SD interval ratios ≤ 3.0, 2.0, or 1.5), plus motif-validated chromatin profiling across non-overlapping donor cohorts.

**Status:** Awaiting validation

[Contribute →](https://github.com/IluvatarLabs/iluvatar-open-research/issues/new?template=validation-offer.yml)

---

### 2. Human endothelial TF perturbations show context-dependent cytokine and matrix shifts

**Prediction:** Direct transcription-factor perturbation in primary human endothelial cells alters inflammatory transcripts, but `JUNB` depletion lowers the cytokine score under acute IL-6 stimulation, with an uncertain matrix response. Outside IL-6, the low-glucose cytokine estimate is imprecise and the high-glucose estimate is positive versus a reagent control. `CEBPB` overexpression and `ATF3` knockdown carry endothelial-identity or angiogenic tradeoffs.

**Evidence:** Across six harmonized human endothelial RNA-seq contrasts (34 libraries across five BioProjects; `limma-voom` log₂[1 + CPM] treated minus control with unadjusted 95% Welch CIs): in first-exposure IL-6-stimulated HUVECs (`GSE299261`, 3 vs. 3), `siJUNB` lowers the 7-gene cytokine score by −2.367 (95% CI −3.817 to −0.916; all 7 individual cytokines pooled q < 0.05) while shifting the 5-gene matrix/plasminogen point estimate upward by +0.685 with a broad interval crossing zero (95% CI −0.997 to +2.368) and an endothelial-identity interval crossing both ±0.25 bounds (−0.374, 95% CI −1.437 to +0.689). Outside IL-6 exposure, `JUNB` shRNA in low-glucose (LG) HUVECs (`GSE291636`, 2 vs. 2 libraries) shifts cytokines by +0.135 (95% CI −0.305 to +0.575) and matrix genes by +0.394 (+0.144 to +0.644) with lower identity (−0.107) and Hallmark angiogenesis (−0.143); `JUNB` overexpression under disputed high-glucose labeling (`GSE291636`, 2 vs. 2) shifts matrix genes by −0.616 (−0.980 to −0.252) and cytokines by +0.037 (−0.334 to +0.409); and high-glucose HUVEC `JUNB` RNAi against a reagent-only control (`PRJNA925697`, 3 vs. 3) raises cytokines (+0.646, +0.509 to +0.783). Because vascular bed, reagent chemistry, donor age, and culture stimulus co-vary across studies, these data cannot isolate glucose as the causal moderator. Aortic endothelial `CEBPB` overexpression (`GSE278347`, 3 vs. 3) increases cytokines (+3.075, +2.489 to +3.661), matrix (+0.654), and Hallmark apoptosis (+0.250) while lowering endothelial identity (−0.203, −0.292 to −0.114). Retinal microvascular `siATF3` (`GSE249642`, 4 vs. 4) lowers cytokines (−0.615, −0.732 to −0.499) alongside near-zero measured `JUNB` change (+0.03; absence of a `JUNB` effect or `JUNB` mediation cannot be inferred from these libraries) while impairing tube-formation vessel density in a separate functional assay. (Module 02.)

**Confidence:** Established for deposited HUVEC/HAEC/HRMEC libraries; Inconclusive for glucose-specific causal attribution and aged-muscle in vivo efficacy

**Validation needed:** Donor-matched primary human muscle endothelial perturbation panels under defined basal and inflammatory stimuli co-measuring secreted cytokines, extracellular-matrix remodeling, and angiogenic function in the same preparations.

**Status:** Awaiting validation

[Contribute →](https://github.com/IluvatarLabs/iluvatar-open-research/issues/new?template=validation-offer.yml)

---

### 3. Tested linear and empirical transfer models did not clear +0.01 MSE gain out of preparation; shortened GEARS and scGPT runs yielded no valid model score

**Prediction:** Observational muscle-atlas co-expression features, signed regulatory priors, five-neighbour Perturb-seq borrowing, linear ridge models, and empirical primary-donor averages do not achieve a practical +0.01 squared log₂-expression MSE gain over simple no-change or mean baselines on external biological preparations, even when within-protocol donor repeatability is high; standard deep perturbation models remain to be evaluated under published training recipes with working within-screen positive controls.

**Evidence:** Inside one primary aortic endothelial donor series (`GSE89970`), leave-one-donor-out `ERG` depletion profiles beat no change in all 3 paired donors (mean MSE gain +0.07303, donor range +0.03959 to +0.09544). Across eight held-out external endothelial perturbation benchmarks (`GSE299261` `JUNB`, `GSE267813` `KLF2`, `GSE292727` `ERG`, `GSE89970` `ERG`, `GSE61989` [Shen & Stanger 2015] and companion `GSE87554` [Xu, Jin, Ashton & Myers 2016, GEO submitters; no linked publication] `YAP1`, `GSE267348` lymphatic `ERG`, `GSE32984` HUVEC `ERG`, `GSE237895` HUVEC scRNA `ERG`; training screens include 1,942 filtered of 2,346 Schnitzler `GSE210681` CRISPRi perturbations), **0 of 8** historical linear/atlas/neighbour/empirical models cleared +0.01 over their best simple baseline: 6 of 8 increased error and 2 of 8 had slightly lower MSE under +0.01 (`+0.00010` on `GSE299261` and `+0.00659` on `GSE292727`). Five of eight individual eight-study simultaneous 95% intervals excluded +0.01, and the retrospectively synthesized equal-study mean gain was −0.04751 (conditional 95% CI −0.64117 to +0.41423; negative under every leave-one-study-out omission, −0.05524 to −0.01954), leaving the eight-study transfer synthesis **Inconclusive** at +0.01. An earlier unperturbed Lai MuSC `MYOD1` zero-clamp linear control worsened median paired `MYOG` error by 1.68% (0 of 15 folds with expected decrease).

We also attempted a 3-seed benchmark of **GEARS** (`cell-gears 0.1.2`) and fine-tuned whole-human **scGPT** (`TransformerGenerator`) on the raw single-cell `GSE210681` teloHAEC Perturb-seq matrix (214,449 dialout-verified singlets; strict anti-leakage Split A excluding `ERG` for the four `ERG` holdouts and Split B excluding `YAP1` and `ERG` for `GSE61989`, targeting the five frozen genome-wide holdouts `GSE89970`, `GSE61989`, `GSE267348`, `GSE32984`, `GSE237895`, of which four share one `ERG` prediction). However, in that single shortened, subsampled training pass per model (GEARS: 8 epochs × 25 cells/perturbation, ~12% of the published 20-epoch full-data recipe; scGPT: 5 epochs × 12 cells/perturbation, ~5% of the published 15-epoch tutorial), neither model demonstrated reliable perturbation-specific downstream predictions. Across all six GEARS checkpoints, perturbation embeddings collapsed to near zero (median row norm `5e-23` to `2e-9`), yielding bit-identical predictions across 11 probed perturbations (`max abs diff = 0.0`) and failing to predict knockdown of targeted genes; only one scGPT checkpoint (Split A, seed 42) was probed for specificity, and its non-target predictions were nearly invariant (`r > 0.99999985`). The corrected Split A validation correlations for GEARS (`0.073–0.085`) fell below the training-mean predictor (`0.1146–0.1160`). For scGPT, logged Split A correlations at minimum validation loss ranged from `-0.0014` to `+0.0052`, using different control means for predictions and observations. Amplitude-matched Gaussian noise put the five-study upper bounds on the same side of +0.01 as each corresponding fit. Neither run demonstrated a working within-screen positive control, so the attempt yields **no valid model score** and cannot separate model limits from undertraining. Repeated donors, assay differences, and shared training material also preclude treating the holdouts as independent replications. Standard-model benchmarking (stock-recipe GEARS, scGPT, CPA, and primary muscle screens) therefore remains **Open**, and the Kedlian atlas remains reserved until a model clears out-of-preparation baselines. (Module 03.)

**Confidence:** Inconclusive for the retrospective 8-study historical transfer mean (0 of 8 cleared `+0.01`; 5 of 8 individual simultaneous 95% intervals excluded `+0.01`); No valid model score for the shortened GEARS and scGPT attempt; Open for stock-recipe GEARS, scGPT, CPA, and muscle-specific training corpora

**Validation needed:** Stock-recipe training of GEARS, scGPT, CPA, and newer perturbation architectures with working within-screen positive controls (fitting trained perturbations and beating a training-mean predictor on held-out perturbations inside the screen) before scoring on the five frozen endothelial holdouts and primary human skeletal-muscle perturbation holdouts without leakage.

**Status:** Inconclusive (historical transfers) / Open (standard deep models; shortened GEARS/scGPT attempt yielded no valid score)

[Contribute →](https://github.com/IluvatarLabs/iluvatar-open-research/issues/new?template=scientific-critique.yml)

---

### 4. Inflammatory RNA direction alone is unresolved as a surrogate for human muscle repair or contractile force

**Prediction:** Bulk muscle `JUNB` and 12-gene inflammatory RNA direction do not consistently align with human hypertrophy, myoblast fusion, or contractile-force change across older-adult exercise, oral metformin, and 3D engineered-muscle preparations, leaving inflammatory RNA sign unresolved as a standalone functional surrogate.

**Evidence:** In 31 older MASTERS placebo participants undergoing 14-week progressive resistance training after a 2-week run-in (`GSE163434`, week-16 minus baseline mid-thigh CT), baseline bulk `JUNB` does not predict CT muscle-area gain (site- and sex-adjusted partial rank ρ = −0.058, 95% bootstrap CI −0.428 to +0.361, permutation p = 0.775, excluding +0.50; training Δ`JUNB` ρ = −0.232, n = 20; Lixandrão `GSE277819` MRI response-class ρ = +0.135, 95% CI −0.304 to +0.519, n = 27). Three hours after acute unilateral resistance exercise (`GSE249921`), the 12-gene inflammatory score rises in 42 of 50 older adults (mean +0.1787 log₂ units, 95% CI +0.1153 to +0.2422; 48 h subset +0.4915, n = 13). Five-day bed rest (`GSE113165`, 19 older paired biopsies in GEO deposit vs. 18 reported in Mahmassani 2019) splits older `JUNB` 10 up vs. 9 down (exact sign p = 1.0), contrasting with 10-day lower-limb unloading in 11 young men with paired RNA data (12 enrolled, mean age 22.1 ± 2.9 years, `GSE211204`, Sarto et al. 2022: 8 up vs. 3 down, median 1.606-fold / +3.476 CPM, order-statistic interval 0.659–3.982-fold, exact sign p = 0.227; contrasting this young cohort with older bed rest confounds age and unloading modality). After 2 weeks of oral metformin (RNA from `GSE153953`, fusion from Mahmassani et al. Fig. 1C), 7 to 8 of 8 anonymous day-8 myoblast fusion traces rise while all 6 quality-retained paired proliferating RNA libraries increase on the 12-gene panel (median +0.894; Hallmark 200-gene rises in 5 of 6), giving pigeonhole overlap bounds of 5–6 of 6 dual increasers across measurements made at different culture stages (proliferating RNA vs. day-8 fusion). In donor-matched 3D older human myobundles (`GSE283881`, one pooled RNA library per donor and condition, uncalibrated for between-pool RNA error), RNA moved in the expected opposite direction to specific force in 5 of 6 donor-by-cytokine contrasts (rising under IFN-γ in all 3 donors and falling under IL-6 in C109 and C111; IL-6 minus IFN-γ gave higher specific force and lower RNA in all 3 donors); donor C107 under IL-6 (+0.0768 RNA, +0.1600 mN/mm² force vs. +0.1756 RNA, −0.1469 mN/mm² under IFN-γ) was the single dual-rise exception. Omitting `CCL2` reversed the C107 IFN-γ RNA change while the IL-6 change remained positive. No donor exceeded +0.322 under both cytokines. Separately, in older sedentary pooled-donor human myobundles treated with tomatidine (`GSE296683`, Parafati et al. 2025, 3 vs. 3 chip-labeled RNA libraries from a 5-donor pool), `CXCL8` (+0.160 FPKM) and `CCL2` (+0.407 FPKM) transcripts rose while published secreted proteins fell (2.9-fold and 1.6-fold; `IL6` −0.0033 FPKM vs. 1.6-fold lower protein), refuting 3-of-3 RNA–protein sign concordance across all 9 chip-pair omissions. Composite RNA averages also conceal opposing gene shifts in `miR-339-5p` mimic (`GSE327356`, n = 6 pairs: `MMP3` +0.265 vs. `PLAU` −0.255 inside +0.013 matrix mean) and `siNFIX` (`GSE305570`). (Modules 04, 05, 06.)

**Confidence:** Unresolved / Inconclusive for general surrogate validity (specific human counterexamples established in the audited cohorts, while biological prevalence and mechanism remain unresolved)

**Validation needed:** Donor-matched older human MuSC, FAP, and endothelial perturbation studies with replicated RNA libraries co-measuring specific contractile force (or absolute differentiated nuclear yield) and deposited cross-linked collagen in the same preparations.

**Status:** Awaiting validation

[Contribute →](https://github.com/IluvatarLabs/iluvatar-open-research/issues/new?template=validation-offer.yml)

---

### 5. Structural markers, cell viability, and clinical endpoints can diverge within individuals

**Prediction:** Within individual human donors and clinical participants, structural proteins, relative differentiation fractions, muscle mass, and inflammatory readouts can diverge from contractile force, cell survival, or physical-function gains, motivating joint donor-linked reporting of repair and adverse outcomes.

**Evidence:** In 3D myobundles from 3 rheumatoid arthritis donors (Oliver et al. 2025, Supplementary Data 2, Figs. 6 and 7), tofacitinib restores combined myosin heavy chain to 101.3–110.5% of untreated levels while specific tetanic force reaches 74.9–81.4% (0 of 3 achieving ≥ 90% on both). Across 17 paired donors in a 3D human myobundle screen of four statins at 5 µM (one statin per donor; of 24 force donors), force decline classifies fibre-striation loss at 11/17 (64.7%), trailing the always-loss rule (14/17, 82.4%; signed Δ-force vs. Δ-striation Spearman ρ = +0.010; published mixed-model slope +0.1593, 95% CI 0.0335–0.2907, conditional R² = 0.808 vs. marginal R² = 0.100, indicating between-donor baseline intercepts can contribute). Under NAM/PN in 3 of 4 aged human myoblast donors (ages 81, 90, 92; imaging workbooks from Ancel et al. 2024 Fig. S6, disjoint from the 5 younger RNA-seq donors aged 18–34 in `GSE264285`), relative gains in absolute myotube nuclei (+27.5% to +150.0%) outpace fusion-index gains (+1.8% to +43.0%) in every donor (viability was not separately measured). In DM1 myoblasts treated with BCL-XL senolytic A1155463 (10-donor biopsy roster), myogenin staining rises ≥ 1.25× in 5/5 lines and SA-β-gal falls ≤ 0.80× in 4/7 lines—giving unlinked within-roster bounds of 0–4/10 joint myogenin-plus-SA-β-gal responders—while mean 48-hour Annexin V/PI apoptosis doubles in a separate unlinked arm-mean assay (15.33% → 36.17%, +20.84 pp; no line IDs link apoptosis to myogenin). Across six non-randomized strata from four human clinical cohorts (Vienna n = 35 as-treated, MASTERS n = 48 placebo arm only, Rooks n = 100 reported subgroup of 180 randomized [active and placebo], and Liu n = 61 workbook records vs. 60 randomized in publication [active and placebo]), swapping functional vs. tissue/mass/IL-6 criteria reclassifies 5/30 (16.7%, Liu active) to 24/31 (77.4%, Liu placebo) and 22–24/35 (Vienna); the 10% clinical disagreement cutoff was chosen retrospectively after counts were public and is unvalidated. In Kay et al. (26 complete follow-up of 27 enrolled), switching pretraining baselines flips 5/26 joint force–thickness classifications. (Modules 05, 06, 08.)

**Confidence:** Preliminary / Supported with caveats for the audited human myobundle and clinical series (based on single-pass deterministic reanalyses; general population prevalence is inconclusive and the retrospective 10% reclassification threshold is unvalidated)

**Validation needed:** Prospective human intervention trials and primary-cell co-culture studies that pre-register donor-linked joint functional, viability, and deposited-matrix endpoints rather than unlinked surrogates.

**Status:** Awaiting validation

[Contribute →](https://github.com/IluvatarLabs/iluvatar-open-research/issues/new?template=validation-offer.yml)

---

### 6. Human stromal perturbations link FAP matrix signals to myogenesis, with technical-replicate and disease-context limits

**Prediction:** Direct modulation of human fibro-adipogenic progenitor (FAP) matrix programs (complement C1q activation or stromal `COL6A3` knockdown) alters myofibroblast differentiation or recipient myoblast fusion, defining testable stromal-myogenic hypotheses that remain unvalidated in aged human donors.

**Evidence:** In digitized primary human muscle-derived FAP cultures (Kanugovi et al. 2026, PNAS Fig. 3E/F; 3 C1q vs. 3 vehicle cultures), 7-day complement C1q exposure raises α-SMA⁺ myofibroblasts from 9.1% to 22.3% (+13.3 pp, graphical range +11.3 to +15.3 pp; all 3 C1q cultures exceed all 3 vehicle cultures), accompanied by higher `COL1A1`/`COL3A1`/`COL4A1`/`TIMP2`/`TIMP3` and lower `MMP14` transcripts. Separately, the deposited mouse C1q FAP RNA-seq series (`GSE309478`, 6 mouse libraries) **agreed in direction** with human C1q (higher arm means for both *Col1a1* and *Axin2*; *Col1a1* separated 9/9 pairs, failing only a strict joint 9/9 rule due to one *Axin2* crossing; archived in Module 07). In human oculopharyngeal muscular dystrophy (OPMD) cricopharyngeal FAP–myoblast co-cultures (Muraine et al. 2026, BioStudies `S-SCDT-10_1038-S44319-026-00834-0`, Figs. 5E/F), `COL6A3` siRNA lowers mean Ponceau-normalized supernatant COL6A3 by 84.3% (1,056.48 → 165.94 relative units, 4 vs. 4 technical readings; falling 90.49 units below myoblasts alone at 256.43, n = 2) and increases day-3 fusion from 31.70% (24.68%–35.94%, n = 4) to 45.53% (43.78%–47.55%, n = 4), a +13.83 pp gain recovering 52.6% of the 26.27 pp deficit vs. myoblasts alone (57.97%, n = 3, cell `5F!A7` blank). However, this `COL6A3` check is **unvalidated** and outcome-informed (registered after inspecting the public figure), supplies technical replicates only with unknown donor count, ages, and 5E–5F well keys, and its halfway margin (+0.69 pp) reverses to −0.48 pp (47.99% recovered) when omitting the single lowest control reading (`B4` = 24.68%) or when a hypothetical fourth reference exceeds 63.49%. Unfused-myoblast loss, reduced viable FAP numbers, accelerated day-3 kinetics, OPMD disease specificity, and impaired mouse satellite-cell self-renewal upon genetic collagen VI loss (Urciuolo et al. 2013) remain uneliminated. (Modules 05, 07.)

**Confidence:** Preliminary for human FAP C1q α-SMA⁺ shift (3 vs. 3 cultures; mouse `GSE309478` concordant in direction while strict joint 9/9 rule unmet); Unvalidated / Inconclusive for `COL6A3` halfway recovery, mechanism, and aged-human donor generalization

**Validation needed:** Prospective multi-donor (≥ 6–8 independent older-adult limb-muscle donors) FAP–myoblast and 3D myobundle co-cultures with explicit donor/well keys, healthy aged-FAP controls, absolute myogenic and FAP counts, deposited ECM collagen VI mass, longitudinal maturation/force readouts, and satellite-cell self-renewal safety endpoints.

**Status:** Awaiting validation

[Contribute →](https://github.com/IluvatarLabs/iluvatar-open-research/issues/new?template=validation-offer.yml)

---

### 7. Preclinical aged-mouse interventions establish separate-cohort functional benchmarks, while population-wide joint recovery remains inconclusive

**Prediction:** In injured aged mouse skeletal muscle, exogenous recombinant METRNL and geriatric dasatinib plus quercetin (D+Q) show positive regenerating-fibre or contractile-force shifts alongside lower cohort-level matrix staining in separate terminal cohorts, whereas alternative regimens show partial, discordant, negative, or injury-model-dependent outcomes.

**Evidence:** In 24–26-month-old injured mice (Lee et al. 2022, Figs. 3j & 6k), recombinant METRNL raises day-14 specific tetanic force by +55.17 mN/mm² over old vehicle (202.69 vs. 147.52, n = 6/arm, nominal 95% Welch CI +17.49 to +92.84; closing 95.4% of the +57.84 mN/mm² young–old gap; +26.25 mN/mm² above midpoint, 95% CI +3.84 to +48.66). In a **separate** day-5 terminal cohort (5 mice/arm, 6 vehicle vs. 10 treated sections without mouse IDs), exact enumeration across all 637,875 compatible animal-weighted assignments bounds observed Sirius Red area at −27.43 to −10.74 pp, but the conditional 95% Welch sampling envelope crosses zero (−46.87 to +6.72 pp), published dose units conflict (`0.1 µg` vs. `0.1 ng`), and no force arm tested TNF co-blockade. In geriatric (≥ 28-month-old) injured mice (Moiseeva et al. 2023), D+Q increases day-7 MYH3⁺ fibre area by +148.90 µm² (per-endpoint 97.5% CI +1.88 to +295.92, n = 5/arm) and day-10 EDL specific force by +37.66 to +47.70 mN/mm² in a separate cohort (outer 95% envelope +20.79 to +65.25), while day-7 Sirius Red (−6.75 pp, per-endpoint 97.5% CI −13.77 to +0.27) crosses zero; in old (23–24-month-old) synergist-ablation overload mice (Dungan et al. 2022, `GSE195707`), D+Q shows a sub-margin growth-RNA interaction (+0.028, below the +0.263 threshold). Companion comparators highlight divergence and negative/inconclusive benchmarks: geriatric anti-CD36 matches both day-7 directions with envelopes crossing zero; aged-mouse NAM/PN recovers 23.9% of the day-12 large-fibre age gap; aged BI01 raises day-35 torque (+0.494 mN·m) alongside higher unfolded collagen (+2.84 pp R-CHP; GEO vs. FASTQ harvest-day conflict); TGF-β1 and anti-SPP1 + anti-IL-6R lack animal-linked late matrices; AAV9-sRAGE reverses between cryoinjury (+82.84 µm²) and BaCl₂ (−26.63 µm²); adult (10–14-week-old) mouse mFATBLOCK lowers `Adipoq`/`Fabp4`/`Col3a1` in 90/90 subsets but splits `Col1a1` (50/90); slide-confounded adult mouse `Junb` RNAi (`GSE18664`) coincides with ~20% smaller mean fibre area; aged-mouse active HSF1 (Zhang J et al. 2026) is inconclusive on joint grip (+13.82 gf, sim. −34.63 to +61.64) and Sirius Red (−0.465 pp, sim. −3.519 to +2.584) while human sarcopenia biopsies (Migliavacca et al. 2019 `GSE111017`, n = 118 men) refute a 1.25× bulk `HSF1` RNA gap (+0.0690 log₂ CPM, sim. −0.0775 to +0.2155); early-life swimming (Feng M et al. 2025) excludes the +0.010 N/g late-life grip benchmark in both sexes at 23 months (+0.000746 F, −0.002308 M) despite lower gastrocnemius collagen-to-fibre ratio (−0.593/−0.854 pp); and naturally aged mouse UA-30 (Zhang B et al. 2026 `GSE341601`) refutes bulk `Col1a1` RNA rejuvenation ordering (37.963 young vs. 10.620 aged saline vs. 8.970 aged UA-30 FPKM, with the ordering preserved in all 64 combinations omitting one library per arm). (Module 07.)

**Confidence:** Established for measured cohort arithmetic on the deposited workbooks; Inconclusive for population-wide joint force-and-matrix recovery and same-animal mediation

**Validation needed:** Same-animal longitudinal studies in aged mice linking late contractile specific force (day 14+) with mature cross-linked collagen chemistry (and verified dosing) for leading comparators (rMETRNL, D+Q), followed by translation tests in donor-matched aged human engineered muscle.

**Status:** Awaiting validation

[Contribute →](https://github.com/IluvatarLabs/iluvatar-open-research/issues/new?template=validation-offer.yml)

---

## Part II — Preserved Cycle 1 Hypothesis Cards with Current Cycle 2 Disposition

All eight Cycle 1 hypothesis cards are reproduced verbatim below (original title, prediction, and Cycle 1 confidence label from archived commit `6929e52`, tag `junb-sasp-skeletal-muscle/cycle-1`) followed by each card's explicit Cycle 2 disposition.

### Cycle 1 Card 1. Vascular endothelial cells show the strongest SASP coupling

**Original prediction (Cycle 1):** JUNB/AP-1 co-expression-module activity in vascular endothelial cells is the tightest donor-level correlate of the senescence-associated secretory phenotype (SASP) in human skeletal muscle, not fibroblasts as previously assumed.

**Original confidence (Cycle 1):** Strong

**Cycle 2 disposition:** **Refined (superseded by Part I Card 1; superlative and Cycle 1 BML-260 validation lead retracted).** Vascular `JUNB` coupling replicates directionally across Lai (ρ = 0.929; nuclear-fraction adjusted 0.824; 13 older nuclear labels 0.787) and Kedlian (ρ = 0.720), but is not the single strongest in either atlas (Lai MuSC `JUNB` is 0.934; Kedlian endothelium `JUNB` ranks 2nd), and within-country older intervals span zero. The Cycle 1 BML-260 lead recommendation is retracted (see Cycle 1 Card 8).

**Cycle 2 status:** Refined

---

### Cycle 1 Card 2. Three-compartment regulatory model

**Original prediction (Cycle 1):** Vascular cells run an AP-1 axis (JUNB-dominated), MuSCs run a dual AP-1 + p21 axis, and FAPs operate through C/EBPb with negative AP-1 module-level coupling. Each compartment requires a different therapeutic strategy.

**Original confidence (Cycle 1):** Strong (vascular + FAP), High (MuSC)

**Cycle 2 disposition:** **Refined / Partially Refuted.** Replacing first-row technology coding with measured nuclear fraction preserves Lai vascular `JUNB` (0.824) and Lai FAP `CEBPB` (0.818) while sharply attenuating MuSC `JUNB` (0.513 → 0.388, behind `EGR1`/`FOS` at 0.438). However, FAP `CEBPB` fails to replicate in Kedlian fibroblasts (ρ = −0.133, n = 12), and 36.8% of all 1,619 TFs share zero cross-compartment co-expression targets (Jaccard = 0.000, median 0.005), so negative FAP AP-1 module polarity cannot prove opposite causal regulation. (Modules 01, 09.)

**Cycle 2 status:** Refined / Partially Refuted

---

### Cycle 1 Card 3. KLF10 is a TGF-b bystander biomarker, not a SASP driver

**Original prediction (Cycle 1):** Despite the strongest mRNA-SASP correlation across five datasets (rho=0.813, I-squared=27.2%), KLF10 does not drive SASP. Therapeutic strategies targeting KLF10 in FAPs would be misdirected.

**Original confidence (Cycle 1):** Strong (negative result)

**Cycle 2 disposition:** **Inconclusive / Reclassified (downgraded from Cycle 1 Strong).** While raw mRNA vs. unpruned co-expression-module dissociation persists in Lai FAPs (0.862 vs. 0.079) and vascular cells (0.836 vs. −0.164), the driver-bystander reclassification audit classified zero factors as confirmed bystanders (`bystander = 0`: vascular `KLF10` inconclusive, MuSC `KLF10` retaining module coupling at Δ = −0.109, FAP underpowered), and cisTarget motif pruning remained non-functional. Cross-sectional data distinguish candidate biomarkers from one another but **cannot assign a causal driver or bystander role to `KLF10`**. (Modules 01, 09.)

**Cycle 2 status:** Inconclusive / Reclassified

---

### Cycle 1 Card 4. Two distinct vascular-to-FAP paracrine axes

**Original prediction (Cycle 1):** Axis 1 (JNK-dependent: CXCL2/CXCR2, IL6/IL6R) is reducible by JNK inhibition. Axis 2 (JNK-independent: ANGPT2/Tie1/Tie2) persists under JNK therapy and requires separate intervention.

**Original confidence (Cycle 1):** High

**Cycle 2 disposition:** **Unvalidated cross-sectional observation; therapeutic extrapolation retracted.** The Lai 49-pair ligand–receptor correlations remain documented (`CXCL2`–`CXCR2` ρ(`JUNB`) = 0.924, BH q = 1.49 × 10⁻⁸; `VEGFA`–`KDR` ρ(`JUNB`) = 0.766, q = 7.61 × 10⁻⁵; `ANGPT2`–`TIE1` ρ(age) = 0.465, ρ(`JUNB`) = 0.442; age-declining `SEMA3C`/`SEMA3F`/`FGF1` did not clear FDR at q = 0.177). However, causal JNK-dependence vs. independence is unmeasured in muscle co-culture, and the attributed aged-mouse vascular benefit of `ANGPT2`/`Tie2` agents (`MEDI3617`/`AKB-9778`) failed primary-source verification. (Module 01.)

**Cycle 2 status:** Unvalidated cross-sectional observation (therapeutic claim retracted)

---

### Cycle 1 Card 5. FAP growth factor compensation is inadequate

**Original prediction (Cycle 1):** FAPs upregulate FGF7 and HGF with age but the signal doesn't reach MuSCs. Exogenous growth factor supplementation should bypass this failure.

**Original confidence (Cycle 1):** Moderate

**Cycle 2 disposition:** **Unvalidated cross-sectional observation (caveated).** Lai FAP differential statistics remain archived (`FGF7` d = +1.29, `HGF` d = +1.10, neither clearing BH FDR [`q = 0.177`]; whole-FAP `IGF2` d = −0.51 with subtype range −0.60 to −1.24; sample-level FAP growth-factor score vs. MuSC activation Pearson r = 0.189, p = 0.41, n = 21). We identified no human perturbation experiment testing whether `FGF7`/`HGF`/`IGF2` supplementation improves aged human muscle regeneration. (Module 01.)

**Cycle 2 status:** Awaiting validation (unvalidated cross-sectional observation)

---

### Cycle 1 Card 6. CDK4/6 inhibitors require satellite-cell safety evaluation

**Original prediction (Cycle 1):** CDK4/6 activity is required for MyoD-driven satellite cell re-entry. Pairing a JNK inhibitor with a CDK4/6 inhibitor in muscle-aging populations requires satellite-cell safety screens.

**Original confidence (Cycle 1):** Moderate

**Cycle 2 disposition:** **Refuted / Retracted.** The attributed muscle-aging contraindication for CDK4/6 inhibition failed primary-source verification during literature auditing and rested on an unvalidated cross-sectional p21 ordering rather than experimental muscle-aging data. (Module 09.)

**Cycle 2 status:** Refuted / Retracted

---

### Cycle 1 Card 7. JNK/AP-1/CDKN1A/SASP regulatory hierarchy

**Original prediction (Cycle 1):** JUNB's SASP signal is largely mediated through CDKN1A. CDKN1A/p21 is a pharmacodynamic biomarker for JNK-directed trials, not a therapeutic target.

**Original confidence (Cycle 1):** Moderate

**Cycle 2 disposition:** **Refuted / Retracted.** Severe cross-sectional multicollinearity (`JUNB`–`CDKN1A` ρ = 0.927, VIF = 10.87; partial ρ(`JUNB` \| SASP \| `CDKN1A`) = 0.137 vs. ρ(`CDKN1A` \| SASP \| `JUNB`) = 0.513 in vascular cells and 0.244 vs. 0.549 in MuSCs—computed on an alternate 12-gene panel containing `CCL20`, `MMP10`, and `TNFAIP6` rather than the canonical 12 genes) cannot establish causal ordering, and the attributed satellite-cell quiescence support failed primary-source verification. Separately, an internal mechanistic follow-up also checked UniProt sequences and confirmed canonical human JUNB (`P17275`) encodes alanine at residue 254 (`Ala254`) and mouse JunB (`P09450`) encodes proline (`Pro254`) rather than a threonine stabilization site (`Thr254`). (Modules 01, 09.)

**Cycle 2 status:** Refuted / Retracted

---

### Cycle 1 Card 8. BML-260 + ANGPT2 blockade as leading combination

**Original prediction (Cycle 1):** BML-260 addresses the JNK-dependent vascular axis; ANGPT2 blockade (MEDI3617 or AKB-9778) addresses the JNK-independent axis. Neither alone covers both paracrine pathways.

**Original confidence (Cycle 1):** Moderate

**Cycle 2 disposition:** **Refuted / Retracted.** Primary-source verification established that Lee SH et al. (2025, PMID `40263624`, replacing Cycle 1's erroneous `Thoma et al. 2020` attribution) characterized BML-260 as a competitive DUSP22 inhibitor acting via Akt-independent JNK–FOXO3a repression in muscle-wasting models with zero endothelial muscle-repair measurements; the attributed aged-mouse vascular benefit of ANGPT2/Tie2 agents failed verification; and direct endothelial perturbations showed `siJUNB` responses differed across unstimulated, IL-6-stimulated, low-glucose, and high-glucose HUVEC libraries (without isolating glucose as the sole cause) while splitting cytokines from matrix genes under IL-6. (Modules 01, 02, 09.)

**Cycle 2 status:** Refuted / Retracted

[Contribute →](https://github.com/IluvatarLabs/iluvatar-open-research/issues/new?template=scientific-critique.yml)
