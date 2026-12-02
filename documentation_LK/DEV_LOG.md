# Development log — TPB crystal pipeline

Baseline: tag `repro-baseline` (branch `repro`); run folders `repro_001`, `analysis_LK_repro_001`, `step1_repro_LK_001`.
Environment: `crystal_forge` (see REPRO_LOG.md).
Rule: one change per branch; new run folders `dev_<topic>_NNN`; never overwrite baseline runs.

## Baseline reference numbers
Two references: the **reproduction baseline** (Koharu's state) and, since 2026-12-02, the **development baseline** (with the SLIC fix), against which new experiments are compared (see "Decision" under slic-fix).

| Check | Reproduction baseline | Development baseline (slic-fix) |
|---|---|---|
| Code / tag | `repro-baseline` | `slic-baseline` (after merge into `develop`) |
| SLIC setting | lab (double conversion), compactness 10 | `"slic_input": "rgb"`, compactness 20 |
| Run folders | `step1_repro_LK_001`, `repro_001`, `analysis_LK_repro_001` | `training/output/dev_slic_001`, `implement/outputs/dev_slic_001` (coverage unchanged: `analysis_LK_repro_001`) |
| Superpixels old/pl09 (8 images) | 248 / 242 / 245 / 251 / 242 / 250 / 248 / 238 | 280 / 288 / 275 / 268 / 268 / 277 / 278 / 279 |
| Training: eligible SP / accuracy | 37,602 / 0.765 | 40,684 / 0.764 |
| Training: macro F1 5 classes / 4 classes (without 'other') | 0.650 / 0.729 | 0.584 / 0.730 |
| Main Cell 13: fine / elong / plate / empty | 89.85 / 114.77 / 159.34 / 41.64 | 89.97 / 115.01 / 159.98 / 42.86 |
| Main Cell 13: R² / RMSE / LOO-RMSE | 0.505 / 29.08 / 30.47 | 0.467 / 30.17 / 30.95 |
| Main Cell 14: R² / RMSE / LOO-RMSE | 0.500 / 29.22 / 31.28 | 0.460 / 30.38 / 31.63 |

## Changes
| Date | Branch | Change | Run folders | Result vs. baseline | Status |
|---|---|---|---|---|---|
| 2026-11-30 | slic-fix | Plan: fix double Lab conversion in SLIC; choose compactness; transfer labels by pixel overlap; retrain; rerun production | dev_slic_001 | see steps 1–5: methodically correct, no improvement of the fit | done |
| 2026-11-30 | slic-fix | Step 1: compare SLIC versions and compactness (scratch notebook `dev/slic_step1_LK.ipynb`, no pipeline change) | – | Chosen: RGB input, compactness 20. 36 plates: 215–300 SP, size spread ≤ 0.39 (original 170–300, ≤ 0.50); equal or better on every plate | done |
| 2026-11-30 | slic-fix | Step 2: new setting `slic_input` (`"lab"` original, default; `"rgb"` fix) in `preprocess_image`; model package records `slic_input` | – (test in temp folder) | old/pl09 `…140719`: lab/m 10 → 242 SP (= baseline), rgb/m 20 → 288 SP (= step 1) | done |
| 2026-12-02 | slic-fix | Step 3: new run (rgb, m 20; Cells 1–5) + label transfer from baseline by pixel overlap (`training/training_transfer.py`; replaces Cells 6–11) | training/output/dev_slic_001 | 45,365 SP; 40,684 usable (89.7 \%) vs. baseline 37,602 (91.2 \%); class shares within 2 points | done |
| 2026-12-02 | slic-fix | Step 4: retrain RF on transferred labels (Cells 12–16 of the `_dev` notebook; Cell 17 skipped, no training GMMs; Cell 18 pending) | training/output/dev_slic_001 | accuracy 0.764 (baseline 0.765); macro F1 4 classes 0.730 (0.729); 5 classes 0.584 (0.650, driven by 1 'other' test SP); Cell 18 export done | done |
| 2026-12-02 | slic-fix | Step 5: production + photon fit with new superpixels and new RF (`implement/superpixel_RF_GMM_implement_refactored_dev.ipynb`, Cells 1–15) | implement/outputs/dev_slic_001 | coefficients practically unchanged; fit slightly worse: R² 0.505 → 0.467, LOO-RMSE 30.47 → 30.95 (with coverage 31.28 → 31.63) | done |

## Notes per change
### slic-fix
- Why: preprocessing passes a Lab image to `slic()` without `convert2lab=False`, so SLIC converts it a second time; colour dominates, `compactness` has no effect (REPRO_LOG open question).
- Code location: `implement/crystal_preprocessing.py`, `preprocess_image` (used by training and production).
- Steps: 1 compare old vs. fixed SLIC on old/pl09 + compactness sweep → 2 change code (switchable setting) → 3 label transfer → 4 retrain → 5 production + fit.

#### Step 1 result (2026-11-30)
- **How `slic` works** (skimage source, 0.26; check 0.25.2 identical): input → float → **rescaled jointly to [0, 1]** (min–max over all channels) → `rgb2lab` if `convert2lab` is True/None (default for 3 channels). So Koharu's `slic(rgb2lab(image))` rescales her Lab values and converts them a second time; the resulting "colours" are meaningless (correction: not the range −1,300 … 3,100 noted earlier in REPRO_LOG).
- **Versions compared** (old/pl09 `20260806_140719`, n_segments 300, sigma 1):

| Version | Compactness | SP | Size spread (std/mean) |
|---|---|---|---|
| doublelab (original: `slic(rgb2lab(image))`) | 10 | 242 | 0.33 |
| labfalse (`slic(rgb2lab(image), convert2lab=False)`) | 10 | 300 | 0.04 (regular grid: Lab squeezed to [0, 1], colour has no weight) |
| rgb (`slic(image)`) | 5 / 10 / 15 / 20 / 25 / 30 / 40 | 24 / 164 / 242 / 288 / 299 / 300 / 300 | 2.08 / 0.52 / 0.34 / 0.23 / 0.17 / 0.13 / 0.09 |

- Low compactness (≤ 10) falls apart: colour dominates, the low-contrast images give scattered fragments, and `enforce_connectivity` merges them into a few huge pieces (m = 1: a single superpixel). High compactness (≥ 30) gives an almost regular grid that ignores region borders. SLIC effectively segments by **brightness (L)**, since a and b vary little in these greenish images; texture is not seen by SLIC (only later by the features/RF).
- **Choice: RGB input, compactness 20** (judged by count, size spread and by eye; criterion = borders between regions of different type, not single crystals, since a superpixel ≈ 93 × 93 px ≈ 28 µm holds many small crystals).
- **old/pl09, 8 images:** original 238–251 SP (= reproduction), rgb 20: 268–288 SP; spread 0.29–0.36 → 0.23–0.29.
- **All 36 plates (first image each):** rgb 20 never fewer and never more uneven superpixels than the original; 215–300 SP (original 170–300), spread ≤ 0.39 (original ≤ 0.50).
  - **Low-contrast plates** (new/pl01, pl05, pl06, pl10–13, pl18; old/pl11, pl22, pl23): ≈ 300 SP and spread 0.05–0.10 in **both** versions, i.e. an almost regular grid. Colour barely varies, so space decides; the fix changes little, and superpixel borders carry little region information there.
  - **Contrast-rich plates** (e.g. new/pl02, pl15, pl17; old/pl01, pl17, pl21, pl24): the original gives few, very uneven superpixels; rgb 20 gives the largest improvement (new/pl15 170 → 233 SP; old/pl01 224 → 281; new/pl17 spread 0.42 → 0.27). Lowest rgb counts: new/pl02 215, old/pl19 224, old/pl24 232, new/pl15 233 (original 177, 210, 194, 170).
- Open: `n_segments` (300) kept fixed; test separately later if needed.

#### Step 2 result (2026-11-30)
- `implement/crystal_preprocessing.py`, `preprocess_image`: reads `config.get("slic_input", "lab")`; `"lab"` passes the Lab image to `slic` (original, double conversion), `"rgb"` passes the cropped RGB image (slic converts to Lab once); any other value raises an error. `del image` moved after `slic`. Lab means per superpixel are still computed from the proper Lab image.
- Default `"lab"`: runs whose `config.json` has no `slic_input` (all baseline runs) behave exactly as before.
- `training/training_rf.py`: the saved model package (`rf_step1.pkl`) now stores `slic_input`, so a model documents which superpixels it belongs to.
- Notebooks: development runs set `"compactness": 20.0, "slic_input": "rgb"` in Cell 1 of separate `_dev` copies; the `_LK` notebooks stay as the reproduction record.
- Test (scratch notebook, `preprocess_image` into a temporary folder): `lab`, m 10 → 242 SP; `rgb`, m 20 → 288 SP. Both as expected.

#### Step 3 result (2026-12-02)
- **New run** `training/output/dev_slic_001`: copy of the training notebook (`training/superpixel_RF_GMM_training_refactored_dev.ipynb`), Cell 1 with `RUN_DIR = …/dev_slic_001`, `"compactness": 20.0`, `"slic_input": "rgb"`; Cells 1–5 run (preprocessing, colour correction, features); 166 images, 166–300 SP per image (median 280).
- **Label transfer** (`training/training_transfer.py`, `transfer_labels(BASELINE_DIR, RUN_DIR)`, one cell after Cell 5; Cells 6–11 skipped). Baseline = `training/output/step1_repro_LK_001` (reproduced training run, Koharu's labels with the 3 swaps fixed).
  1. Reliable baseline superpixels only (Option A): label ≠ 0 and GMM probability ≥ 0.70; all other pixels = no label (−1).
  2. Label map: every pixel gets the label of its baseline superpixel (both runs use the same crop, so pixels coincide).
  3. Each new superpixel gets its majority label and the share of **all** its pixels carrying it (unlabelled pixels count in the total); majority "no label" → 0.
  4. The overlap share is written to `gmm_probability`; the 0.70 threshold is applied **only** in Cell 12/13 (`GMM_PROBABILITY_CUT`), so it can be varied without redoing the transfer.
  5. Output: `datasets/superpixels.csv` (Cell 11 format; `stage1_cluster` 0 / `stage2_cluster` −1 as placeholders, one group per image), `labels/cluster_labels.csv` (one row per new SP with label and overlap share; satisfies the label check of Cells 13/14), `labels/transfer_summary.csv` (per image).
  - Checked before use: baseline transferred onto itself (images 0, 16, 132) returns every label with overlap 1.0.
- **Result:**
  - 45,365 new SP (baseline 41,216, +10 \%). Reliable baseline area: 90.9 \% of the image on average.
  - Usable (label ≠ 0, overlap ≥ 0.70): **40,684 (89.7 \%)**; baseline eligible 37,602 (91.2 \%).
  - Overlap very clear: median 1.00, 25th percentile 0.986, 10th 0.91; only 2.3 \% of new SP below 0.70 (region borders between differently labelled groups). Labels are group-level, so label areas are large and connected.
  - 3,659 new SP lie mostly on unlabelled area (label-0 groups or uncertain) → excluded.
  - RF classes (base → new): fine 4,539 → 4,839 (12.1 → 11.9 \%), elongated 5,642 → 6,760 (15.0 → 16.6 \%), plate-like 7,018 → 7,695 (18.7 → 18.9 \%), empty 20,313 → 21,296 (54.1 → 52.4 \%), other 24 → 26. Sub-labels ×0.93–1.30 (largest: label 21 ×1.30).
  - Fewest usable SP in images with large label-0 groups (e.g. image 153 `20260807_100007`: 45 \% reliable area; image 3 `0006_20260807_095518`: 44 \%). Expected.
- Consequence: same amount and kind of labels as the baseline, so differences in step 4 come from the new superpixels/features, not from the labels. Label noise of the baseline (e.g. open question 3g) is carried over unchanged.

#### Step 4 result (2026-12-02)
- Cells 12–16 run unchanged on the transferred table (`GMM_PROBABILITY_CUT = 0.70` now = overlap share); Cell 17 skipped (needs training GMMs); Cell 18 (export) pending.
- Cell 13: RF classes 4,839 / 6,760 / 7,695 / 21,296 / 26 (fine / elongated / plate-like / empty / other); 68 unmapped (label 24, as in the baseline: 66). Label 24 kept out deliberately, to change only one thing at a time.
- Cell 14: **identical image split** to the baseline (same 43 test images; split by file fingerprint, `random_state=0`). Train / test SP 30,508 / 10,108 (baseline 28,248 / 9,288).

| | Baseline | slic-fix |
|---|---|---|
| Accuracy | 0.765 | **0.764** |
| Macro F1, 5 classes | 0.650 | 0.584 |
| Balanced accuracy, 5 classes | 0.683 | 0.584 |
| **Macro F1, 4 classes (without 'other')** | 0.729 | **0.730** |
| F1 fine / elongated / plate-like / empty | 0.685 / 0.684 / 0.682 / 0.866 | 0.663 / **0.704** / **0.691** / 0.862 |

  - The drop in 5-class macro F1 and balanced accuracy comes entirely from 'other': only **1** test SP (baseline 2), predicted as fine → F1 0 (baseline 0.33). Not measurable with so few examples (open question 3f); report 4-class values alongside.
  - Feature importance almost unchanged: b 0.110, a 0.096, GLCM energy 0.080, Coherence p90 0.080, L 0.078.
  - **Conclusion:** at the superpixel level the SLIC fix neither helps nor hurts the RF; any benefit must show downstream (class areas, photon fit; step 5).
- Cell 16 (errors grouped **per image**, since no GMM groups): 2,382 errors in 10,108 test SP (23.6 \%; baseline 23.5 \%). 10 of 43 test images > 50 \% wrong, holding 54 \% of all errors. Top: image 47 `0196_20260805_105932` 224/243 wrong (92 \%), 145 `20260806_150204` 54 \%, 30 `0156_20260806_132010` 56 \%, 156 `20260807_101720` 53 \%, 151 `20260807_095154` 64 \%. **The same images as the baseline's top error groups (145, 30, 47), with completely different superpixels**, so these errors do not depend on the superpixels.

#### Finding: image 47 — sparse elongated crystals vs. 'empty' (2026-12-02)
- Koharu labelled **both** GMM clusters of image 47 as 22 (elongated), i.e. the **whole image** including the surface between the crystals.
- New RF: 90 \% empty, 8 \% elongated, 2 \% plate-like (only patches with denser crystals are called crystal).
- Visual comparison (figure `image47_check.png`, with references the RF gets right): image 47 shows **thin, dark needles scattered sparsely over a smooth green surface**. The elongated reference (image 18 `0109_20260807_100250`, RF 99 \% correct) is **densely packed, high-contrast crystals**. The empty reference (image 65 `0232_20260731_101804`, RF 100 \% correct) is **not bare surface**: faint thin streaks/needles on a smooth green background. Image 47 resembles the empty reference more than the elongated one.
- Interpretation: the RF is not obviously wrong; image 47 lies between the two references, and the dominant smooth background (colour features dominate the RF) makes it 'empty'. Koharu's label is not wrong either (elongated crystals are present), but labelling the whole image 22 gives every background superpixel between the needles an 'elongated' label; at superpixel scale (~28 µm) most contain hardly any crystal.
- **Consequence:** part of the crystal → empty error is likely a **class-definition problem, not an RF problem**. 'Empty' apparently does not mean 'no TPB' (cf. new/pl09, open question 3b), and the border between 'sparse elongated' and 'empty' is undefined (open question 3a). A clear class definition (e.g. by crystal coverage within a superpixel) would probably help more than SLIC or RF tweaks. Strong reason to ask Koharu about the class definitions or to define them myself.

#### Step 5 result (2026-12-02)
- **Setup:** `implement/superpixel_RF_GMM_implement_refactored_dev.ipynb` (copy of the `_LK` main notebook); Cell 1: `RUN_DIR = …/outputs/dev_slic_001`, `MODEL_DIR = training/output/dev_slic_001/export/implement_bundle/models` (new RF; `COLOR_REFERENCE_PATH` follows, same reference values), `"compactness": 20.0, "slic_input": "rgb"`. Cell 6 production GMM unchanged (3 clusters, PCA 15, cut 0.90). Cells 8/10: no cluster corrections (as baseline). Before Cell 14: `review/coverage_settings.csv` copied from `repro_001` (×2000 coverage picks, independent of the superpixels).
- **Class areas (Cell 7, `rf/area_ratios.csv`), mean over 299 images:** fine 17.2 → 17.0 \%, elongated 15.0 → 16.4 \%, plate-like 23.8 → 23.9 \%, empty 43.9 → 42.7 \%. Median image unchanged (0 pp), but 23 images change by > 20 pp and 5 by > 50 pp in one class; 15 images get a different dominant class. Plate means: 7 plates change by > 5 pp, 2 by > 10 pp: **old/pl22** elongated +26.5 / plate-like −7.7 / empty −18.8; **old/pl21** elongated +23.1 / plate-like −23.1; old/pl08 fine +10.0 / elongated −10.0; new/pl02 fine −8.0 / elongated +6.0; old/pl24 empty −7.8. Clusters with winner share < 0.70: 148 → 158 of 897. Cause: the **majority vote** flips whole clusters when a vote tips (open question 4).
- **Sampling (Cell 11):** new/pl17 fine, 4 of 8: half-range 11.401 → 9.842 pp (plate mean 88.6 → 90.2 \%). At 4 images, 28 of 36 plates change < 1 pp; the 8 that change are the vote-flipped plates (e.g. old/pl08 fine 16.3 → 26.3 \%, new/pl02 32.9 → 24.9 \%; there the half-range equals the mean, i.e. fine crystals sit entirely in a few images). Histograms for n_use = n/2 are exactly symmetric about the plate mean by construction (complement pairs), not a property of the data.
- **Photon fit:**

| | Baseline (Cell 13) | slic-fix (Cell 13) | Baseline (Cell 14) | slic-fix (Cell 14) |
|---|---|---|---|---|
| fine | 89.85 (±8.6) | 89.97 (±5.3) | 89.61 (±9.6) | 89.78 (±5.9) |
| elongated | 114.77 (±16.5) | 115.01 (**±2.8**) | 114.72 (±19.8) | 115.00 (±2.3) |
| plate-like | 159.34 (±15.9) | 159.98 (±16.5) | 159.12 (±19.5) | 159.99 (±20.2) |
| empty | 41.64 (±2.5) | 42.86 (±2.8) | 67.68 (±7.2) | 69.03 (±8.3) |
| R² | 0.505 | **0.467** | 0.500 | 0.460 |
| RMSE | 29.08 | 30.17 | 29.22 | 30.38 |
| **LOO-RMSE** | **30.47** | **30.95** | **31.28** | **31.63** |

  (± = LOO half-range: coefficient sensitivity to leaving out one plate, "not a prediction interval".)
- **Elongated LOO half-range 16.5 → 2.8 is not more precision.** new/pl15 is 100 \% elongated (all images, both runs) with yield 115, so it pins c_elong ≈ 115. Baseline: without new/pl15 no other nearly pure elongated plate (old/pl21 73 \%, old/pl22 70 \%, …, several with low yields) → c_elong drops to 81.8. slic-fix: through the vote old/pl21 and old/pl22 became ~96 \% elongated → without new/pl15 c_elong only moves to 120.5. These nearly pure elongated plates have yields 80 (old/pl22), 115 (new/pl15) and 155 (old/pl21), so elongated has no consistent link to yield. Coefficients look round (≈ 90 / 115 / 160) because nearly pure plates pin them and yields are measured in steps of 5.
- **Conclusion slic-fix:** the fix is methodically correct (SLIC sees real colours; borders follow brightness regions; compactness now meaningful) and neutral for the RF, but it **does not improve the photon fit** (LOO-RMSE +0.5, within what a few flipped clusters cause). Larger findings: (1) the **majority vote** makes the class areas unstable (small upstream changes flip whole clusters, e.g. old/pl21/pl22 by 20+ pp); (2) the coefficients are **dominated by a few nearly pure plates** (new/pl15 alone fixes elongated). Natural next topics: majority vote (no vote / minimum share / soft fractions) and robustness of the fit to single plates.

#### Decision (2026-12-02)
- **Continue with the SLIC fix** (`"slic_input": "rgb"`, compactness 20) as the basis for further development, although it does not improve the photon fit.
- Reasons: methodically correct (SLIC segments real colours; `compactness` meaningful again); neutral for the RF (4-class macro F1 0.729 → 0.730); fit within the range a few flipped majority-vote clusters cause (LOO-RMSE 30.47 → 30.95). Keeping a known error because it happens to fit slightly better would be hard to justify.
- Consequences:
  - New experiments are compared against the **development baseline** (table at the top); the reproduction baseline stays the reference for Koharu's state.
  - New runs set `"compactness": 20.0, "slic_input": "rgb"` in Cell 1 (copy from the `_dev` notebooks). Code default stays `"lab"`, so old runs remain reproducible.
  - Labels for later **superpixel** changes are always transferred from the original baseline `step1_repro_LK_001` (Koharu's labels), never chained from a transferred run. Experiments that keep the superpixels (e.g. majority vote) reuse the `dev_slic_001` labels directly.
  - Reversible at any time: `"slic_input": "lab"` + compactness 10 per run; baseline runs untouched; tag `repro-baseline`.
- Next: merge `slic-fix` into `develop`, tag `slic-baseline`. Then: majority vote (no vote / minimum share / soft fractions), compared against the development baseline. Possibly discuss with the supervisor whether the fix becomes the standard.
