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
| 2026-12-03 | colour-correction | Plan: compare per-image colour correction (C0) with none (C1) and background-only (C3) | – | C3 dropped (no common background); C1 and per-day C2' tested as quick RF tests | done |
| 2026-12-03 | colour-correction | Quick tests (no pipeline change; `dev/colour_corr_1_LK.ipynb`): RF retrained on C0 / C1 / C2' features of `training/output/dev_slic_001` | – | random splits: C0 0.763, C1 0.777, C2' 0.777; unseen days: C0 **0.621**, C1 0.598, C2' 0.598 (macro F1, 4 classes) → **keep C0** | done |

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

### colour-correction
- **Why:** open question 2b. The per-image correction shifts each image so that the mean of its superpixel Lab means equals the reference (L 55.5, a −31.4, b 32.6). That mean depends on the image's **content**, not only on lighting: on old/pl09 (8 images within 6 min, same light) mostly-fine images get ΔL +3.3 / +1.6, plate-dominated ones −0.7 … −1.7. L, a, b are the RF's most important features (≈ 27 \%), so colour features partly measure the rest of the image.
- **How it works now** (code read 2026-12-02): Cell 4 (`run_color_correction`, `implement/crystal_preprocessing.py`): correction = reference − unweighted mean of the image's superpixel Lab means. Cell 5 (`calculate_image_features`, `implement/crystal_features.py`): the shift is added to the pixel Lab image and **only the features L, a, b** are computed from it; the other 15 features come from the **uncorrected** grey image. SLIC (Cell 3) runs before the correction, so the superpixels do not depend on it.
- **Variants:**
  - **C0 per image** (current = development baseline).
  - **C1 none** (control): raw Lab; shows whether any correction is needed.
  - **C3 background only** (main candidate): shift computed only from superpixels that look like smooth background, chosen by **texture** (e.g. low variance, high GLCM homogeneity, low edge density), not by colour, to avoid circularity. Needs a fallback for images without background (e.g. new/pl15, fully covered) and a threshold for "background". Caveat: "empty" is not bare surface (image 47/65 finding); if background is a TPB film, its colour may differ physically between plates.
  - **Dropped: C2 per session.** A session is practically a plate (each plate's images taken within minutes), so a per-session shift would correct each plate as a whole and remove real plate differences, i.e. the signal the photon fit uses.
- **Steps:** 0 setup (branch `colour-correction` from `develop`, this entry) → 1 analysis (no pipeline change): (a) within a plate (same light), do the corrections follow the image's composition? (b) is the background colour stable within a plate (core assumption of C3)? Session and plate coincide, so lighting changes between sessions cannot be separated from real plate differences → 2 code: setting `colour_correction` in Cell 4 (`"image"` default, `"none"`, `"background"`); test that `"image"` reproduces the development baseline → 3 training per variant (superpixels unchanged, but L, a, b change: rerun transfer from `step1_repro_LK_001` + Cells 12–18; option to recompute only L, a, b in Cell 5) → 4 production per variant (reuse `dev_slic_001` preprocessing/GMM inputs via links; rerun Cells 4–15) → 5 decision + log.
- **Criteria (decided in advance):** (1) step 1 decides whether a correction is needed at all and whether C3's assumption holds; (2) RF at least as good as the development baseline (4-class macro F1 ≈ 0.730); (3) class areas less dependent on composition (judged before the majority vote, which adds noise); (4) photon fit (LOO-RMSE) as a secondary check.
- Afterwards: scale question (2d): measure the scale bar on a few ×500 images → µm per pixel.

#### Step 1 result: analysis (2026-12-03, `dev/colour_corr_1_LK.ipynb`, data of `implement/outputs/dev_slic_001`)
- **1a, does the correction follow content?** Within plates (plate mean subtracted), correlation of ΔL with the RF class shares: fine +0.14, empty −0.09, elongated −0.06, plate-like +0.03, i.e. **not explained by the class shares**. But ΔL varies by up to about −3 … +4.5 between images of the same plate even where class shares are identical (vertical stripe at x = 0: plates with a class at 0 \% or 100 \% in every image). The class shares are a coarse content measure (all-or-nothing after the majority vote; content can differ within a class), so 1a alone cannot decide between illumination changes and content.
- **1b, is the background stable?** "Background" = smoothest 15 \% of all superpixels by grey-level `Variance` (threshold 0.0032; texture only, no colour). Per plate, std of raw L across images: whole image median 1.21 (mean 1.29, max 2.19); background median **2.71** (mean 5.56, max **39.7**); only 27 of 36 plates have ≥ 2 images with background; median 6 of ~8 images per plate have < 5 background superpixels. Visual check: dense images (old/pl21) have no background, only single artefacts were selected (dark fibre L 18.4; bright spot L 74.6); smooth "empty"-looking images (new/pl01, new/pl13) are almost entirely "background" (255 / 290 SP; background L ≈ image L); bright scratches (old/pl14) L ≈ 74 vs. image 54.
- **Microscope metadata** (all 299 ×500 JPGs): no standard EXIF camera fields; a proprietary Keyence-type block (`KmsFile`). All decodable setting values are **identical in all 299 images** (incl. magnification 500.0 and constants 12.7, 1.62, 4.27, 1.43 of unknown meaning); only the capture time varies (matches the file name). Format undocumented: whether auto-exposure / auto white balance was active cannot be read; to ask (supervisor / microscope operator).

#### Decision: C3 dropped (2026-12-03)
- A background correction needs a reference surface present in every image and looking the same under the same light. The images contain none: dense images have no background (only artefacts), smooth images are entirely "background" (C3 = C0 there), and the only bare surface (scratches) is rare and ≈ 19 L brighter than the smooth film. A stricter texture rule would not help: the problem is the images, not the rule.

#### Quick RF tests C0 / C1 / C2' (2026-12-03, no pipeline change)
- Method: the correction is one constant shift per image and only enters L, a, b, so the uncorrected features = existing features − the image's shift. RF retrained in the scratch notebook with Cell 14's settings (300 trees, `random_state=0`, balanced) on `training/output/dev_slic_001/datasets/stage1_training.csv`. C0 reproduces Cell 14 exactly (accuracy 0.764, macro F1 0.584 / 0.730), so the set-up is valid.
- **C2' per day** (re-introduced in a new form): one shift per imaging **day** (mean of that day's per-image shifts), not per plate. A day contains many plates (e.g. 63 training images on 08-06), so it corrects the day's tint without one image's content dominating. Day shifts: ΔL −0.26 … +1.18, **Δa −3.64 … +3.90**, Δb −1.46 … +0.61, i.e. days differ mainly in colour cast (a, green–red), not brightness; a is the RF's 2nd most important feature.
- **Original split (Cell 14's 43 test images):** C1 vs C0: accuracy 0.779 vs 0.764; macro F1 (4) **0.755 vs 0.730**; F1 fine 0.725 vs 0.662, elongated 0.734 vs 0.704, plate-like 0.698 vs 0.691, empty 0.862 vs 0.862; importance L + a + b 0.342 vs 0.284.
- **Check 1, 5 random image splits** (`GroupShuffleSplit`, seeds 1–5, file-fingerprint groups), macro F1 (4): C0 mean 0.763, C1 0.777, C2' **0.777**; C2' better than C0 in 5 of 5 splits (+0.004 … +0.027), C1 in 4 of 5 (one tie). The variation between splits (C0: 0.746–0.790) is larger than the variant differences.
- **Check 2, leave one imaging day out** (train on the other days, test on one unseen day), macro F1 (4):

| Test day | Images | C0 | C1 | C2' |
|---|---|---|---|---|
| 2026-07-24 | 2 | 0.874 | 0.862 | 0.844 |
| 2026-07-31 | 27 | 0.827 | 0.853 | 0.860 |
| 2026-08-05 | 46 | 0.553 | 0.456 | 0.523 |
| 2026-08-06 | 63 | 0.652 | 0.659 | 0.606 |
| 2026-08-07 | 28 | 0.444 | 0.432 | 0.429 |
| **weighted mean** | 166 | **0.621** | 0.598 | 0.598 |

- Interpretation: on days the RF has seen, removing the per-image shift helps (+0.014); on unseen days the per-image correction is the most robust (+0.023). Without it, the RF partly recognises the session by its colour (mainly a), which fails on a new day. Per-image shifting makes colour features relative to the image, removing any global difference (lighting, day tint, coating colour) whatever its source; the price is the content bias. A real trade-off, not a mistake. All variant differences (0.01–0.025) are small compared with the differences between days (0.43–0.86).

#### Decision: keep C0 (2026-12-03)
- Neither C1 nor C2' beats the per-image correction consistently (small gain on seen days, small loss on unseen days); switching would add complexity without a clear benefit. The content bias of C0 is real but small for the RF: documented, not changed. No code change on this branch.

#### Finding: poor generalisation across imaging days
- For every variant, macro F1 (4) drops from ≈ 0.77 (random image splits) to ≈ 0.60 on an unseen day (0.43–0.55 on 08-05 and 08-07), much more than any colour-correction effect. The usual random-split evaluation is optimistic: it measures performance on sessions already seen in training. For the current production images this matters less (149 of 151 training images are also production images, same days), but it does for new measurements.
- Possible causes (not separable with this data): different plates and content per day, label consistency across days (cf. image 47, "empty"), lighting.
- Consequence: use **leave-one-day-out** as a standard, more honest evaluation for future experiments.

#### Recommendation for future measurements: reference images
- **Flat-field image** (uniform neutral surface, slightly defocused): corrects uneven illumination (vignetting) pixel by pixel, which a per-image shift cannot.
- **Grey card / colour target** (known values): per-session correction of brightness and colour cast (e.g. the day-to-day a-shift) from a known target instead of the samples' content, so no content bias.
- **Uncoated plate of the same substrate**: physical reference for "no TPB"; would help define "empty".
- How: identical settings to the samples (objective/magnification separately for ×500 and ×2000, lamp intensity, aperture, illumination mode, **manual** exposure, gain and white balance); at the start and end of every session (and in between for long sessions); 3–5 fields of view averaged; no saturation; lossless format (TIFF/PNG) if possible; a short log of date, time and settings. Use the microscope's built-in white balance / shading correction if available, but still take the reference images for traceability.

#### Side finding: what "empty" is (2026-12-03, open question 3b)
- Found while testing a texture-based background selection (step 1b; smoothest 15 \% of superpixels by grey-level `Variance`, `dev/colour_corr_1_LK.ipynb`).
- In smooth, "empty"-looking images (e.g. new/pl01 `20260806_130825`, new/pl13 `20260731_101804`) almost the whole image is smooth (255 / 290 superpixels selected): a **smooth film with faint streaks**, raw L ≈ 55 (background L ≈ image L: 56.6 / 56.3 and 54.5 / 54.5).
- The only clearly **bare surface** seen are bright scratches/stripes where the coating seems to be missing (old/pl14 `20260807_124941`): raw L ≈ 74 vs. image L 54.
- So the smooth "empty" surface and bare substrate are clearly different (≈ 19 L apart). This supports the reading that Koharu's "empty" (labels 41–44) means a **smooth TPB film without distinct crystals**, not uncoated substrate (cf. image 47/65 finding under slic-fix, and new/pl09 labelled empty although it looks covered).
- Consequence: "empty" is not "no TPB"; the empty coefficient in the photon fit (≈ 42) describes the yield of this film. Worth confirming physically (e.g. ×2000 images of the scratches and of the film; ask Koharu / supervisor).
