# References

Working list of sources used in the reproduction and development. For citing in the thesis, see the BibTeX file.

## Software
- **scikit-image `slic`** — https://scikit-image.org/docs/stable/api/skimage.segmentation.html#skimage.segmentation.slic
  - Accessed 2026-11-30; page documents skimage 0.26.0 (my env `crystal_forge`: 0.25.2).
  - Why: `convert2lab` defaults to True for 3-channel images; the input is rescaled jointly to [0, 1] (min–max over all channels) *before* the Lab conversion.
    Koharu's pipeline passes a Lab image, so it is rescaled and converted a second time. Basis for the SLIC fix (DEV_LOG, branch `slic-fix`).
