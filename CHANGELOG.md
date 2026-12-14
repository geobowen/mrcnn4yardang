# Changelog

## 2.0.0

- Moved the duplicated config, dataset and evaluation code into the `yardang/` package, with
  scripts in `scripts/`.
- Restored `mrcnn/` to upstream Matterport and added its license.
- Fixed `train.py` (`super.add_image`, conflicting `load_image` override) and imports of missing
  modules (`visualizemod`, `utilsmod`).
- Set training parameters to the values in the paper.
- Completed the large-image prediction script (`clip_predict.py`).
- Added environment files, license and citation.

## 1.0-original

Code as published with the paper.
