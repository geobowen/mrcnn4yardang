# mrcnn4yardang

Code for detecting and classifying yardangs (long-ridge, mesa, whaleback) in Google Earth imagery
with Mask R-CNN, from:

> Gao, B., Chen, N., Blaschke, T., Wu, C. Q., Chen, J., Xu, Y., Yang, X., & Du, Z. (2021).
> Automated Characterization of Yardangs Using Deep Convolutional Neural Networks.
> *Remote Sensing*, 13(4), 733. https://doi.org/10.3390/rs13040733

<p align="center"><img src="docs/figures/annotated_examples.jpg" width="80%"></p>
<p align="center"><sub>Test patches and annotations: long-ridge (red), mesa (yellow), whaleback (blue). Imagery © Google Earth.</sub></p>

## Results on the test set (90 patches, 768 yardangs)

| mAP@0.50 | mAP@0.75 | mAP@[.50:.95] | Mean IoU |
|---|---|---|---|
| 0.869 | 0.671 | 0.588 | 0.74 |

AP is computed per patch with Matterport's `utils.compute_ap` and averaged over patches.

## Installation

The model uses [Matterport Mask R-CNN](https://github.com/matterport/Mask_RCNN), which requires
TensorFlow 1.15, Keras 2.2.5 and Python 3.7:

```bash
conda env create -f environment.yml
conda activate mrcnn4yardang
```

For GPU, install `tensorflow-gpu==1.15.5` with CUDA 10.0 / cuDNN 7.6.

## Data

The dataset is on Zenodo: https://doi.org/10.5281/zenodo.4108325 (CC BY 4.0). Unzip it into `data/`:

```bash
unzip mrcnn4yardang_data.zip -d data/
```

See [data/README.md](data/README.md) for the layout.

## Weights

The trained model (epoch 27, used in the paper) is available on request via a
[GitHub issue](https://github.com/geobowen/mrcnn4yardang/issues). Place it in `weights/`.

## Usage

```bash
DATA=data/mrcnn4yardang_data/samples
W=weights/mask_rcnn_yardang_0027.h5

# Train (paper settings: COCO init, heads 2 epochs at lr 0.002, all layers to epoch 40 at lr 0.001)
python scripts/train.py --data-root $DATA

# Evaluate on the test set (mAP, mean IoU, confusion matrix)
python scripts/evaluate.py --data-root $DATA --weights $W

# Predict on 512 x 512 patches
python scripts/predict.py --images $DATA/test_data_mod/pic --weights $W

# Predict on a large GeoTIFF (tiled, georeferenced output)
python scripts/predict_large_image.py --image scene.tif --weights $W
```

Hyperparameters are in [yardang/config.py](yardang/config.py). The paper used the checkpoint with the
lowest validation loss (epoch 27).

## Repository structure

```
yardang/    config, dataset loader, metrics, visualization, tiling
scripts/    train, evaluate, predict, predict_large_image
mrcnn/      Matterport Mask R-CNN (unmodified, MIT)
data/       dataset (not tracked)
weights/    model weights (not tracked)
```

The original code released with the paper is at tag `v1.0-original`.

## Citation

```bibtex
@article{gao2021yardangs,
  title   = {Automated Characterization of Yardangs Using Deep Convolutional Neural Networks},
  author  = {Gao, Bowen and Chen, Ninghua and Blaschke, Thomas and Wu, Chase Q. and
             Chen, Jianyu and Xu, Yaochen and Yang, Xiaoping and Du, Zhenhong},
  journal = {Remote Sensing},
  volume  = {13},
  number  = {4},
  pages   = {733},
  year    = {2021},
  doi     = {10.3390/rs13040733}
}
```

## License

Code: MIT. `mrcnn/`: MIT, © 2017 Matterport, Inc. Dataset: CC BY 4.0.
