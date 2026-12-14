"""Train Mask R-CNN on the yardang dataset.

Stage 1 trains the heads (lr 0.002, epochs 1-2), stage 2 all layers
(lr 0.001, epochs 3-40). Checkpoints are saved every epoch to --logs.

    python scripts/train.py --data-root data/mrcnn4yardang_data/samples
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import imgaug.augmenters as iaa

from mrcnn import model as modellib
from mrcnn import utils
from yardang import config as cfg
from yardang.dataset import YardangDataset


def load_split(path):
    ds = YardangDataset()
    ds.load_split(path)
    ds.prepare()
    return ds


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--coco-weights", default="weights/mask_rcnn_coco.h5")
    p.add_argument("--logs", default="logs")
    args = p.parse_args()

    config = cfg.YardangConfig()
    config.display()
    train_set = load_split(os.path.join(args.data_root, "train_data"))
    val_set = load_split(os.path.join(args.data_root, "val_data"))

    model = modellib.MaskRCNN(mode="training", config=config, model_dir=args.logs)
    if not os.path.exists(args.coco_weights):
        utils.download_trained_weights(args.coco_weights)
    model.load_weights(args.coco_weights, by_name=True,
                       exclude=["mrcnn_class_logits", "mrcnn_bbox_fc", "mrcnn_bbox", "mrcnn_mask"])

    # Affine (not Rot90) so that Matterport also applies the rotation to the masks.
    augmentation = iaa.Sometimes(0.5, iaa.OneOf([
        iaa.Fliplr(1), iaa.Flipud(1),
        iaa.Affine(rotate=90), iaa.Affine(rotate=180), iaa.Affine(rotate=270)]))

    model.train(train_set, val_set, learning_rate=config.LEARNING_RATE * 2,
                epochs=cfg.HEADS_EPOCHS, layers="heads", augmentation=augmentation)
    model.train(train_set, val_set, learning_rate=config.LEARNING_RATE,
                epochs=cfg.ALL_EPOCHS, layers="all", augmentation=augmentation)


if __name__ == "__main__":
    main()
