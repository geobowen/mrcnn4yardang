"""Detect yardangs in a folder of 512 x 512 image patches and save outlined images.

    python scripts/predict.py --images path/to/patches \
        --weights weights/mask_rcnn_yardang_0027.h5 --out outputs/predict
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import skimage.io

from mrcnn import model as modellib
from yardang import visualize
from yardang.config import InferenceConfig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--out", default="outputs/predict")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    model = modellib.MaskRCNN(mode="inference", config=InferenceConfig(), model_dir=args.out)
    model.load_weights(args.weights, by_name=True)

    for file_name in sorted(os.listdir(args.images)):
        image = skimage.io.imread(os.path.join(args.images, file_name))[..., :3]
        r = model.detect([image], verbose=0)[0]
        print("{}: {} yardangs".format(file_name, len(r["class_ids"])))
        stem = os.path.splitext(file_name)[0]
        visualize.save_instances(image, r, os.path.join(args.out, stem + ".png"))


if __name__ == "__main__":
    main()
