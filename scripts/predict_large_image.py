"""Detect yardangs in a large GeoTIFF by tiling.

Writes <name>_instances.tif (0 = background, k = yardang k, same georeferencing
as the input) and <name>_instances.csv (class, score and area of each yardang).

    python scripts/predict_large_image.py --image scene.tif \
        --weights weights/mask_rcnn_yardang_0027.h5 --out outputs/large
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mrcnn import model as modellib
from yardang import tiling
from yardang.config import InferenceConfig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--out", default="outputs/large")
    p.add_argument("--overlap", type=int, default=128)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    model = modellib.MaskRCNN(mode="inference", config=InferenceConfig(), model_dir=args.out)
    model.load_weights(args.weights, by_name=True)

    image, geo = tiling.read_raster(args.image)
    instances, records = tiling.predict_large_image(model, image, overlap=args.overlap)

    stem = os.path.join(args.out, os.path.splitext(os.path.basename(args.image))[0])
    tiling.write_raster(stem + "_instances.tif", instances, geo)
    with open(stem + "_instances.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "class_name", "score", "area_px"])
        writer.writeheader()
        writer.writerows(records)
    print("{} yardangs".format(len(records)))


if __name__ == "__main__":
    main()
