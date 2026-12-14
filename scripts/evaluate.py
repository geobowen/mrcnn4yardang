"""Evaluate a trained model on the test set.

Prints mAP@0.50, mAP@0.75, mAP@[.50:.95] and mean IoU, and saves metrics.json,
the IoU histogram, the mAP curve and the confusion matrix to --out.

    python scripts/evaluate.py --data-root data/mrcnn4yardang_data/samples \
        --weights weights/mask_rcnn_yardang_0027.h5
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from mrcnn import model as modellib
from yardang import metrics, visualize
from yardang.config import CLASS_NAMES, InferenceConfig
from yardang.dataset import YardangDataset


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--test-dir", default="test_data_mod")
    p.add_argument("--weights", required=True)
    p.add_argument("--out", default="outputs/evaluation")
    p.add_argument("--save-differences", action="store_true",
                   help="save a GT-vs-prediction figure per patch")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dataset = YardangDataset()
    dataset.load_split(os.path.join(args.data_root, args.test_dir))
    dataset.prepare()

    config = InferenceConfig()
    model = modellib.MaskRCNN(mode="inference", config=config, model_dir=args.out)
    model.load_weights(args.weights, by_name=True)

    aps, ious, gt_all, pred_all = [], [], [], []
    for image_id in dataset.image_ids:
        image, _, gt_class_ids, gt_boxes, gt_masks = modellib.load_image_gt(
            dataset, config, image_id, use_mini_mask=False)
        r = model.detect([image], verbose=0)[0]

        aps.append(metrics.patch_ap(gt_boxes, gt_class_ids, gt_masks, r))
        ious.append(metrics.patch_iou(gt_masks, r["masks"]))
        gt, pred = metrics.match_instances(gt_class_ids, gt_masks, r["class_ids"],
                                           r["scores"], r["masks"])
        gt_all.append(gt)
        pred_all.append(pred)

        if args.save_differences:
            name = dataset.image_info[image_id]["id"]
            visualize.save_differences(image, gt_boxes, gt_class_ids, gt_masks, r,
                                       os.path.join(args.out, name + "_diff.png"))

    maps = np.mean(aps, axis=0)
    cm = metrics.confusion_matrix(np.concatenate(gt_all), np.concatenate(pred_all),
                                  len(CLASS_NAMES))
    labels = ["background"] + CLASS_NAMES[1:]
    results = {
        "mAP50": float(maps[0]),
        "mAP75": float(maps[5]),
        "mAP50_95": float(maps.mean()),
        "mean_IoU": float(np.mean(ious)),
        "confusion_matrix": {"labels": labels, "counts": cm.tolist()},
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    visualize.plot_iou_histogram(ious, os.path.join(args.out, "iou_histogram.png"))
    visualize.plot_map_curve(metrics.IOU_THRESHOLDS, maps, os.path.join(args.out, "map_curve.png"))
    visualize.plot_confusion_matrix(cm, labels, os.path.join(args.out, "confusion_matrix.png"))

    for key in ["mAP50", "mAP75", "mAP50_95", "mean_IoU"]:
        print("{:<9} {:.3f}".format(key, results[key]))


if __name__ == "__main__":
    main()
