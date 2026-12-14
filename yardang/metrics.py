"""Evaluation metrics: per-patch AP, per-patch IoU and confusion matrix."""
import numpy as np

from mrcnn import utils

IOU_THRESHOLDS = np.round(np.arange(0.5, 1.0, 0.05), 2)


def patch_ap(gt_boxes, gt_class_ids, gt_masks, r):
    """AP of one patch at each IoU threshold (Matterport compute_ap)."""
    return np.array([
        utils.compute_ap(gt_boxes, gt_class_ids, gt_masks,
                         r["rois"], r["class_ids"], r["scores"], r["masks"],
                         iou_threshold=float(t))[0]
        for t in IOU_THRESHOLDS])


def patch_iou(gt_masks, pred_masks):
    """IoU between the union of GT masks and the union of predicted masks."""
    gt = gt_masks.any(axis=-1)
    pred = pred_masks.any(axis=-1) if pred_masks.shape[-1] else np.zeros_like(gt)
    union = np.logical_or(gt, pred).sum()
    return np.logical_and(gt, pred).sum() / union if union else 1.0


def match_instances(gt_class_ids, gt_masks, pred_class_ids, pred_scores, pred_masks,
                    iou_threshold=0.5):
    """One-to-one class-agnostic matching by mask IoU, highest score first.

    Returns paired arrays (gt, pred) of class ids; 0 marks a miss or false positive.
    """
    gt_used = np.zeros(len(gt_class_ids), bool)
    pairs = []
    if len(gt_class_ids) and len(pred_class_ids):
        overlaps = utils.compute_overlaps_masks(pred_masks, gt_masks)
        for p in np.argsort(-pred_scores):
            ious = np.where(gt_used, -1.0, overlaps[p])
            g = int(np.argmax(ious))
            if ious[g] >= iou_threshold:
                gt_used[g] = True
                pairs.append((gt_class_ids[g], pred_class_ids[p]))
            else:
                pairs.append((0, pred_class_ids[p]))
    else:
        pairs += [(0, c) for c in pred_class_ids]
    pairs += [(c, 0) for c in np.asarray(gt_class_ids)[~gt_used]]
    gt, pred = zip(*pairs) if pairs else ((), ())
    return np.array(gt, int), np.array(pred, int)


def confusion_matrix(gt, pred, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(cm, (gt, pred), 1)
    return cm
