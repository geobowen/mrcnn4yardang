"""Save prediction and evaluation figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mrcnn import visualize as mvis
from yardang.config import CLASS_NAMES

# long-ridge red, mesa yellow, whaleback blue (as in the paper figures)
CLASS_COLORS = {1: (1.0, 0.0, 0.0), 2: (1.0, 1.0, 0.0), 3: (0.0, 0.4, 1.0)}


def save_instances(image, r, out_path):
    """Image with predicted outlines coloured by class."""
    h, w = image.shape[:2]
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    mvis.display_instances(image, r["rois"], r["masks"], r["class_ids"], CLASS_NAMES,
                           ax=ax, show_mask=False, show_bbox=False,
                           colors=[CLASS_COLORS[c] for c in r["class_ids"]],
                           captions=[""] * len(r["class_ids"]))
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    fig.savefig(out_path)
    plt.close(fig)


def save_differences(image, gt_boxes, gt_class_ids, gt_masks, r, out_path):
    """GT (green) vs. predictions (red)."""
    fig, ax = plt.subplots(figsize=(10, 10))
    mvis.display_differences(image, gt_boxes, gt_class_ids, gt_masks,
                             r["rois"], r["class_ids"], r["scores"], r["masks"],
                             CLASS_NAMES, ax=ax, show_box=False)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_iou_histogram(ious, out_path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(ious, bins=np.linspace(0, 1, 11), edgecolor="black")
    ax.set_xlabel("IoU")
    ax.set_ylabel("Number of patches")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_map_curve(iou_thresholds, maps, out_path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(iou_thresholds, maps, marker="o")
    ax.set_xlabel("IoU threshold")
    ax.set_ylabel("mAP")
    ax.set_ylim(0, 1)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm, labels, out_path):
    """Row-normalised confusion matrix."""
    rows = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, rows, out=np.zeros(cm.shape), where=rows > 0)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(norm, cmap="Oranges", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, "{:.2f}".format(norm[i, j]), ha="center", va="center")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
