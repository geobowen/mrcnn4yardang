"""Dataset loader for the yardang patches.

Layout of a split directory (as in the Zenodo archive)::

    pic/<name>.tif                                 image patch
    cv2_mask/<name>.png                            instance mask, value k = k-th instance
    labelme_json/<name>_json/label_names.txt       line k = name of instance k
"""
import os
import re

import numpy as np
from PIL import Image

from mrcnn import utils
from yardang.config import CLASS_NAMES


def parse_class(instance_name):
    """'long-ridge2141' -> 'long-ridge'."""
    name = re.sub(r"\d+$", "", instance_name.strip())
    if name not in CLASS_NAMES[1:]:
        raise ValueError("Unknown yardang label: {!r}".format(instance_name))
    return name


def read_label_names(label_dir):
    """Instance names 1..N from a labelme_json/<name>_json folder."""
    with open(os.path.join(label_dir, "label_names.txt"), encoding="utf-8") as f:
        names = [line.strip() for line in f if line.strip()]
    return names[1:]  # drop _background_


class YardangDataset(utils.Dataset):

    def load_split(self, split_dir):
        for class_id, name in enumerate(CLASS_NAMES[1:], start=1):
            self.add_class("yardang", class_id, name)
        image_dir = os.path.join(split_dir, "pic")
        for file_name in sorted(os.listdir(image_dir)):
            stem = os.path.splitext(file_name)[0]
            self.add_image(
                "yardang", image_id=stem,
                path=os.path.join(image_dir, file_name),
                mask_path=os.path.join(split_dir, "cv2_mask", stem + ".png"),
                label_dir=os.path.join(split_dir, "labelme_json", stem + "_json"))

    def load_mask(self, image_id):
        info = self.image_info[image_id]
        index_mask = np.array(Image.open(info["mask_path"]))
        names = read_label_names(info["label_dir"])
        masks = index_mask[..., None] == np.arange(1, len(names) + 1)
        class_ids = np.array([self.class_names.index(parse_class(n)) for n in names],
                             dtype=np.int32)
        return masks, class_ids
