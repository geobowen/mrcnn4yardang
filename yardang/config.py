"""Mask R-CNN configuration used in Gao et al. (2021)."""
from mrcnn.config import Config

CLASS_NAMES = ["BG", "long-ridge", "mesa", "whaleback"]

# Training schedule. Matterport's `epochs` is the final epoch index.
HEADS_EPOCHS = 2
ALL_EPOCHS = 40


class YardangConfig(Config):
    NAME = "yardang"
    BACKBONE = "resnet101"
    GPU_COUNT = 1
    IMAGES_PER_GPU = 1
    NUM_CLASSES = len(CLASS_NAMES)
    IMAGE_RESIZE_MODE = "none"
    IMAGE_MIN_DIM = 512
    IMAGE_MAX_DIM = 512
    RPN_ANCHOR_SCALES = (16, 32, 64, 128, 256)
    STEPS_PER_EPOCH = 240
    VALIDATION_STEPS = 30
    DETECTION_MIN_CONFIDENCE = 0.7


class InferenceConfig(YardangConfig):
    DETECTION_MAX_INSTANCES = 500
