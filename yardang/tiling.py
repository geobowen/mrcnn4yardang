"""Prediction on images larger than the 512 x 512 training patches.

The image is cut into overlapping tiles. Detections are pasted into one
instance raster in descending score order. A detection that overlaps an
existing instance by at least `merge_threshold` (measured inside the area both
tiles cover) is merged into it; otherwise it becomes a new instance.
"""
import numpy as np

from yardang.config import CLASS_NAMES


def _starts(length, tile_size, stride):
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] + tile_size < length:
        starts.append(length - tile_size)
    return starts


def tile_windows(height, width, tile_size=512, overlap=128):
    stride = tile_size - overlap
    return [(y, x) for y in _starts(height, tile_size, stride)
            for x in _starts(width, tile_size, stride)]


def detect_tiles(model, image, tile_size=512, overlap=128):
    """Run the model on every tile; return detections in image coordinates."""
    h, w = image.shape[:2]
    padded = np.pad(image, ((0, max(0, tile_size - h)), (0, max(0, tile_size - w)), (0, 0)),
                    mode="constant")
    detections = []
    for y, x in tile_windows(padded.shape[0], padded.shape[1], tile_size, overlap):
        tile = padded[y:y + tile_size, x:x + tile_size]
        if not tile.any():
            continue
        r = model.detect([tile], verbose=0)[0]
        for i in range(len(r["class_ids"])):
            y1, x1, y2, x2 = r["rois"][i]
            mask = r["masks"][y1:y2, x1:x2, i][:max(0, h - y - y1), :max(0, w - x - x1)]
            if mask.any():
                detections.append(dict(score=float(r["scores"][i]),
                                       class_id=int(r["class_ids"][i]),
                                       y=y + int(y1), x=x + int(x1), mask=mask,
                                       window=(y, x, y + tile_size, x + tile_size)))
    return detections


def merge_detections(detections, shape, merge_threshold=0.5, min_area=10):
    """Return an int32 instance raster and a list of per-instance records."""
    raster = np.zeros(shape, dtype=np.int32)
    class_ids, scores, areas, windows = [0], [0.0], [0], [None]

    for det in sorted(detections, key=lambda d: -d["score"]):
        m, y, x = det["mask"], det["y"], det["x"]
        region = raster[y:y + m.shape[0], x:x + m.shape[1]]
        taken = region[m]
        free = m & (region == 0)
        wy0, wx0, wy1, wx1 = det["window"]

        best_id, best_overlap = 0, 0.0
        if taken.any():
            counts = np.bincount(taken[taken > 0])
            for k in np.nonzero(counts)[0]:
                ky0, kx0, ky1, kx1 = windows[k]
                new_part = m[max(0, ky0 - y):max(0, ky1 - y), max(0, kx0 - x):max(0, kx1 - x)].sum()
                old_part = (raster[wy0:wy1, wx0:wx1] == k).sum()
                overlap = counts[k] / float(max(1, min(new_part, old_part)))
                if overlap > best_overlap:
                    best_id, best_overlap = int(k), overlap

        if best_overlap >= merge_threshold:
            region[free] = best_id
            areas[best_id] += int(free.sum())
            ky0, kx0, ky1, kx1 = windows[best_id]
            windows[best_id] = (min(ky0, wy0), min(kx0, wx0), max(ky1, wy1), max(kx1, wx1))
        elif free.sum() >= min_area:
            region[free] = len(class_ids)
            class_ids.append(det["class_id"])
            scores.append(det["score"])
            areas.append(int(free.sum()))
            windows.append(det["window"])

    records = [dict(id=k, class_name=CLASS_NAMES[class_ids[k]],
                    score=round(scores[k], 4), area_px=areas[k])
               for k in range(1, len(class_ids))]
    return raster, records


def predict_large_image(model, image, tile_size=512, overlap=128, merge_threshold=0.5):
    detections = detect_tiles(model, image, tile_size, overlap)
    return merge_detections(detections, image.shape[:2], merge_threshold)


def read_raster(path):
    """First three bands as an [H, W, 3] uint8 array, plus georeferencing."""
    from osgeo import gdal
    ds = gdal.Open(path)
    image = np.dstack([ds.GetRasterBand(b + 1).ReadAsArray() for b in range(3)])
    return image.astype(np.uint8), (ds.GetGeoTransform(), ds.GetProjection())


def write_raster(path, array, geo):
    from osgeo import gdal
    ds = gdal.GetDriverByName("GTiff").Create(path, array.shape[1], array.shape[0], 1,
                                              gdal.GDT_Int32, options=["COMPRESS=LZW"])
    ds.SetGeoTransform(geo[0])
    ds.SetProjection(geo[1])
    ds.GetRasterBand(1).WriteArray(array)
    ds = None
