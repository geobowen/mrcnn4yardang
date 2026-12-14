# Data

Download `mrcnn4yardang_data.zip` from https://doi.org/10.5281/zenodo.4108325 and unzip it here.
The data are in `mrcnn4yardang_data/samples/`:

```
train_data/      719 patches
val_data/         90 patches
test_data_mod/    90 patches
```

Each split contains:

| Path | Content |
|---|---|
| `pic/<name>.tif` | 512 x 512 RGBA image patch |
| `cv2_mask/<name>.png` | instance mask (0 = background, k = k-th yardang) |
| `labelme_json/<name>_json/label_names.txt` | line k = name of instance k, e.g. `mesa7` |
| `json/<name>.json` | original LabelMe annotation |

The JSON files contain 7,639 polygons, as reported in the paper. The masks contain 7,619 instances,
because 20 polygons share their label name with another polygon in the same patch and were merged
by `labelme_json_to_dataset`.
