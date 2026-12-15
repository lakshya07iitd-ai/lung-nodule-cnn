"""Cut a 64 mm cube around every labelled nodule, resampled to 1 mm voxels.

    py src/crops.py                 # all nodules in data/labels.csv
    py src/crops.py --limit 20      # quick test on the first 20 scans

Reads data/labels.csv (from labels.py) and crops every nodule with diameter >= 3 mm,
including the ambiguous ones (label -1), so the labelling rule can be changed later
without cropping again. Writes one int16 file per nodule:
    data/crops/<nodule_id>.npy      shape (64, 64, 64), Hounsfield units, axes (row, col, slice)
plus data/crops/index.csv, data/crops/errors.csv and data/crops/check.png.
Already-saved nodules are skipped, so the script can be stopped and restarted.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import pylidc as pl
from scipy.ndimage import map_coordinates

SIZE = 64        # voxels per side, 1 mm each
FILL = -1024     # air, used outside the scan
CLIP = (-1024, 3071)


def crop_cube(vol, centre, spacing, size=SIZE):
    half = (size - 1) / 2.0
    offs = np.arange(size) - half  # mm offsets from the centre
    axes = [centre[i] + offs / spacing[i] for i in range(3)]
    grid = np.meshgrid(*axes, indexing="ij")
    cube = map_coordinates(vol, grid, order=1, mode="constant", cval=FILL)
    return np.clip(cube, *CLIP).astype(np.int16)


def save_check(paths, out, n=16):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = paths[:n]
    if not paths:
        return
    cols = 4
    rows = int(np.ceil(len(paths) / cols))
    fig, axes = plt.subplots(rows, cols * 2, figsize=(cols * 2 * 1.6, rows * 1.7))
    axes = np.atleast_2d(axes)
    for k, p in enumerate(paths):
        c = np.load(p)
        r, j = divmod(k, cols)
        axes[r, 2 * j].imshow(c[:, :, SIZE // 2], cmap="gray", vmin=-1000, vmax=400)
        axes[r, 2 * j + 1].imshow(c[SIZE // 2, :, :].T, cmap="gray", vmin=-1000, vmax=400)
        axes[r, 2 * j].set_title(os.path.basename(p)[:-4], fontsize=6)
    for a in axes.ravel():
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle("axial and side view of each crop; the nodule should sit in the middle", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=os.path.join("data", "labels.csv"))
    ap.add_argument("--out", default=os.path.join("data", "crops"))
    ap.add_argument("--min-diameter", type=float, default=3.0)
    ap.add_argument("--limit", type=int, default=None, help="only process this many scans")
    a = ap.parse_args()

    df = pd.read_csv(a.labels)
    df = df[df.diameter_mm >= a.min_diameter].reset_index(drop=True)
    print(f"nodules to crop: {len(df)} ({int((df.label == 0).sum())} benign, "
          f"{int((df.label == 1).sum())} malignant, {int((df.label < 0).sum())} ambiguous) "
          f"from {df.series_uid.nunique()} scans, {df.patient_id.nunique()} patients")
    os.makedirs(a.out, exist_ok=True)

    groups = list(df.groupby("series_uid"))
    if a.limit:
        groups = groups[: a.limit]

    rows, errors, done_paths = [], [], []
    t0 = time.time()
    for g, (uid, nods) in enumerate(groups, 1):
        todo = [r for r in nods.itertuples() if not os.path.exists(os.path.join(a.out, f"{r.nodule_id}.npy"))]
        if todo:
            try:
                scan = pl.query(pl.Scan).filter(pl.Scan.series_instance_uid == uid).first()
                vol = scan.to_volume(verbose=False).astype(np.float32)
                spacing = (float(scan.pixel_spacing), float(scan.pixel_spacing), float(scan.slice_spacing))
                for r in todo:
                    cube = crop_cube(vol, (r.c_row, r.c_col, r.c_slice), spacing)
                    np.save(os.path.join(a.out, f"{r.nodule_id}.npy"), cube)
            except Exception as e:  # missing files, unreadable slices
                errors.append(dict(series_uid=uid, patient_id=nods.patient_id.iloc[0], error=repr(e)[:300]))
                print(f"  failed {nods.patient_id.iloc[0]}: {repr(e)[:120]}")
                continue
        for r in nods.itertuples():
            p = os.path.join(a.out, f"{r.nodule_id}.npy")
            if os.path.exists(p):
                rows.append(dict(nodule_id=r.nodule_id, patient_id=r.patient_id, series_uid=uid,
                                 label=r.label, diameter_mm=r.diameter_mm,
                                 malignancy_median=r.malignancy_median, path=p))
                done_paths.append(p)
        if g % 20 == 0 or g == len(groups):
            el = time.time() - t0
            print(f"{g}/{len(groups)} scans, {len(rows)} crops, {el / 60:.1f} min, "
                  f"~{el / g * (len(groups) - g) / 60:.0f} min left")

    idx = pd.DataFrame(rows)
    idx.to_csv(os.path.join(a.out, "index.csv"), index=False)
    pd.DataFrame(errors, columns=["series_uid", "patient_id", "error"]).to_csv(
        os.path.join(a.out, "errors.csv"), index=False)
    save_check(done_paths, os.path.join(a.out, "check.png"))
    print(f"saved {len(idx)} crops, {len(errors)} scans failed")
    if len(idx):
        print("label counts (-1 = ambiguous):", idx.label.value_counts().sort_index().to_dict(),
              "| patients:", idx.patient_id.nunique())
        c = np.load(idx.path.iloc[0])
        print(f"first crop {c.shape} {c.dtype} min {c.min()} max {c.max()} centre {c[32, 32, 32]}")
    print(f"look at {os.path.join(a.out, 'check.png')}")


if __name__ == "__main__":
    main()
