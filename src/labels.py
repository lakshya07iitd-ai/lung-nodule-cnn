"""Nodule-level labels from the LIDC-IDRI annotations. Reads no images.

    py src/labels.py

Some patients have two CT scans, so the nodule id includes the end of the scan's series UID.

Rules:
  - cluster the readers' marks into physical nodules
  - keep nodules marked by >= 3 readers
  - median malignancy rating: 1-2 benign (0), 4-5 malignant (1), 2.5 to 3.5 left as -1
Writes data/labels.csv and prints class counts.
"""
import os
import sys

import numpy as np
import pandas as pd
import pylidc as pl

MIN_READERS = 3
OUT = os.path.join("data", "labels.csv")


def main():
    scans = pl.query(pl.Scan).all()
    print(f"scans in pylidc database: {len(scans)}")

    rows = []
    for scan in scans:
        clusters = scan.cluster_annotations()
        for i, cluster in enumerate(clusters):
            n_readers = len(cluster)
            if n_readers < MIN_READERS:
                continue
            med = float(np.median([a.malignancy for a in cluster]))
            if med <= 2:
                label = 0
            elif med >= 4:
                label = 1
            else:
                label = -1  # median 2.5, 3 or 3.5
            cen = np.mean([a.centroid for a in cluster], axis=0)  # (row, col, slice) voxel index
            rows.append(
                dict(
                    nodule_id=f"{scan.patient_id}_{scan.series_instance_uid[-6:]}_n{i}",
                    patient_id=scan.patient_id,
                    series_uid=scan.series_instance_uid,
                    n_readers=n_readers,
                    diameter_mm=float(np.mean([a.diameter for a in cluster])),
                    malignancy_median=med,
                    label=label,
                    c_row=cen[0],
                    c_col=cen[1],
                    c_slice=cen[2],
                    pixel_spacing=float(scan.pixel_spacing),
                    slice_thickness=float(scan.slice_thickness),
                    slice_spacing=float(scan.slice_spacing),
                )
            )

    df = pd.DataFrame(rows)
    assert df.nodule_id.is_unique, "duplicate nodule ids"
    os.makedirs("data", exist_ok=True)
    df.to_csv(OUT, index=False)

    kept = df[df.label >= 0]
    print(f"nodules with >= {MIN_READERS} readers: {len(df)}")
    print(f"excluded as ambiguous (median ~3): {(df.label < 0).sum()}")
    print("class counts (0 = benign, 1 = malignant):")
    print(kept.label.value_counts().sort_index().to_string())
    print(f"unique patients in kept set: {kept.patient_id.nunique()}")
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
