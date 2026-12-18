from pathlib import Path

import numpy as np
import rasterio
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "outputs" / "reference"

CLASSES = [
    "Water",
    "Trees",
    "Grass",
    "Flooded vegetation",
    "Crops",
    "Shrub and scrub",
    "Built-up",
    "Bare land",
    "Snow and ice",
]

THRESHOLDS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

print("Landsat Studio V3")
print("Reference Quality Analysis")

totals = np.zeros(9, dtype=np.int64)
confidence_sum = np.zeros(9)
purity_sum = np.zeros(9)
coverage_sum = np.zeros(9)

threshold_counts = np.zeros(
    (9, len(THRESHOLDS)), dtype=np.int64
)

with rasterio.open(
    REFERENCE / "DW_candidate_classes.tif"
) as labels, rasterio.open(
    REFERENCE / "DW_quality.tif"
) as quality:

    if (
        labels.shape != quality.shape
        or labels.transform != quality.transform
        or labels.crs != quality.crs
        or quality.count != 3
    ):
        raise ValueError("Raster metadata mismatch")

    for _, window in labels.block_windows(1):

        cls = labels.read(1, window=window)

        confidence, purity, coverage = quality.read(
            window=window
        )

        valid = (
            np.isin(cls, range(9))
            & np.isfinite(confidence)
            & np.isfinite(purity)
            & np.isfinite(coverage)
            & (confidence >= 0)
            & (confidence <= 1)
            & (purity >= 0)
            & (purity <= 1)
            & (coverage > 0)
            & (coverage <= 1)
        )

        for i in range(9):

            mask = (cls == i) & valid

            totals[i] += mask.sum()

            confidence_sum[i] += confidence[mask].sum(
                dtype=np.float64
            )
            purity_sum[i] += purity[mask].sum(
                dtype=np.float64
            )
            coverage_sum[i] += coverage[mask].sum(
                dtype=np.float64
            )

            for j, threshold in enumerate(THRESHOLDS):

                selected = (
                    mask
                    & (confidence >= threshold)
                    & (purity >= 0.8)
                    & (coverage >= 0.999999)
                )

                threshold_counts[i, j] += selected.sum()

rows = []

for i, name in enumerate(CLASSES):

    count = totals[i]
    denominator = max(count, 1)

    row = {
        "Class": name,
        "Total_pixels": count,
        "Mean_confidence": round(
            confidence_sum[i] / denominator, 4
        ),
        "Mean_purity": round(
            purity_sum[i] / denominator, 4
        ),
        "Mean_coverage": round(
            coverage_sum[i] / denominator, 4
        ),
    }

    for j, threshold in enumerate(THRESHOLDS):

        row[f"Conf_{threshold}"] = threshold_counts[i, j]

    rows.append(row)

report = pd.DataFrame(rows)

report.to_csv(
    REFERENCE / "reference_quality_report.csv",
    index=False
)

print("\nCLASS-WISE QUALITY REPORT\n")

print(report.to_string(index=False))

print("\nTotal valid candidate pixels:", totals.sum())

print("\nReport saved successfully.")

print(
    REFERENCE / "reference_quality_report.csv"
)
