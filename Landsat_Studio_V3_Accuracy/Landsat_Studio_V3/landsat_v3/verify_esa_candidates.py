
from pathlib import Path
from contextlib import ExitStack

import numpy as np
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parents[1]

REVIEW = ROOT / "outputs" / "reference_review"

LANDSAT = (
    Path.home()
    / "Documents"
    / "Landsat_Results"
    / "run_20261127_011113_610348"
)

REFERENCE = ROOT / "outputs" / "reference"

INPUT = REVIEW / "ESA_Barren_Training_Candidates.csv"

df = pd.read_csv(INPUT)

print("\n=== ESA REFERENCE VERIFICATION ===")
print("Input candidates:", len(df))

# Convert pixel centers into raster indices
df["row"] = np.floor(df["row"]).astype(int)
df["column"] = np.floor(df["column"]).astype(int)

df = df.drop_duplicates(["row", "column"])

# Verify original spatial split
split = pd.read_csv(
    ROOT / "outputs" / "rf_baseline" / "spatial_split.csv"
)

split_lookup = {
    (int(r.row), int(r.column)): r.split
    for r in split.itertuples()
}

df["verified_split"] = [
    split_lookup.get(
        ((r // 128) * 128, (c // 128) * 128),
        "unknown"
    )
    for r, c in zip(df["row"], df["column"])
]

df = df[df["verified_split"] == "train"].copy()

print("Verified training candidates:", len(df))

# Required raster files
bands = [
    LANDSAT / f"Merged_B{i}.tif"
    for i in range(2, 8)
]

scene_path = LANDSAT / "Scene_source.tif"

class_path = REFERENCE / "DW_candidate_classes.tif"

quality_path = REFERENCE / "DW_quality.tif"

files = bands + [
    scene_path,
    class_path,
    quality_path
]

for path in files:
    if not path.exists():
        raise FileNotFoundError(path)

with ExitStack() as stack:

    rasters = [
        stack.enter_context(rasterio.open(path))
        for path in files
    ]

    base = rasters[0]

    # Ensure all raster grids are aligned
    for src in rasters[1:]:
        if (
            src.crs != base.crs
            or src.transform != base.transform
            or src.width != base.width
            or src.height != base.height
        ):
            raise ValueError(
                f"Raster alignment mismatch: {src.name}"
            )

    if (
        base.width != 3597
        or base.height != 3123
        or base.crs.to_epsg() != 32644
    ):
        raise ValueError("Unexpected Landsat grid")

    valid_bounds = (
        df["row"].between(0, base.height - 1)
        & df["column"].between(0, base.width - 1)
    )

    df = df[valid_bounds].copy()

    points = [
        base.xy(r, c)
        for r, c in zip(df["row"], df["column"])
    ]

    def sample_band(src, band=1):
        values = []
        for value in src.sample(
            points, indexes=band, masked=True
        ):
            values.append(
                np.nan if np.ma.is_masked(value[0])
                else float(value[0])
            )
        return np.asarray(values)

    # Read six Landsat spectral bands
    for i, src in enumerate(rasters[:6], start=2):
        df[f"B{i}"] = sample_band(src)

    spectral = df[
        [f"B{i}" for i in range(2, 8)]
    ].to_numpy()

    df["bands_valid"] = np.isfinite(
        spectral
    ).all(axis=1)

    df["scene_source"] = sample_band(rasters[6])

    df["DW_class"] = sample_band(rasters[7])

    df["DW_confidence"] = sample_band(
        rasters[8], 1
    )

    df["DW_purity"] = sample_band(
        rasters[8], 2
    )

    df["DW_coverage"] = sample_band(
        rasters[8], 3
    )

# Valid Landsat measurements
df["valid_landsat"] = (
    df["bands_valid"]
    & df["scene_source"].isin([1, 2, 3])
)

# Identify original high-quality labels
strong_other = (
    df["DW_class"].isin([0, 1, 4, 6])
    & (df["DW_confidence"] >= 0.60)
    & (df["DW_purity"] >= 0.80)
    & (df["DW_coverage"] >= 0.999)
)

existing_bare = (
    (df["DW_class"] == 7)
    & (df["DW_confidence"] >= 0.40)
    & (df["DW_purity"] >= 0.80)
    & (df["DW_coverage"] >= 0.999)
)

df["reference_status"] = np.select(
    [
        ~df["valid_landsat"],
        strong_other,
        existing_bare,
        df["DW_class"] == 7
    ],
    [
        "Invalid Landsat",
        "Strong label conflict",
        "Existing bare reference",
        "DW bare agreement"
    ],
    default="Needs cross-check"
)

eligible = df[
    df["reference_status"].isin([
        "DW bare agreement",
        "Needs cross-check"
    ])
].copy()

print("\nValid Landsat candidates:")
print(int(df["valid_landsat"].sum()))

print("\nDynamic World class distribution:")
print(df["DW_class"].value_counts(dropna=False))

print("\nReference verification results:")
print(df["reference_status"].value_counts())

print("\nRemaining supplementary candidates:")
print(len(eligible))

print("\nCandidates with 90% ESA coverage:")
print(
    int((eligible["ESA_Bare_Fraction"] >= 0.90).sum())
)

print("\nCandidates with 99% ESA coverage:")
print(
    int((eligible["ESA_Bare_Fraction"] >= 0.99).sum())
)

# Export reports without modifying original dataset
df.to_csv(
    REVIEW / "ESA_Barren_Verification_Report.csv",
    index=False
)

eligible.to_csv(
    REVIEW / "ESA_Barren_Eligible_Candidates.csv",
    index=False
)

print("\nVerification completed.")
print("Original training labels unchanged.")
print("Existing models unchanged.")
print("Reports saved in:", REVIEW)