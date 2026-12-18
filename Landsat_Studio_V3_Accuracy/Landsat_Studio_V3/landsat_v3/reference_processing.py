from pathlib import Path
from contextlib import ExitStack

import numpy as np
import rasterio
from rasterio.windows import Window


ROOT = Path(__file__).resolve().parents[3]

REFERENCE = ROOT / "Reference_Data" / "Dynamic_World_2026"

LANDSAT = (
    Path.home()
    / "Documents"
    / "Landsat_Results"
    / "run_20261127_011113_610348"
)

OUTPUT = (
    ROOT
    / "Landsat_Studio_V3_Accuracy"
    / "Landsat_Studio_V3"
    / "outputs"
    / "reference"
)

BLOCK = 128

CLASSES = [
    "water",
    "trees",
    "grass",
    "flooded_vegetation",
    "crops",
    "shrub_and_scrub",
    "built",
    "bare",
    "snow_and_ice",
]


def aggregate_reference(datasets, transform, height, width):
    """Aggregate aligned 10 m reference pixels into 30 m pixels."""

    data = np.full(
        (9, height * 3, width * 3),
        -9999,
        dtype=np.float32,
    )

    for src in datasets:
        col, row = (~src.transform) * (
            transform.c, transform.f
        )

        col = int(round(col))
        row = int(round(row))

        x1 = max(0, col)
        y1 = max(0, row)

        x2 = min(src.width, col + width * 3)
        y2 = min(src.height, row + height * 3)

        if x2 <= x1 or y2 <= y1:
            continue

        chunk = src.read(
            indexes=list(range(1, 10)),
            window=Window(
                x1, y1, x2 - x1, y2 - y1
            ),
        )

        data[
            :,
            y1 - row:y2 - row,
            x1 - col:x2 - col,
        ] = chunk

    valid = (
        np.isfinite(data).all(axis=0)
        & (data >= 0).all(axis=0)
        & (data <= 1).all(axis=0)
        & (np.abs(data.sum(axis=0) - 1) <= 0.01)
    )

    counts = valid.reshape(
        height, 3, width, 3
    ).sum(axis=(1, 3))

    clean = np.where(
        valid[None, :, :], data, 0
    )

    sums = clean.reshape(
        9, height, 3, width, 3
    ).sum(axis=(2, 4))

    probabilities = sums / np.maximum(counts, 1)

    labels = probabilities.argmax(axis=0)

    confidence = probabilities.max(axis=0)

    fine_labels = data.argmax(axis=0)

    agreement = (
        (
            fine_labels.reshape(height, 3, width, 3)
            == labels[:, None, :, None]
        )
        & valid.reshape(height, 3, width, 3)
    )

    purity = (
        agreement.sum(axis=(1, 3))
        / np.maximum(counts, 1)
    )

    coverage = counts / 9.0

    return labels, confidence, purity, coverage


def main():

    print("Landsat Studio V3")
    print("Dynamic World Reference Processing")
    print("-" * 60)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    early_files = sorted(
        (REFERENCE / "Early_October").glob("*.tif")
    )

    late_files = sorted(
        (REFERENCE / "Late_October").glob("*.tif")
    )

    print("Early October files:", len(early_files))
    print("Late October files:", len(late_files))

    if len(early_files) != 2 or len(late_files) != 2:
        raise ValueError(
            "Expected two TIFF files per period."
        )

    with rasterio.Env(
        GDAL_CACHEMAX=128 * 1024 * 1024
    ):
        with ExitStack() as stack:

            grid = stack.enter_context(
                rasterio.open(
                    LANDSAT / "Merged_B2.tif"
                )
            )

            source = stack.enter_context(
                rasterio.open(
                    LANDSAT / "Scene_source.tif"
                )
            )

            early = [
                stack.enter_context(rasterio.open(p))
                for p in early_files
            ]

            late = [
                stack.enter_context(rasterio.open(p))
                for p in late_files
            ]

            if (
                grid.shape != source.shape
                or grid.crs != source.crs
                or grid.transform != source.transform
            ):
                raise ValueError(
                    "Source raster grid mismatch."
                )

            if grid.res != (30.0, 30.0):
                raise ValueError(
                    "Expected 30 m Landsat grid."
                )

            for src in early + late:

                if (
                    src.crs != grid.crs
                    or src.res != (10.0, 10.0)
                    or src.count != 12
                    or tuple(src.descriptions[:9])
                    != tuple(CLASSES)
                    or src.transform.b != 0
                    or src.transform.d != 0
                    or src.transform.a != 10
                    or src.transform.e != -10
                ):
                    raise ValueError(
                        "Reference metadata mismatch."
                    )

                x, y = (~src.transform) * (
                    grid.transform.c,
                    grid.transform.f,
                )

                if (
                    abs(x - round(x)) > 0.000001
                    or abs(y - round(y)) > 0.000001
                ):
                    raise ValueError(
                        "Reference grid offset mismatch."
                    )

            print("Raster metadata validation passed.")
            print("Starting window-based processing...")

            profile = {
                "driver": "GTiff",
                "width": grid.width,
                "height": grid.height,
                "count": 1,
                "crs": grid.crs,
                "transform": grid.transform,
                "compress": "deflate",
                "tiled": True,
                "blockxsize": 128,
                "blockysize": 128,
            }

            label_dst = stack.enter_context(
                rasterio.open(
                    OUTPUT / "DW_candidate_classes.tif",
                    "w",
                    **profile,
                    dtype="uint8",
                    nodata=255,
                )
            )

            quality_dst = stack.enter_context(
                rasterio.open(
                    OUTPUT / "DW_quality.tif",
                    "w",
                    **{**profile, "count": 3},
                    dtype="float32",
                    nodata=-9999,
                )
            )

            quality_dst.set_band_description(
                1, "confidence"
            )

            quality_dst.set_band_description(
                2, "purity"
            )

            quality_dst.set_band_description(
                3, "coverage"
            )

            totals = np.zeros(
                9, dtype=np.int64
            )

            valid_source_count = 0

            for row in range(0, grid.height, BLOCK):

                for col in range(0, grid.width, BLOCK):

                    h = min(
                        BLOCK, grid.height - row
                    )

                    w = min(
                        BLOCK, grid.width - col
                    )

                    window = Window(col, row, w, h)

                    ids = source.read(
                        1, window=window
                    )

                    band = grid.read(
                        1, window=window
                    )

                    valid_source = (
                        np.isin(ids, [1, 2, 3])
                        & np.isfinite(band)
                        & (band != grid.nodata)
                    )

                    valid_source_count += (
                        valid_source.sum()
                    )

                    transform = grid.window_transform(
                        window
                    )

                    labels = np.full(
                        (h, w),
                        255,
                        dtype=np.uint8,
                    )

                    quality = np.full(
                        (3, h, w),
                        -9999,
                        dtype=np.float32,
                    )

                    for datasets, selected in [
                        (
                            early,
                            valid_source & (ids == 1),
                        ),
                        (
                            late,
                            valid_source
                            & np.isin(ids, [2, 3]),
                        ),
                    ]:

                        if not selected.any():
                            continue

                        cls, conf, purity, coverage = (
                            aggregate_reference(
                                datasets,
                                transform,
                                h,
                                w,
                            )
                        )

                        quality[2, selected] = (
                            coverage[selected]
                        )

                        accepted = (
                            selected & (coverage > 0)
                        )

                        labels[accepted] = cls[accepted]

                        quality[0, accepted] = (
                            conf[accepted]
                        )

                        quality[1, accepted] = (
                            purity[accepted]
                        )

                    label_dst.write(
                        labels, 1, window=window
                    )

                    quality_dst.write(
                        quality, window=window
                    )

                    totals += np.bincount(
                        labels[labels != 255],
                        minlength=9,
                    )

                progress = (
                    min(row + BLOCK, grid.height)
                    / grid.height
                    * 100
                )

                print(
                    f"Processing: {progress:.1f}%",
                    flush=True,
                )

            print("\nReference processing completed.")

            print(
                "Valid source pixels:",
                valid_source_count,
            )

            print(
                "Candidate pixels:",
                totals.sum(),
            )

            print("\nClass distribution:")

            for name, count in zip(CLASSES, totals):
                print(f"{name}: {count:,}")

            print("\nOutput folder:", OUTPUT)


if __name__ == "__main__":
    main()