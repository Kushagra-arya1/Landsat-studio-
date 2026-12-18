
from pathlib import Path
from collections import Counter
import shutil
import json
import hashlib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "outputs" / "transformer_baseline_dataset"

DESTINATION = ROOT / "outputs" / "transformer_improved_dataset"

REFERENCE = (
    ROOT / "outputs" / "reference_review"
    / "ESA_Barren_Selected_PseudoLabels.csv"
)

SPLIT_FILE = (
    ROOT / "outputs" / "rf_baseline"
    / "spatial_split.csv"
)

TILE_SIZE = 128
BARREN_CLASS = 5

CLASS_NAMES = {
    0: "Ignored",
    1: "Forest",
    2: "Agriculture",
    3: "Water",
    4: "Built-up",
    5: "Barren land"
}

print("\n=== IMPROVED DATASET GENERATION ===")

# 1. Verify input files

for path in [SOURCE, REFERENCE, SPLIT_FILE]:
    if not path.exists():
        raise FileNotFoundError(path)

if DESTINATION.exists():
    raise FileExistsError(
        f"Destination already exists: {DESTINATION}"
    )

# 2. Load supplementary candidates

df = pd.read_csv(REFERENCE)

df["row"] = np.floor(df["row"]).astype(int)
df["column"] = np.floor(df["column"]).astype(int)

df = df.drop_duplicates(["row", "column"])

print("Unique supplementary candidates:", len(df))

# 3. Load original spatial split

split = pd.read_csv(SPLIT_FILE)

split_lookup = {
    (int(r.row), int(r.column)): r.split
    for r in split.itertuples()
}

# 4. Calculate original class distribution

def count_classes(folder):

    counts = np.zeros(6, dtype=np.int64)

    for path in folder.rglob("train_*.npz"):

        with np.load(path) as data:

            y = data["y"]

            if not np.isin(y, range(6)).all():
                raise ValueError(
                    f"Unexpected class IDs: {path}"
                )

            counts += np.bincount(
                y.ravel().astype(int),
                minlength=6
            )

    return counts


before = count_classes(SOURCE)

if before[1:].sum() == 0:
    raise ValueError("No original training labels found")

print("\nOriginal training distribution:")

for i in range(1, 6):
    print(CLASS_NAMES[i], ":", before[i])

# 5. Locate original training patches

patch_lookup = {}

for path in SOURCE.rglob("train_*.npz"):

    parts = path.stem.split("_")

    row = int(parts[-2])
    column = int(parts[-1])

    key = (row, column)

    if key in patch_lookup:
        raise ValueError(
            f"Duplicate training patch: {key}"
        )

    patch_lookup[key] = path

print("\nOriginal training patches:", len(patch_lookup))

# 6. Copy original dataset

shutil.copytree(SOURCE, DESTINATION)

# 7. Check supplementary candidates

results = []
updates = {}

for record in df.to_dict("records"):

    row = int(record["row"])
    column = int(record["column"])

    block_row = (row // TILE_SIZE) * TILE_SIZE
    block_col = (column // TILE_SIZE) * TILE_SIZE

    key = (block_row, block_col)

    record["old_label"] = None

    if split_lookup.get(key) != "train":

        record["status"] = "Excluded: non-training region"

    elif key not in patch_lookup:

        record["status"] = "Excluded: missing training patch"

    elif not (0 <= row < 3123 and 0 <= column < 3597):

        record["status"] = "Excluded: outside raster"

    else:

        local_row = row - block_row
        local_col = column - block_col

        source_patch = patch_lookup[key]

        with np.load(source_patch) as data:

            old_label = int(
                data["y"][local_row, local_col]
            )

            spectrum = data["x"][
                :, local_row, local_col
            ]

        record["old_label"] = old_label

        if not np.isfinite(spectrum).all():

            record["status"] = "Excluded: invalid spectrum"

        elif old_label == BARREN_CLASS:

            record["status"] = "Existing barren label"

        elif old_label != 0:

            record["status"] = "Excluded: existing class conflict"

        else:

            updates.setdefault(key, []).append(
                (local_row, local_col)
            )

            record["status"] = "Added supplementary label"

    results.append(record)

# 8. Update copied training patches only

for key, pixels in updates.items():

    source_patch = patch_lookup[key]

    relative_path = source_patch.relative_to(SOURCE)

    destination_patch = DESTINATION / relative_path

    with np.load(destination_patch) as data:

        arrays = {
            name: data[name].copy()
            for name in data.files
        }

    for local_row, local_col in pixels:

        arrays["y"][local_row, local_col] = BARREN_CLASS

    np.savez_compressed(destination_patch, **arrays)

# 9. Verify validation and test patches unchanged

def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


verified = 0

for pattern in ["val_*.npz", "test_*.npz"]:

    for source_file in SOURCE.rglob(pattern):

        relative = source_file.relative_to(SOURCE)

        destination_file = DESTINATION / relative

        if file_hash(source_file) != file_hash(destination_file):

            raise RuntimeError(
                f"Evaluation patch modified: {relative}"
            )

        verified += 1

# 10. Calculate improved class distribution

after = count_classes(DESTINATION)

added = sum(len(pixels) for pixels in updates.values())

assert after[5] - before[5] == added
assert np.array_equal(before[1:5], after[1:5])
assert before[0] - after[0] == added

report = pd.DataFrame(results)

report.to_csv(
    DESTINATION / "supplementary_label_report.csv",
    index=False
)

# 11. Save improvement metadata

summary = {
    "dataset_type": "experimental_improved_dataset",
    "source_dataset": SOURCE.name,
    "supplementary_candidates": len(df),
    "added_barren_labels": added,
    "modified_training_patches": len(updates),
    "verified_evaluation_patches": verified,
    "before": {
        CLASS_NAMES[i]: int(before[i])
        for i in range(6)
    },
    "after": {
        CLASS_NAMES[i]: int(after[i])
        for i in range(6)
    },
    "selection_status": dict(
        Counter(report["status"])
    ),
    "reference_type": "Supplementary pseudo-labels"
}

with open(
    DESTINATION / "improvement_summary.json",
    "w"
) as file:

    json.dump(summary, file, indent=4)

# 12. Display final results

print("\nCandidate selection results:")
print(report["status"].value_counts())

print("\n=== BEFORE VS AFTER ===")

for i in range(1, 6):

    print(
        f"{CLASS_NAMES[i]:15s}"
        f"{before[i]:10d} -> {after[i]:10d}"
    )

print("\nNew barren labels added:", added)

print("Modified training patches:", len(updates))

print("Unchanged evaluation patches:", verified)

print("\nOriginal dataset preserved.")
print("Original trained models preserved.")
print("Improved dataset saved at:")
print(DESTINATION)
