from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "outputs" / "reference"

COLORS = np.array([
    [65, 155, 223],
    [57, 125, 73],
    [136, 176, 83],
    [122, 135, 198],
    [228, 150, 53],
    [223, 195, 90],
    [196, 40, 27],
    [165, 155, 143],
    [179, 159, 225],
], dtype=np.uint8)

with rasterio.open(
    REFERENCE / "DW_candidate_classes.tif"
) as src:

    labels = src.read(
        1,
        out_shape=(1041, 1199),
        resampling=rasterio.enums.Resampling.nearest
    )

rgb = np.full(
    (*labels.shape, 3),
    255,
    dtype=np.uint8
)

for i in range(9):
    rgb[labels == i] = COLORS[i]

output = REFERENCE / "DW_reference_preview.png"

Image.fromarray(rgb).save(output)

print("Reference preview generated successfully.")
print(output)