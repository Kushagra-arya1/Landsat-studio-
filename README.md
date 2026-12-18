
# Landsat Studio
### AI-Powered Geospatial Analysis Platform

Developed by **Kushagra Arya**

## Overview

Landsat Studio is an integrated geospatial analysis platform that combines satellite image processing, remote sensing, machine learning, deep learning, GIS, terrain analysis and hydrological modelling.

The platform uses real satellite and geospatial datasets to support environmental analysis, land cover mapping and watershed studies.

## Project Modules

| Version | Module | Status |
|---------|--------|--------|
| V1 | Satellite Image Processing | Implemented |
| V2 | Satellite Image Mosaicking | Implemented |
| V3 | AI-Based Land Cover Classification | Implemented |
| V4 | Terrain and Hydrological Analysis | Implemented |
| V4.1 | RUSLE Soil Erosion Modelling | Under Development |

## V1 - Satellite Image Processing

- Landsat 8 and Landsat 9 image processing
- Multispectral band processing
- Reflectance conversion
- RGB composite generation
- Spectral indices
- GeoTIFF output generation
- Interactive Streamlit interface

## V2 - Satellite Image Mosaicking

- Multiple satellite scene integration
- Coordinate reference system alignment
- Raster resampling and mosaicking
- Basin boundary clipping
- Scene source mapping
- Statistical analysis
- Multi-date satellite imagery processing

## V3 - AI-Based Land Cover Classification

### Models

- Random Forest
- SegFormer-B0
- Prithvi-EO 2.0
- Class-specific weighted ensemble

### Land Cover Classes

1. Forest and natural vegetation
2. Agriculture
3. Water
4. Built-up areas
5. Barren land

### Features

- Dynamic World reference data
- ESA-based supplementary pseudo-label screening
- Geographically separated training and evaluation
- Class imbalance handling
- Classification maps
- Confidence and model agreement maps
- Land cover area statistics
- Model performance comparison

### Held-Out Ensemble Evaluation

| Metric | Value |
|--------|------:|
| Overall reference agreement | 98.80% |
| Macro F1 | 83.67% |
| Mean IoU | 80.11% |
| Forest F1 | 99.17% |
| Agriculture F1 | 99.23% |
| Water F1 | 99.66% |
| Built-up F1 | 94.56% |
| Barren Land F1 | 25.71% |

These results represent agreement with the available held-out
reference labels, not independently field-verified accuracy.
Barren land classification remains a limitation.

## V4 - Terrain and Hydrological Analysis

- Digital Elevation Model processing
- Basin boundary analysis
- Slope and aspect mapping
- Hillshade generation
- Flow direction and accumulation
- Drainage network extraction
- Strahler stream ordering
- Drainage density estimation
- Elevation profiles
- Interactive 3D terrain visualization
- Land cover and terrain integration

Hydrological analysis uses DEM-derived potential drainage
networks. Results are sensitive to DEM resolution, stream
thresholds and upstream boundary conditions.

## System Architecture

```mermaid
flowchart TD
    A[Satellite and Geospatial Data] --> B[V1 - Image Processing]
    B --> C[V2 - Image Mosaicking]
    C --> D[V3 - AI Classification]
    E[Digital Elevation Model] --> F[V4 - Terrain and Hydrology]
    D --> G[Land Cover and Terrain Integration]
    F --> G
    G --> H[V4.1 - Future Soil Erosion Modelling]
```

## Technology Stack

- Python
- Streamlit
- NumPy
- Pandas
- Rasterio
- GeoPandas
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- TerraTorch
- WhiteboxTools
- Google Earth Engine
- Google Colab
- Git and GitHub

## Data Sources

- USGS Landsat 8 and Landsat 9
- Google Dynamic World
- ESA WorldCover
- Sentinel-2 imagery
- Digital Elevation Models
- Basin boundary shapefiles

## Installation

The current version is developed for Windows.

Clone the repository:

```bash
git clone https://github.com/Kushagra-arya1/Landsat-studio-.git
cd Landsat-studio-
```

A compatible Python environment, dependencies, geospatial
datasets and trained model files are required.

Portable installation and demonstration packages are
currently being prepared.

## Running the Application

After installing the required dependencies and configuring
the data paths, launch:

```bat
Start_Landsat.bat
```

The applications use the following local ports:

| Version | Port |
|---------|------|
| V1 | 8501 |
| V2 | 8502 |
| V3 | 8503 |
| V4 | 8504 |

## Repository Structure

```text
Landsat-Studio/
├── landsat_web/
├── Landsat_Studio_V2/
├── Landsat_Studio_V3_Accuracy/
├── Landsat_Studio_V4/
├── Start_Landsat.bat
├── .gitignore
└── README.md
```

## Future Development

- RUSLE-based soil erosion modelling
- Modular FastAPI backend
- Unified geospatial web interface
- Cloud deployment
- Improved portability and reproducibility

## Scientific Limitations

The platform is a research-oriented prototype. Model outputs
and hydrological estimates require appropriate independent
validation before operational or scientific decision-making.

Large datasets, model weights and generated outputs are
not included in this initial source-code repository.

## Author

**Kushagra Arya**

AI/ML | Python | Remote Sensing | Geospatial Analysis
