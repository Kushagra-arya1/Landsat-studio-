"""Read-only DEM and basin inspection for Landsat Studio V4."""
from pathlib import Path
import argparse
import json
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.plot import plotting_extent
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def inspect(dem, basin, output):
    output.mkdir(parents=True, exist_ok=True)
    boundary = gpd.read_file(basin)
    if boundary.empty or boundary.crs is None:
        raise ValueError('Basin is empty or has no CRS.')
    if boundary.geometry.isna().any() or boundary.geometry.is_empty.any() or not boundary.geometry.is_valid.all():
        raise ValueError('Basin has missing, empty or invalid geometries; inspect before processing.')
    if not boundary.geom_type.isin(['Polygon', 'MultiPolygon']).all():
        raise ValueError('Expected polygon basin geometry.')
    area = float(boundary.to_crs('EPSG:32644').geometry.union_all().area / 1e6)
    with rasterio.open(dem) as src:
        if src.crs is None or src.count != 1:
            raise ValueError('Expected a single-band DEM with a defined CRS.')
        if src.width * src.height > 20_000_000:
            raise ValueError('Raster too large for this in-memory inspector; use a windowed version.')
        raw = src.read(1, masked=True).astype('float64').filled(np.nan)
        scale, offset = float(src.scales[0]), float(src.offsets[0])
        z = raw * scale + offset
        valid = np.isfinite(z)
        z[~valid] = np.nan
        if not valid.any():
            raise ValueError('DEM has no valid finite elevations.')
        projected = boundary.to_crs(src.crs)
        inside = geometry_mask(projected.geometry, out_shape=src.shape, transform=src.transform, invert=True)
        inside_valid = inside & valid
        def stats(mask):
            v = z[mask]
            if not v.size:
                return None
            return {'count': int(v.size), 'minimum': float(v.min()), 'maximum': float(v.max()), 'mean': float(v.mean()), 'median': float(np.median(v)), 'std': float(v.std()), 'p02': float(np.percentile(v, 2)), 'p98': float(np.percentile(v, 98))}
        nodata = src.nodata
        report = {'dem_path': str(dem), 'basin_path': str(basin), 'crs': str(src.crs), 'crs_wkt': src.crs.to_wkt(), 'projected': bool(src.crs.is_projected), 'horizontal_units': src.crs.linear_units if src.crs.is_projected else 'angular', 'elevation_units_metadata': src.units[0], 'width': src.width, 'height': src.height, 'resolution_in_crs_units': list(src.res), 'transform': list(src.transform)[:6], 'bounds': list(src.bounds), 'dtype': src.dtypes[0], 'nodata': str(nodata) if nodata is not None and not np.isfinite(nodata) else nodata, 'scale': scale, 'offset': offset, 'band_tags': src.tags(1), 'dataset_tags': src.tags(), 'valid_pixels': int(valid.sum()), 'invalid_pixels': int((~valid).sum()), 'basin_crs': str(boundary.crs), 'basin_features': len(boundary), 'basin_area_utm44_km2': area, 'basin_pixels_inside_dem_grid': int(inside.sum()), 'valid_basin_pixels': int(inside_valid.sum()), 'basin_valid_percent_within_dem_grid': float(100 * inside_valid.sum()/inside.sum()) if inside.any() else None, 'dem_statistics': stats(valid), 'basin_statistics': stats(inside_valid), 'coverage_note': 'Pixel-center mask; coverage percentage is restricted to the DEM grid, not the entire basin. Elevation units and vertical datum require confirmation.'}
        extent = plotting_extent(src)
        bounds = projected.total_bounds
        report['basin_bounds_in_dem_crs'] = bounds.tolist()
        report['basin_bounds_within_dem_bounds'] = bool(bounds[0] >= src.bounds.left and bounds[1] >= src.bounds.bottom and bounds[2] <= src.bounds.right and bounds[3] <= src.bounds.top)
        report_path = output / 'DEM_Inspection_Report.json'
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        fig, ax = plt.subplots(figsize=(11, 9))
        s = report['dem_statistics']
        im = ax.imshow(z, extent=extent, cmap='terrain', vmin=s['p02'], vmax=s['p98'] if s['p98'] > s['p02'] else s['p02']+1, interpolation='nearest')
        projected.boundary.plot(ax=ax, color='black', linewidth=0.8)
        ax.set_title('Original DEM and basin boundary | Landsat Studio V4')
        ax.set_xlabel('X (DEM CRS units)'); ax.set_ylabel('Y (DEM CRS units)')
        fig.colorbar(im, ax=ax, shrink=.75, label='Elevation (source units; 2–98% display stretch)')
        fig.tight_layout()
        fig.savefig(output / 'DEM_Original_Preview.png', dpi=180)
        plt.close(fig)
    print(json.dumps({k:v for k,v in report.items() if k not in ('crs_wkt','band_tags','dataset_tags')}, indent=2, allow_nan=False))
    print('\nInspection report:', report_path)
    print('Preview:', output / 'DEM_Original_Preview.png')
    print('Original inputs unchanged.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dem', required=True, type=Path)
    parser.add_argument('--basin', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    inspect(args.dem, args.basin, args.out)
