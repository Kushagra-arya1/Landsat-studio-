"""Landsat Studio V4: native-grid DEM clipping without resampling."""
import argparse
import json
from pathlib import Path
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from rasterio.transform import array_bounds
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dem', required=True)
    parser.add_argument('--basin', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print('Starting DEM preprocessing...', flush=True)
    basin = gpd.read_file(args.basin)
    if basin.crs is None or basin.empty or not basin.geometry.is_valid.all() or basin.geometry.is_empty.any():
        raise ValueError('Invalid or missing basin geometry/CRS')
    with rasterio.open(args.dem) as src:
        if src.crs is None or not src.crs.is_projected or src.crs.linear_units.lower() not in ('metre', 'meter'):
            raise ValueError('Expected a projected DEM in horizontal metres')
        basin = basin.to_crs(src.crs)
        geom = basin.geometry.union_all()
        if geom.is_empty or geom.geom_type not in ('Polygon', 'MultiPolygon'):
            raise ValueError('Expected polygon basin geometry')
        buffer_distance = 5 * max(src.res)
        report = {'source_dem': str(args.dem), 'source_basin': str(args.basin), 'crs': str(src.crs), 'resolution': list(src.res), 'buffer_distance_m': buffer_distance, 'resampling_performed': False, 'vertical_units': src.units[0] or 'Unconfirmed', 'vertical_datum': 'Unconfirmed', 'outputs': {}}
        for name, shape in [('DEM_Basin_Native', geom), ('DEM_Buffered_Native', geom.buffer(buffer_distance))]:
            data, transform = mask(src, [shape], indexes=1, crop=True, filled=False, all_touched=False)
            elevation = data.astype(np.float32).filled(np.nan) * src.scales[0] + src.offsets[0]
            valid = np.isfinite(elevation)
            if not valid.any():
                raise ValueError(f'No valid pixels in {name}')
            values = elevation[valid].astype(np.float64)
            profile = dict(driver='GTiff', height=elevation.shape[0], width=elevation.shape[1], transform=transform, crs=src.crs, count=1, dtype='float32', nodata=-9999, compress='deflate')
            path = out / f'{name}.tif'
            if np.any(values == -9999):
                raise ValueError('Output NoData conflicts with valid elevations')
            with rasterio.open(path, 'w', **profile) as dst:
                dst.write(np.where(valid, elevation, -9999).astype(np.float32), 1)
                dst.set_band_description(1, 'Elevation')
                dst.update_tags(SOURCE=str(args.dem), VERTICAL_UNITS=report['vertical_units'], RESAMPLING='None')
            pixel_area = abs(transform.a * transform.e - transform.b * transform.d)
            stats = dict(file=path.name, width=elevation.shape[1], height=elevation.shape[0], valid_pixels=int(valid.sum()), minimum=float(values.min()), maximum=float(values.max()), mean=float(values.mean()), median=float(np.median(values)), std=float(values.std()), raster_area_km2=float(valid.sum()*pixel_area/1e6))
            report['outputs'][name] = stats
            print('\n' + name, flush=True)
            for key, value in stats.items():
                print(f'{key}: {value}', flush=True)
            if name == 'DEM_Basin_Native':
                left, bottom, right, top = array_bounds(*elevation.shape, transform)
                fig, ax = plt.subplots(figsize=(10, 9))
                image = ax.imshow(elevation, cmap='terrain', extent=[left, right, bottom, top], interpolation='nearest')
                basin.boundary.plot(ax=ax, color='black', linewidth=.6)
                fig.colorbar(image, ax=ax, shrink=.8, label='Elevation (source units)')
                ax.set_title('Landsat Studio V4\nBasin Elevation Map', fontweight='bold')
                ax.set_xlabel('Easting (m)')
                ax.set_ylabel('Northing (m)')
                ax.ticklabel_format(style='plain', axis='both')
                fig.tight_layout()
                fig.savefig(out / 'DEM_Basin_Preview.png', dpi=300, bbox_inches='tight')
                plt.close(fig)
    (out / 'DEM_Preprocessing_Report.json').write_text(json.dumps(report, indent=4), encoding='utf-8')
    print('\nDEM preprocessing completed. No resampling performed.')
    print('Results saved:', out.resolve())


if __name__ == '__main__':
    main()
