"""Landsat Studio V4: full DEM D8 hydrology, then basin extraction.
Requires WhiteboxTools, rasterio, geopandas, scipy, numpy, matplotlib.
Outputs are experimental potential drainage, not observed rivers.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import Window
import geopandas as gpd
from scipy.ndimage import binary_erosion
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from whitebox.whitebox_tools import WhiteboxTools


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dem', required=True)
    ap.add_argument('--basin', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--threshold-km2', type=float, default=1.0)
    a = ap.parse_args()
    if not math.isfinite(a.threshold_km2) or a.threshold_km2 <= 0:
        raise ValueError('Threshold must be positive and finite')
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    full = out / 'full_dem'; full.mkdir(exist_ok=True)
    dem = Path(a.dem).resolve()
    basin = gpd.read_file(a.basin)
    with rasterio.open(dem) as s:
        if not s.crs or not s.crs.is_projected or s.crs.linear_units not in ('metre','meter'):
            raise ValueError('A projected metre-based DEM is required')
        if s.transform.b != 0 or s.transform.d != 0 or s.transform.a <= 0 or s.transform.e >= 0:
            raise ValueError('North-up DEM required')
        if s.scales[0] != 1 or s.offsets[0] != 0:
            raise ValueError('Nonidentity elevation scale/offset: normalize before processing')
        if basin.crs is None or basin.empty or not basin.geometry.is_valid.all():
            raise ValueError('Invalid basin or missing CRS')
        basin = basin.to_crs(s.crs)
        geom = basin.geometry.union_all() if hasattr(basin.geometry,'union_all') else basin.geometry.unary_union
        if geom.is_empty or not geom.is_valid:
            raise ValueError('Invalid basin geometry')
        x0,y0,x1,y1 = geom.bounds
        if not (s.bounds.left <= x0 and s.bounds.bottom <= y0 and s.bounds.right >= x1 and s.bounds.top >= y1):
            raise ValueError('Basin bounds extend beyond DEM')
        grid = (s.crs, s.transform, s.shape)
        area = abs(s.transform.a*s.transform.e)
        z = s.read(1, masked=True).astype('float32').filled(np.nan)
        valid = np.isfinite(z)
        inside = geometry_mask([geom], out_shape=s.shape, transform=s.transform, invert=True)
        if not inside.any() or not valid[inside].all():
            raise ValueError('Missing DEM cells inside basin')
        profile = s.profile.copy()
    rows, cols = np.where(inside)
    r0,r1,c0,c1 = int(rows.min()),int(rows.max())+1,int(cols.min()),int(cols.max())+1
    del rows, cols
    win = Window(c0,r0,c1-c0,r1-r0)
    clip_transform = rasterio.windows.transform(win,grid[1])
    bm = inside[r0:r1,c0:c1]
    threshold = math.ceil(a.threshold_km2*1e6/area)
    print('DEM valid cells:', int(valid.sum()), 'Basin cells:', int(inside.sum()), flush=True)
    print('Stream threshold:', threshold,'cells',flush=True)
    wbt = WhiteboxTools()
    wbt.set_working_dir(str(full))
    wbt.set_verbose_mode(True)
    wbt.set_max_procs(2)
    def run(tool, flags, target):
        # Remove a previous output so a failed command cannot pass by using stale data.
        if target.exists(): target.unlink()
        print('\nRunning',tool,flush=True)
        status = wbt.run_tool(tool, flags)
        if status != 0 or not target.is_file():
            raise RuntimeError(f'{tool} failed (status {status})')
        with rasterio.open(target) as s:
            if (s.crs,s.transform,s.shape) != grid:
                raise RuntimeError(f'{tool}: output grid differs from input')
    filled = full/'Filled_DEM.tif'; pointer = full/'D8_Pointer.tif'; accum = full/'Flow_Accumulation_Cells.tif'
    streams = full/'Streams.tif'; order = full/'Strahler_Order.tif'
    run('FillDepressions',[f'--dem={dem}',f'--output={filled}','--fix_flats'],filled)
    run('D8Pointer',[f'--dem={filled}',f'--output={pointer}'],pointer)
    run('D8FlowAccumulation',[f'--input={pointer}',f'--output={accum}','--out_type=cells','--pntr'],accum)
    run('ExtractStreams',[f'--flow_accum={accum}',f'--output={streams}',f'--threshold={threshold}','--zero_background'],streams)
    run('StrahlerStreamOrder',[f'--d8_pntr={pointer}',f'--streams={streams}',f'--output={order}','--zero_background'],order)
    def read(path):
        with rasterio.open(path) as s:
            return s.read(1,masked=True).astype('float64').filled(np.nan)
    # Conservative boundary screening: route each valid cell adjacent to the
    # DEM exterior or a NoData cell along its downstream D8 path.
    p = read(pointer)
    if not np.isfinite(p[valid]).all() or not np.isin(p[valid],[0,1,2,4,8,16,32,64,128]).all():
        raise RuntimeError('Unexpected D8 pointer values')
    edge = valid & ~binary_erosion(valid, structure=np.ones((3,3),bool),border_value=0)
    affected = np.zeros(valid.shape,bool)
    offsets = {1:(-1,1),2:(0,1),4:(1,1),8:(1,0),16:(1,-1),32:(0,-1),64:(-1,-1),128:(-1,0)}
    h,w = valid.shape
    for rr,cc in np.argwhere(edge):
        r,c = int(rr),int(cc)
        while 0<=r<h and 0<=c<w and valid[r,c] and not affected[r,c]:
            affected[r,c] = True
            d = offsets.get(int(p[r,c]))
            if d is None: break
            r += d[0]; c += d[1]
    report = {'source_dem':str(dem),'crs':str(grid[0]),'resolution_m':[abs(grid[1].a),abs(grid[1].e)],'whitebox_version':str(wbt.version()),'basin_pixels':int(inside.sum()),'valid_full_dem_pixels':int(valid.sum()),'threshold_requested_km2':a.threshold_km2,'threshold_cells':threshold,'threshold_effective_km2':threshold*area/1e6,'vertical_units_status':'assumed metres; datum unconfirmed','edge_connected_basin_pixels':int((inside&affected).sum()),'edge_connected_basin_percent':float(100*(inside&affected).sum()/inside.sum()),'coverage_note':'Edge-connected D8 paths may receive truncated upstream contributions. Absence of flagged paths does not independently prove full catchment coverage.','limitations':'Potential topographic drainage only; not observed streams, discharge or flood risk. Stream threshold exploratory; depression filling modifies elevations and resolves flats.'}
    del edge,p
    def write_clip(name,arr,cmap,label,log=False):
        v = arr[r0:r1,c0:c1].copy()
        v[~bm] = np.nan
        prof = profile.copy(); prof.update(driver='GTiff',count=1,width=v.shape[1],height=v.shape[0],transform=clip_transform,dtype='float32',nodata=-9999,compress='deflate')
        prof.pop('blockxsize',None);prof.pop('blockysize',None);prof['tiled']=False
        with rasterio.open(out/(name+'.tif'),'w',**prof) as s:
            s.write(np.where(np.isfinite(v),v,-9999).astype('float32'),1)
            s.set_band_description(1,label)
        shown = np.log10(np.maximum(v,1)) if log else v
        fig,ax=plt.subplots(figsize=(10,8)); left,bottom,right,top=rasterio.transform.array_bounds(v.shape[0],v.shape[1],clip_transform)
        im=ax.imshow(shown,extent=[left,right,bottom,top],cmap=cmap,interpolation='nearest');fig.colorbar(im,ax=ax,label=('log10 '+label if log else label),shrink=.8)
        ax.set(title=name.replace('_',' '),xlabel='Easting (m)',ylabel='Northing (m)');ax.ticklabel_format(style='plain',axis='both');fig.tight_layout();fig.savefig(out/(name+'_Preview.png'),dpi=180);plt.close(fig)
    f=read(filled)
    if not np.isfinite(f[inside]).all(): raise RuntimeError('Filled DEM missing basin cells')
    delta=f[inside]-z[inside]
    report['filled_elevation_increase_max']=float(delta.max());report['filled_elevation_increase_mean']=float(delta.mean());report['modified_basin_cells_above_0_01_source_units']=int((delta>0.01).sum())
    write_clip('Filled_DEM_Basin',f,'terrain','Elevation (source units)');del f,z,delta
    p=read(pointer);write_clip('D8_Pointer_Basin',p,'tab20','Whitebox D8 code');report['zero_pointer_basin_pixels']=int((inside&(p==0)).sum());del p
    acc=read(accum)
    if not np.isfinite(acc[inside]).all() or (acc[inside]<1).any(): raise RuntimeError('Invalid accumulation')
    report['maximum_accumulation_cells']=float(acc[inside].max());report['maximum_contributing_area_km2']=float(acc[inside].max()*area/1e6)
    write_clip('Flow_Accumulation_Basin',acc,'viridis','Contributing cells',True);del acc
    st=read(streams); sm=inside & (st>0);report['stream_basin_pixels']=int(sm.sum());write_clip('Streams_Basin',np.where(valid,(st>0).astype(float),np.nan),'Blues','Potential stream (1=yes)');del st
    so=read(order)
    if not np.isfinite(so[sm]).all() or (so[sm]<1).any(): raise RuntimeError('Missing stream order on extracted stream cells')
    report['stream_order_counts']={str(int(k)):int(v) for k,v in zip(*np.unique(so[sm],return_counts=True))}
    write_clip('Strahler_Order_Basin',np.where(inside & sm,so,np.nan),'viridis','Strahler order');del so
    write_clip('Potential_Upstream_Truncation',np.where(valid,affected.astype(float),np.nan),'Oranges','Edge-connected path (1=yes)')
    (out/'Hydrology_Report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('\n',json.dumps(report,indent=2),flush=True)
    print('Saved:',out)

if __name__=='__main__':
    main()
