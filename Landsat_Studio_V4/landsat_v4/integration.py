"""Landsat Studio V4: area-weighted terrain summaries on the V3 grid."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling
from scipy.ndimage import distance_transform_edt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CLASSES=['Forest','Agriculture','Water','Built-up','Barren land']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['classification','dem','terrain','hydrology','out']:
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    with rasterio.open(a.classification) as src:
        lc=src.read(1,masked=True).filled(0); shape=src.shape; crs=src.crs; tr=src.transform
        if crs.to_epsg()!=32644 or src.res!=(30,30) or not np.isin(lc,range(6)).all(): raise ValueError('Unexpected V3 grid or class values')
        profile=src.profile.copy()
    mask=lc>0; area=abs(tr.a*tr.e-tr.b*tr.d)/1e6
    def align(path, data=None):
        with rasterio.open(path) as s:
            if s.crs.to_epsg()!=32643: raise ValueError(f'Unexpected terrain CRS: {path}')
            x=s.read(1,masked=True).astype('float32').filled(np.nan) if data is None else data
            dst=np.full(shape,np.nan,np.float32)
            reproject(x,dst,src_transform=s.transform,src_crs=s.crs,src_nodata=np.nan,dst_transform=tr,dst_crs=crs,dst_nodata=np.nan,resampling=Resampling.nearest,num_threads=2)
        dst[~mask]=np.nan
        return dst
    dem=align(a.dem); slope=align(a.terrain/'Slope_Degrees.tif'); aspect=align(a.terrain/'Aspect_Degrees.tif')
    streams=a.hydrology/'Streams_Basin.tif'
    with rasterio.open(streams) as s:
        x=s.read(1,masked=True).astype('float32').filled(np.nan)
        if not np.isin(x[np.isfinite(x)],[0,1]).all() or not (x==1).any(): raise ValueError('Unexpected stream raster')
        dist=distance_transform_edt(x!=1,sampling=(s.res[1],s.res[0])).astype('float32'); dist[~np.isfinite(x)]=np.nan
    distance=align(streams,dist)
    bins=[0,2,5,10,20,35,np.inf]; labels=['0–<2','2–<5','5–<10','10–<20','20–<35','35+']
    rows=[]; slopes=[]; elevations=[]; aspects=[]
    for i,name in enumerate(CLASSES,1):
        m=lc==i; n=int(m.sum()); e=dem[m & np.isfinite(dem)]; s=slope[m & np.isfinite(slope)]; d=distance[m & np.isfinite(distance)]; asp=aspect[m & np.isfinite(aspect)]
        rows.append(dict(class_id=i,land_cover=name,total_pixels=n,total_area_km2=n*area,elevation_pixels=len(e),elevation_coverage_pct=100*len(e)/n,elevation_mean=float(e.mean(dtype=np.float64)) if len(e) else None,elevation_min=float(e.min()) if len(e) else None,elevation_max=float(e.max()) if len(e) else None,slope_pixels=len(s),slope_coverage_pct=100*len(s)/n,slope_mean_deg=float(s.mean(dtype=np.float64)) if len(s) else None,slope_below_2_pct=100*int((s<2).sum())/len(s) if len(s) else None,aspect_pixels=len(asp),drainage_distance_pixels=len(d),within_500m_of_modelled_stream_pct=100*int((d<=500).sum())/len(d) if len(d) else None))
        for j,label in enumerate(labels):
            k=int(((s>=bins[j])&(s<bins[j+1])).sum()); slopes.append(dict(land_cover=name,slope_band=label,pixels=k,area_km2=k*area,percentage_of_valid_class=100*k/len(s) if len(s) else None))
        edges=[-np.inf,400,450,500,550,600,np.inf]
        for j,label in enumerate(['<400','400–<450','450–<500','500–<550','550–<600','600+']):
            k=int(((e>=edges[j])&(e<edges[j+1])).sum()); elevations.append(dict(land_cover=name,elevation_band=label,pixels=k,area_km2=k*area,percentage_of_valid_class=100*k/len(e) if len(e) else None))
        codes=np.floor(((asp+22.5)%360)/45).astype(int)
        for j,label in enumerate(['N','NE','E','SE','S','SW','W','NW']):
            k=int((codes==j).sum()); aspects.append(dict(land_cover=name,grid_aspect=label,pixels=k,area_km2=k*area,percentage_of_nonflat_class=100*k/len(asp) if len(asp) else None))
    for filename,data in [('Land_Cover_Terrain_Statistics.csv',rows),('Land_Cover_Slope_Distribution.csv',slopes),('Land_Cover_Elevation_Distribution.csv',elevations),('Land_Cover_Aspect_Distribution.csv',aspects)]: pd.DataFrame(data).to_csv(a.out/filename,index=False,encoding='utf-8-sig')
    # Aligned maps: nearest native cell assignment, not new terrain resolution.
    profile.update(dtype='float32',nodata=-9999,count=1,compress='deflate')
    for name,x in [('Elevation_Aligned',dem),('Slope_Aligned',slope),('Aspect_Aligned',aspect),('Stream_Distance_Aligned',distance)]:
        with rasterio.open(a.out/(name+'.tif'),'w',**profile) as dst:
            dst.write(np.where(np.isfinite(x),x,-9999).astype('float32'),1); dst.update_tags(METHOD='Nearest native DEM cell assignment',NATIVE_RESOLUTION='90.4056 m',VERTICAL_UNITS='Assumed metres; datum unconfirmed')
    fig,ax=plt.subplots(figsize=(10,5)); df=pd.DataFrame(slopes).pivot(index='land_cover',columns='slope_band',values='percentage_of_valid_class').reindex(index=CLASSES,columns=labels); df.plot(kind='bar',stacked=True,ax=ax,colormap='viridis'); ax.set(ylabel='Percentage of valid class area',xlabel='',title='Predicted land cover by native DEM slope'); ax.legend(title='Slope (degrees)',bbox_to_anchor=(1.02,1),loc='upper left'); plt.xticks(rotation=15); fig.tight_layout(); fig.savefig(a.out/'Land_Cover_Slope_Comparison.png',dpi=180); plt.close(fig)
    report=dict(classification_pixels=int(mask.sum()),classification_area_km2=int(mask.sum())*area,terrain_native_resolution_m=90.405613561342,analysis_grid_crs=str(crs),analysis_grid_resolution_m=30,method='Nearest native cell assignment to Landsat centres; area-weighted descriptive summaries, not independent terrain samples',coverage={n:int((mask & np.isfinite(x)).sum()) for n,x in [('elevation',dem),('slope',slope),('aspect_nonflat',aspect),('stream_distance',distance)]},class_statistics=rows,limitations=['Vertical units assumed metres, datum unconfirmed','V3 predicted classes are not independent ground truth; barren land reliability limited','Distance is planar distance between native cell centres to modelled streams inside basin, not observed channels or exact 30 m distances','Upstream truncation unresolved; threshold exploratory 1 km²','Aspect is relative to UTM 43 grid north; flat cells excluded','No additional terrain detail or independent samples created by alignment'])
    (a.out/'Integration_Report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8'); print(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__': main()
