"""Sample a straight transect from native DEM; no interpolation across NoData."""
import argparse, csv, json, math
from pathlib import Path
import numpy as np
import rasterio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dem', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--start', nargs=2, type=float, metavar=('EASTING','NORTHING'), default=[738824.3089476213,2630785.4558976525])
    p.add_argument('--end', nargs=2, type=float, metavar=('EASTING','NORTHING'), default=[823172.7464003534,2630785.4558976525])
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    start,end = np.array(a.start),np.array(a.end)
    length = float(np.linalg.norm(end-start))
    if not np.isfinite(length) or length <= 0: raise ValueError('Choose two distinct finite points')
    with rasterio.open(a.dem) as src:
        if not src.crs or not src.crs.is_projected or src.crs.linear_units != 'metre': raise ValueError('Projected metre CRS required')
        if src.crs.to_epsg()!=32643: raise ValueError('Coordinates must match native EPSG:32643 DEM')
        if src.transform.b or src.transform.d: raise ValueError('North-up raster required')
        z = src.read(1,masked=True).astype('float64').filled(np.nan)
        z = z*src.scales[0]+src.offsets[0]
        n = math.ceil(length/min(src.res))+1
        if n>100000: raise ValueError('Transect too long')
        distance = np.linspace(0,length,n)
        xy = start+(end-start)*distance[:,None]/length
        r,c = rasterio.transform.rowcol(src.transform,xy[:,0],xy[:,1]); r,c=np.asarray(r),np.asarray(c)
        inside=(r>=0)&(c>=0)&(r<src.height)&(c<src.width)
        vals=np.full(n,np.nan); vals[inside]=z[r[inside],c[inside]]
        valid=np.isfinite(vals)
        if not valid.any(): raise ValueError('No valid elevations along transect')
        if not (valid[0] and valid[-1]): raise ValueError('Both endpoints must be inside valid basin DEM')
        report={'crs':str(src.crs),'resolution_m':list(src.res),'start_xy':start.tolist(),'end_xy':end.tolist(),'distance_km':length/1000,'sample_interval_m':length/(n-1),'samples':n,'valid_samples':int(valid.sum()),'missing_samples':int((~valid).sum()),'minimum_elevation':float(vals[valid].min()),'maximum_elevation':float(vals[valid].max()),'mean_sample_elevation':float(vals[valid].mean()),'vertical_units':'assumed metres; datum unconfirmed','method':'Nearest native raster cell; equally spaced straight projected transect; missing samples retained as gaps','limitations':'Not a river profile or a surveyed ground section; no added spatial detail.'}
        with (out/'Elevation_Profile.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['distance_km','easting_m','northing_m','elevation_source_units']); w.writerows((d/1000,x,y,v if np.isfinite(v) else '') for d,(x,y),v in zip(distance,xy,vals))
        fig,axes=plt.subplots(2,1,figsize=(12,12),gridspec_kw={'height_ratios':[3,1.4]},layout='constrained')
        ax=axes[0]; im=ax.imshow(z,extent=[src.bounds.left,src.bounds.right,src.bounds.bottom,src.bounds.top],cmap='terrain',interpolation='nearest'); fig.colorbar(im,ax=ax,label='Elevation (source units)',shrink=.8)
        ax.plot(xy[:,0],xy[:,1],color='red',linewidth=1.6); ax.scatter([start[0],end[0]],[start[1],end[1]],c='red',s=30)
        for label,pt in [('A',start),('B',end)]: ax.annotate(label,pt,xytext=(5,6),textcoords='offset points',weight='bold')
        ax.set(title='Native basin DEM | selected transect',xlabel='Easting (m)',ylabel='Northing (m)'); ax.ticklabel_format(style='plain',useOffset=False)
        ax=axes[1]; ax.plot(distance/1000,vals,color='#26765a',linewidth=1.3); ax.grid(alpha=.25); ax.set(title='A–B elevation profile | missing data shown as gaps',xlabel='Projected distance (km)',ylabel='Elevation (source units)'); fig.suptitle('Landsat Studio V4 | Elevation profile',weight='bold'); fig.savefig(out/'Elevation_Profile.png',dpi=180); plt.close(fig)
        (out/'Elevation_Profile_Report.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))

if __name__=='__main__': main()
