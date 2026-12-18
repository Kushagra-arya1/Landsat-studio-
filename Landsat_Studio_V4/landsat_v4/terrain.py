"""Native-grid Horn terrain derivatives; elevation units must be explicitly supplied."""
import argparse, json, csv
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import correlate
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

def gradients(z, dx, dy):
    valid = np.isfinite(z)
    support = correlate(valid.astype(np.int16), np.ones((3,3),dtype=np.int16), mode='constant', cval=0)==9
    a = np.where(valid,z,0)
    k = np.array([[-1,0,1],[-2,0,2],[-1,0,1]],dtype=float)
    east = correlate(a,k,mode='constant')/(8*dx)
    north = correlate(a,-k.T,mode='constant')/(8*dy)
    return east,north,support

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--basin',required=True); p.add_argument('--buffered',required=True); p.add_argument('--out',required=True)
    p.add_argument('--z-factor',type=float,required=True,help='Metres per source elevation unit; 1 if metres')
    p.add_argument('--units-status',choices=['assumed','confirmed'],required=True)
    args=p.parse_args()
    if not np.isfinite(args.z_factor) or args.z_factor<=0: raise ValueError('Invalid z-factor')
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    with rasterio.open(args.basin) as b, rasterio.open(args.buffered) as s:
        assert b.crs==s.crs and s.crs.is_projected and s.crs.linear_units=='metre'
        assert b.transform.b==b.transform.d==s.transform.b==s.transform.d==0
        assert s.transform.a>0 and s.transform.e<0 and np.allclose(b.res,s.res)
        col,row=(~s.transform)*(b.transform.c,b.transform.f)
        assert np.allclose([col,row],np.round([col,row]),atol=1e-7,rtol=0)
        c,r=int(round(col)),int(round(row)); h,w=b.shape
        assert r>=1 and c>=1 and r+h<s.height and c+w<s.width
        basin=b.read(1,masked=True).astype('float64').filled(np.nan)
        z=s.read(1,masked=True).astype('float64').filled(np.nan)
        sl=np.s_[r:r+h,c:c+w]; mask=np.isfinite(basin)
        assert np.array_equal(z[sl][mask],basin[mask])
        e,n,support=gradients(z*args.z_factor,*s.res)
        valid=mask & support[sl]; e=e[sl]; n=n[sl]
        mag=np.hypot(e,n); slope=np.degrees(np.arctan(mag))
        flat=mag<=1e-12
        aspect=np.degrees(np.arctan2(-e,-n))%360
        az,alt=np.radians([315,45]); shade=np.clip((np.sin(alt)-np.cos(alt)*(e*np.sin(az)+n*np.cos(az)))/np.sqrt(1+mag**2),0,1)*255
        classes=np.digitize(slope,[2,5,10,20,35])+1
        profile=b.profile.copy(); profile.update(driver='GTiff',count=1,dtype='float32',nodata=-9999,compress='deflate')
        extent=[b.bounds.left,b.bounds.right,b.bounds.bottom,b.bounds.top]
        products=[('Slope_Degrees',slope,valid,'viridis','Degrees',0, float(slope[valid].max())),('Aspect_Degrees',aspect,valid & ~flat,'twilight','Degrees clockwise from grid north',0,360),('Hillshade',shade,valid,'gray','Illumination (0–255)',0,255),('Slope_Classes',classes,valid,ListedColormap(['#eff8d3','#b8dc88','#72ad67','#e6c35b','#d17c42','#8e392d']),'Slope category',.5,6.5)]
        for name,a,m,cmap,label,lo,hi in products:
            pr=profile.copy(); categorical=name=='Slope_Classes'
            if categorical: pr.update(dtype='uint8',nodata=0)
            with rasterio.open(out/(name+'.tif'),'w',**pr) as dst:
                dst.write(np.where(m,a,pr['nodata']).astype(pr['dtype']),1)
                dst.set_band_description(1,name); dst.update_tags(METHOD='Horn 3x3',Z_FACTOR=str(args.z_factor),VERTICAL_UNITS_STATUS=args.units_status,ASPECT_REFERENCE='grid north')
            fig,ax=plt.subplots(figsize=(9,8)); im=ax.imshow(np.where(m,a,np.nan),extent=extent,cmap=cmap,vmin=lo,vmax=max(hi,lo+1e-6),interpolation='nearest')
            cb=fig.colorbar(im,ax=ax,shrink=.8,label=label)
            if categorical: cb.set_ticks(range(1,7),labels=['0–<2','2–<5','5–<10','10–<20','20–<35','35+'])
            ax.set(title=name.replace('_',' ')+' | Landsat Studio V4',xlabel='Easting (m)',ylabel='Northing (m)'); ax.ticklabel_format(style='plain'); fig.text(.5,.02,f'Native DEM | elevation units {args.units_status} | z-factor {args.z_factor:g}',ha='center'); fig.tight_layout(rect=(0,.04,1,1)); fig.savefig(out/(name+'_Preview.png'),dpi=180); plt.close(fig)
        area=b.res[0]*b.res[1]/1e6
        rows=[]
        for i,label in enumerate(['0–<2','2–<5','5–<10','10–<20','20–<35','35+'],1):
            count=int((valid & (classes==i)).sum()); rows.append(dict(class_id=i,slope_degrees=label,pixels=count,area_km2=count*area,percentage=100*count/int(valid.sum())))
        with (out/'Slope_Statistics.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
        report=dict(method='Horn 3x3',crs=str(b.crs),resolution=list(b.res),z_factor=args.z_factor,vertical_units_status=args.units_status,vertical_datum='unconfirmed',basin_pixels=int(mask.sum()),terrain_pixels=int(valid.sum()),missing_neighborhood_pixels=int((mask & ~valid).sum()),flat_pixels=int((valid & flat).sum()),aspect_reference='clockwise from grid north; flat cells NoData',hillshade=dict(azimuth_grid_degrees=315,altitude_degrees=45),slope_min=float(slope[valid].min()),slope_max=float(slope[valid].max()),slope_mean=float(slope[valid].mean()),slope_median=float(np.median(slope[valid])),slope_classes=rows)
        (out/'Terrain_Report.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2)); print('Terrain outputs:',out.resolve())
if __name__=='__main__': main()
