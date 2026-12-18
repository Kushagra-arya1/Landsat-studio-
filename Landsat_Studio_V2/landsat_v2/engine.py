from pathlib import Path
from contextlib import ExitStack
import math, json, csv
import numpy as np
import rasterio as rio
from rasterio.warp import transform_bounds, transform_geom
from rasterio.vrt import WarpedVRT
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.windows import Window
from rasterio.enums import Resampling, ColorInterp
import geopandas as gpd
from PIL import Image
import matplotlib

NODATA=-9999.0
OPS={'NDVI':(5,4),'NDWI':(3,5),'NDBI':(6,5)}
RGB={'RGB':(4,3,2),'FCC':(5,4,3)}

def scene(folder):
    folder=Path(folder)
    if not folder.is_dir(): raise ValueError(f'Folder not found: {folder}')
    def find(suffix):
        files=[p for p in folder.iterdir() if p.is_file() and p.name.upper().endswith(suffix)]
        if len(files)!=1: raise ValueError(f'{folder}: expected exactly one {suffix}, found {len(files)}')
        return files[0]
    mtl=find('_MTL.TXT'); prefix=mtl.name[:-8].upper()
    if not prefix.startswith(('LC08_L2','LC09_L2')): raise ValueError('Expected Landsat 8/9 Level-2 product')
    groups={}; stack=[]
    for line in mtl.read_text(encoding='utf-8-sig').splitlines():
        if '=' not in line: continue
        k,v=map(str.strip,line.split('=',1)); v=v.strip('"')
        if k=='GROUP': stack.append(v); groups.setdefault(v,{})
        elif k=='END_GROUP': stack.pop()
        elif stack: groups[stack[-1]][k]=v
    sr=groups['LEVEL2_SURFACE_REFLECTANCE_PARAMETERS']; attrs=groups['IMAGE_ATTRIBUTES']
    paths=[find(f'_SR_B{i}.TIF') for i in range(1,8)]+[find('_QA_PIXEL.TIF'),find('_QA_RADSAT.TIF')]
    if any(not p.name.upper().startswith(prefix+'_') for p in paths): raise ValueError('Mixed scene filenames')
    with rio.open(paths[0]) as s:
        grid=(s.crs,s.transform,s.width,s.height); bounds=s.bounds
    if not grid[0]: raise ValueError('Missing CRS')
    for p in paths:
        with rio.open(p) as s:
            if (s.crs,s.transform,s.width,s.height)!=grid or s.count!=1: raise ValueError(f'Grid mismatch: {p.name}')
    return dict(paths=paths,scale=[float(sr[f'REFLECTANCE_MULT_BAND_{i}']) for i in range(1,8)],offset=[float(sr[f'REFLECTANCE_ADD_BAND_{i}']) for i in range(1,8)],date=attrs['DATE_ACQUIRED'],cloud=float(attrs['CLOUD_COVER']),crs=grid[0],bounds=bounds,id=prefix)

def process(folders,output,basin=None,resolution=30,allow_dates=False,progress=lambda x:None):
    scenes=[scene(f) for f in folders]
    if len({s['id'] for s in scenes})!=len(scenes): raise ValueError('Duplicate scene')
    if len({s['date'] for s in scenes})>1 and not allow_dates: raise ValueError('Different acquisition dates. Review dates and explicitly allow a multi-date mosaic.')
    crs=scenes[0]['crs']
    if not crs.is_projected or crs.linear_units.lower() not in ('metre','meter','metres','meters','m'): raise ValueError('First scene must use projected metre CRS')
    bounds=[transform_bounds(s['crs'],crs,*s['bounds'],densify_pts=21) for s in scenes]
    left=min(b[0] for b in bounds); bottom=min(b[1] for b in bounds); right=max(b[2] for b in bounds); top=max(b[3] for b in bounds)
    geoms=None
    if basin:
        g=gpd.read_file(basin)
        if g.empty or g.crs is None: raise ValueError('Boundary is empty or has no CRS')
        g=g.to_crs(crs); g=g[g.geometry.notna() & ~g.geometry.is_empty]
        if g.empty or not g.is_valid.all() or not g.geom_type.isin(['Polygon','MultiPolygon']).all(): raise ValueError('Boundary requires valid polygons')
        geoms=[x.__geo_interface__ for x in g.geometry]; l,b,r,t=g.total_bounds
        left=max(left,l); bottom=max(bottom,b); right=min(right,r); top=min(top,t)
    if left>=right or bottom>=top: raise ValueError('No overlap with study area')
    left=math.floor(left/resolution)*resolution; top=math.ceil(top/resolution)*resolution
    w=math.ceil((right-left)/resolution); h=math.ceil((top-bottom)/resolution)
    if w*h>500_000_000: raise ValueError('Output too large; clip to basin or use coarser resolution')
    transform=from_origin(left,top,resolution,resolution)
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    profile=dict(driver='GTiff',height=h,width=w,count=1,dtype='float32',crs=crs,transform=transform,nodata=NODATA,compress='deflate',tiled=True,blockxsize=256,blockysize=256,BIGTIFF='IF_SAFER')
    names=[f'Merged_B{i}' for i in range(1,8)]+list(OPS)
    stats={n:[0,0.,float('inf'),-float('inf')] for n in OPS}
    # Prefer lower scene cloud percentage; choose one scene for all bands per pixel.
    scenes.sort(key=lambda s:s['cloud'])
    with rio.Env(GDAL_TIFF_INTERNAL_MASK=True), ExitStack() as es:
        readers=[]
        for s in scenes:
            vs=[]
            for p in s['paths']:
                src=es.enter_context(rio.open(p)); vs.append(es.enter_context(WarpedVRT(src,crs=crs,transform=transform,width=w,height=h,resampling=Resampling.nearest,src_nodata=65535 if p in s["paths"][7:] else 0,nodata=65535 if p in s["paths"][7:] else 0)))
            readers.append(vs)
        writers={n:es.enter_context(rio.open(output/f'{n}.tif','w',**profile)) for n in names}
        provenance=es.enter_context(rio.open(output/'Scene_source.tif','w',**(profile|{'dtype':'uint8','nodata':0})))
        total=math.ceil(w/256)*math.ceil(h/256); done=0
        for y in range(0,h,256):
            for x in range(0,w,256):
                win=Window(x,y,min(256,w-x),min(256,h-y)); shape=(int(win.height),int(win.width))
                out=np.full((7,*shape),NODATA,np.float32); source=np.zeros(shape,np.uint8)
                inside=geometry_mask(geoms,shape,rio.windows.transform(win,transform),invert=True) if geoms else np.ones(shape,bool)
                for j,(s,vs) in enumerate(zip(scenes,readers),1):
                    qa=vs[7].read(1,window=win); sat=vs[8].read(1,window=win)
                    good=inside&(source==0)&((qa&63)==0)&((sat&0x87f)==0)
                    raw=np.stack([v.read(1,window=win) for v in vs[:7]])
                    good &= np.all(raw!=0,axis=0)
                    if good.any():
                        out[:,good]=raw[:,good].astype(np.float32)*np.array(s['scale'],np.float32)[:,None]+np.array(s['offset'],np.float32)[:,None]; source[good]=j
                provenance.write(source,1,window=win)
                for i in range(7): writers[f'Merged_B{i+1}'].write(out[i],1,window=win)
                for n,(i,j) in OPS.items():
                    a,b=out[i-1],out[j-1]; den=a+b; valid=(source>0)&(a>=0)&(b>=0)&(den>1e-6)
                    val=np.full(shape,NODATA,np.float32); np.divide(a-b,den,out=val,where=valid); writers[n].write(val,1,window=win)
                    if valid.any():
                        v=val[valid]; z=stats[n]; z[0]+=v.size; z[1]+=float(v.sum(dtype=np.float64)); z[2]=min(z[2],float(v.min())); z[3]=max(z[3],float(v.max()))
                done+=1; progress(done/total*.85)
    if not stats['NDVI'][0] and not stats['NDWI'][0] and not stats['NDBI'][0]: raise ValueError('No valid index pixels; check coverage and masks')
    for name,bands in RGB.items():
        with rio.Env(GDAL_TIFF_INTERNAL_MASK=True), ExitStack() as es:
            rs=[es.enter_context(rio.open(output/f'Merged_B{i}.tif')) for i in bands]; ph=max(1,round(h*min(1,1200/max(h,w)))); pw=max(1,round(w*min(1,1200/max(h,w))))
            limits=[]
            for r in rs:
                a=r.read(1,out_shape=(ph,pw),masked=True).compressed(); limits.append(np.percentile(a,[2,98]) if a.size else (0,1))
            dst=es.enter_context(rio.open(output/f'{name}.tif','w',**(profile|{'count':3,'dtype':'uint8','nodata':None}))); dst.colorinterp=(ColorInterp.red,ColorInterp.green,ColorInterp.blue)
            for _,win in rs[0].block_windows(1):
                arr=np.stack([r.read(1,window=win) for r in rs]); valid=np.all(arr!=NODATA,axis=0); rgb=np.stack([np.clip((a-lo)/max(hi-lo,1e-6),0,1)*255 for a,(lo,hi) in zip(arr,limits)]).astype('uint8'); rgb[:,~valid]=0; dst.write(rgb,window=win); dst.write_mask(valid.astype('uint8')*255,window=win)
    for n in [*RGB,*OPS]:
        with rio.open(output/f'{n}.tif') as r:
            ratio=min(1,1400/max(r.height,r.width)); shape=(max(1,round(r.height*ratio)),max(1,round(r.width*ratio)))
            if n in RGB: img=np.moveaxis(r.read(out_shape=(3,*shape)),0,-1); alpha=r.dataset_mask(out_shape=shape); img=np.dstack((img,alpha))
            else:
                a=r.read(1,out_shape=shape,masked=True); cmap=matplotlib.colormaps['RdYlGn' if n=='NDVI' else 'RdBu']; img=(cmap(np.clip((a.filled(0)+1)/2,0,1))*255).astype('uint8'); img[np.ma.getmaskarray(a),3]=0
            Image.fromarray(img).save(output/f'{n}.png')
    with (output/'statistics.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['index','valid_pixels','mean','min','max']);
        for n,(count,s,lo,hi) in stats.items(): writer.writerow([n,count,s/count if count else '',lo if count else '',hi if count else ''])
    manifest=dict(crs=str(crs),resolution=resolution,width=w,height=h,basin=str(basin) if basin else None,source_order=[{'value':i,'id':s['id'],'date':s['date'],'cloud':s['cloud']} for i,s in enumerate(scenes,1)],method='Nearest neighbour; common all-band valid mask; lowest scene cloud first; nonnegative reflectance required for indices; RGB 2–98 percentile preview stretch')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)); progress(1); return output
