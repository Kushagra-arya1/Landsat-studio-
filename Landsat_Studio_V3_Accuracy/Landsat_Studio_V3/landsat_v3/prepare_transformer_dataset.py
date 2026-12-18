"""Build experimental six-band tiles using the existing RF spatial split."""

from pathlib import Path
from contextlib import ExitStack
import csv, json, shutil, zipfile
import numpy as np
import rasterio
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[1]
LANDSAT = Path.home() / 'Documents/Landsat_Results/run_20261127_011113_610348'
REF = ROOT / 'outputs/reference'
RF = ROOT / 'outputs/rf_baseline'
OUT = ROOT / 'outputs/transformer_baseline_dataset'
SIZE = 128
CLASSES = {1:'Forest (trees)',2:'Agriculture',3:'Water',4:'Built-up',5:'Barren land'}
DW = [1,4,0,6,7]
THRESHOLDS = [.6,.6,.6,.6,.4]

def main():
    archive = OUT.with_suffix('.zip')
    if OUT.exists() or archive.exists():
        raise FileExistsError('Dataset or ZIP already exists; preserve it or rename it before rerunning.')
    if shutil.disk_usage(OUT.parent).free < 2*1024**3:
        raise RuntimeError('At least 2 GiB free disk space required.')
    with (RF/'spatial_split.csv').open(newline='') as f:
        entries=list(csv.DictReader(f))
    splits={(int(e['row']),int(e['column'])): {'train':'train','validation':'val','test':'test'}[e['split']] for e in entries}
    counts={s:{c:0 for c in CLASSES} for s in ('train','val','test')}
    tiles={s:0 for s in counts}
    with rasterio.Env(GDAL_CACHEMAX=64*1024*1024), ExitStack() as stack:
        bands=[stack.enter_context(rasterio.open(LANDSAT/f'Merged_B{i}.tif')) for i in range(2,8)]
        lab=stack.enter_context(rasterio.open(REF/'DW_candidate_classes.tif'))
        q=stack.enter_context(rasterio.open(REF/'DW_quality.tif'))
        g=bands[0]
        for src in bands+[lab,q]:
            if (src.shape,src.crs,src.transform)!=(g.shape,g.crs,g.transform): raise ValueError('Grid mismatch: '+src.name)
        if g.res!=(30,30) or q.count!=3: raise ValueError('Unexpected resolution or quality bands')
        expected={(r,c) for r in range(0,g.height,SIZE) for c in range(0,g.width,SIZE)}
        if set(splits)!=expected or len(entries)!=len(expected): raise ValueError('Incomplete or duplicate split grid')
        OUT.mkdir()
        for k,((r,c),split) in enumerate(sorted(splits.items()),1):
            h,w=min(SIZE,g.height-r),min(SIZE,g.width-c)
            if min(h,w)<3: continue
            win=Window(c,r,w,h)
            x=np.stack([b.read(1,window=win,masked=True).astype('float32').filled(np.nan) for b in bands])
            raw=lab.read(1,window=win)
            conf,purity,coverage=q.read(window=win)
            good=np.isfinite(x).all(axis=0)
            valid=good & (purity>=.8) & (coverage>=.999999) & (conf<=1)
            valid[[0,-1],:]=False; valid[:,[0,-1]]=False
            y=np.zeros((h,w),np.uint8)
            for i,(dw,t) in enumerate(zip(DW,THRESHOLDS),1): y[valid & (raw==dw) & (conf>=t)]=i
            if y.any():
                a=(np.clip(np.where(np.isfinite(x),x,0),-.2,1.6)-.25)/.25
                a[:,~good]=0
                ap=np.zeros((6,SIZE,SIZE),np.float32); yp=np.zeros((SIZE,SIZE),np.uint8)
                ap[:,:h,:w]=a; yp[:h,:w]=y
                np.savez_compressed(OUT/f'{split}_{r}_{c}.npz',x=ap,y=yp)
                tiles[split]+=1
                for i in CLASSES: counts[split][i]+=int((y==i).sum())
            if k%100==0 or k==len(splits): print(f'Preparing tiles: {k}/{len(splits)}',flush=True)
    report=dict(features=[f'Merged_B{i}' for i in range(2,8)],classes=CLASSES,tile_size=SIZE,counts=counts,tiles=tiles,split='Existing RF 128-pixel block split; no cross-block context; one-pixel label border',normalization='clip [-0.2,1.6], (reflectance-0.25)/0.25',evaluation='Experimental Dynamic World pseudo-label agreement only',thresholds=THRESHOLDS)
    (OUT/'dataset.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    missing=[f'{s}: {CLASSES[c]}' for s in counts for c in CLASSES if counts[s][c]==0]
    if missing: raise ValueError('Missing classes: '+', '.join(missing))
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED) as z:
        for p in sorted(OUT.iterdir()): z.write(p,p.name)
    print('Dataset ZIP:',archive,flush=True)
    print('ZIP size (MiB):',round(archive.stat().st_size/1024**2,2))

if __name__=='__main__': main()
