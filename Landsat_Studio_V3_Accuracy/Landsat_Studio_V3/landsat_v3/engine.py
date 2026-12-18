"""Windowed Landsat classification. Class 0 means unknown/nodata, never a training class."""
from pathlib import Path
from contextlib import ExitStack, contextmanager
import json, csv, zipfile
import numpy as np
import rasterio as rio
from rasterio.windows import Window
from rasterio.enums import Resampling
from sklearn.metrics import confusion_matrix, classification_report

FEATURES=[f'Merged_B{i}' for i in range(2,8)]
CLASSES={1:'Forest / natural vegetation',2:'Agriculture',3:'Water',4:'Built-up',5:'Barren / open land'}
COLORS={0:(0,0,0,0),1:(35,139,69,255),2:(235,209,62,255),3:(39,124,218,255),4:(215,57,55,255),5:(179,139,88,255)}

def inspect(folder):
    folder=Path(folder)
    with ExitStack() as es:
        rs=[es.enter_context(rio.open(folder/f'{n}.tif')) for n in FEATURES]
        r=rs[0]
        if not r.crs: raise ValueError('Missing raster CRS')
        for s in rs:
            if (s.width,s.height,s.crs,s.transform)!=(r.width,r.height,r.crs,r.transform) or s.count!=1: raise ValueError('Band grid mismatch')
            if s.dtypes[0]!='float32': raise ValueError('Expected V2 float32 reflectance GeoTIFFs, not RGB previews')
        return dict(width=r.width,height=r.height,crs=str(r.crs),resolution=list(r.res),features=FEATURES)

@contextmanager
def sources(folder):
    inspect(folder)
    with ExitStack() as es:
        yield [es.enter_context(rio.open(Path(folder)/f'{n}.tif')) for n in FEATURES]

def windows(r,size):
    for y in range(0,r.height,size):
        for x in range(0,r.width,size):
            yield Window(x,y,min(size,r.width-x),min(size,r.height-y))

def read(rs,w):
    a=np.stack([r.read(1,window=w,masked=True).filled(np.nan) for r in rs]).astype('float32')
    good=np.isfinite(a).all(axis=0)
    # Fixed physical reflectance scaling; identical for training and inference.
    a=np.clip(np.nan_to_num(a,nan=0,posinf=0,neginf=0),-0.2,1.6)
    a=(a-0.25)/0.25
    a[:,~good]=0
    return a,good

def label_raster(folder,vector,out,field='class_id'):
    import geopandas as gpd
    from rasterio.features import rasterize
    from rasterio.windows import bounds,transform
    from shapely.geometry import box
    out=Path(out); out.parent.mkdir(parents=True,exist_ok=True)
    with sources(folder) as rs:
        r=rs[0]; g=gpd.read_file(vector)
        if g.crs is None or field not in g: raise ValueError('Labels need a CRS and class_id field')
        g=g.to_crs(r.crs); ids=g[field].astype(float)
        if not ids.isin(list(CLASSES)).all(): raise ValueError('class_id must be integer 1–5')
        g=g.assign(_id=ids.astype(int)); g=g[g.geometry.notna() & ~g.geometry.is_empty]
        if g.empty or not g.geometry.is_valid.all() or not g.geom_type.isin(['Polygon','MultiPolygon']).all(): raise ValueError('Use valid polygon geometries')
        profile=r.profile.copy(); profile.update(dtype='uint8',nodata=0,count=1,compress='deflate')
        with rio.open(out,'w',**profile) as dst:
            for w in windows(r,256):
                idx=g.sindex.query(box(*bounds(w,r.transform)),predicate='intersects'); sub=g.iloc[idx]
                shape=(int(w.height),int(w.width)); tr=transform(w,r.transform)
                a=np.zeros(shape,np.uint8); conflict=np.zeros(shape,bool)
                for c in CLASSES:
                    geoms=sub.loc[sub._id==c,'geometry']
                    if len(geoms):
                        m=rasterize([(v,1) for v in geoms],out_shape=shape,transform=tr,dtype='uint8').astype(bool)
                        conflict |= m & (a!=0); a[m]=c
                a[conflict]=0; dst.write(a,1,window=w)
    return out

def prepare(folder,labels,out,size=128,progress=lambda x:None):
    out=Path(out); out.mkdir(parents=True,exist_ok=False)
    counts={s:{c:0 for c in CLASSES} for s in ['train','val','test']}; tiles={s:0 for s in counts}
    with sources(folder) as rs, rio.open(labels) as lab:
        r=rs[0]
        if (lab.width,lab.height,lab.crs,lab.transform)!=(r.width,r.height,r.crs,r.transform): raise ValueError('Label raster must match V2 grid exactly')
        # Disjoint geographic column strips with a full tile buffer between them.
        b1=int(r.width*.6); b2=int(r.width*.8)
        total=((r.height+size-1)//size)*((r.width+size-1)//size)
        for i,w in enumerate(windows(r,size)):
            x=int(w.col_off); end=x+int(w.width)
            split='train' if end<=b1 else 'val' if x>=b1+size and end<=b2 else 'test' if x>=b2+size else None
            if split:
                a,good=read(rs,w); raw=lab.read(1,window=w,masked=True).filled(0)
                if not np.isin(raw,[0,1,2,3,4,5]).all(): raise ValueError('Labels must be 0–5')
                y=raw.astype('uint8'); y[~good]=0
                if y.any():
                    h,ww=y.shape; ap=np.zeros((6,size,size),np.float32); yp=np.zeros((size,size),np.uint8); ap[:,:h,:ww]=a; yp[:h,:ww]=y
                    np.savez_compressed(out/f'{split}_{int(w.row_off)}_{x}.npz',x=ap,y=yp)
                    tiles[split]+=1
                    for c in CLASSES: counts[split][c]+=int((y==c).sum())
            progress((i+1)/total)
    report={'features':FEATURES,'classes':CLASSES,'tile_size':size,'counts':counts,'tiles':tiles,'split':'west 60%, middle 20%, east 20%; one tile gap at each boundary','normalization':'clip [-0.2,1.6], (reflectance-0.25)/0.25'}
    (out/'dataset.json').write_text(json.dumps(report,indent=2)); return report

def validate_dataset(folder):
    d=json.loads((Path(folder)/'dataset.json').read_text())
    for s in ['train','val','test']:
        missing=[CLASSES[c] for c in CLASSES if d['counts'][s].get(str(c),0)==0]
        if missing: raise ValueError(f'{s} lacks labels for: {", ".join(missing)}. Add reference polygons in that geographic strip.')
    return d

def metrics(y,p):
    return {'confusion_matrix':confusion_matrix(y,p,labels=list(CLASSES)).tolist(),'report':classification_report(y,p,labels=list(CLASSES),target_names=list(CLASSES.values()),zero_division=0,output_dict=True)}

def train_rf(dataset,out):
    from sklearn.ensemble import RandomForestClassifier
    import joblib
    validate_dataset(dataset); rng=np.random.default_rng(42)
    def sample(split,cap):
        xs=[]; ys=[]; files=sorted(Path(dataset).glob(split+'_*.npz')); per=max(1,cap//len(files))
        for f in files:
            with np.load(f) as d:
                a=d['x'].transpose(1,2,0); y=d['y']; ix=np.flatnonzero(y.ravel()); ix=rng.choice(ix,min(len(ix),per),replace=False); xs.append(a.reshape(-1,6)[ix]); ys.append(y.ravel()[ix])
        return np.concatenate(xs),np.concatenate(ys)
    x,y=sample('train',60000)
    if set(y)!=set(CLASSES): raise ValueError('Sampled training data lacks a class; add more labels')
    model=RandomForestClassifier(n_estimators=80,max_depth=18,min_samples_leaf=3,class_weight='balanced_subsample',n_jobs=1,random_state=42); model.fit(x,y)
    out=Path(out); out.mkdir(parents=True,exist_ok=False); joblib.dump(model,out/'random_forest.joblib')
    from comparison import evaluate
    result=evaluate(dataset,lambda a:model.predict(a.transpose(1,2,0).reshape(-1,6)).reshape(a.shape[1:]),'val','Random Forest')
    (out/'metrics.json').write_text(json.dumps(result,indent=2)); return result

def predict(folder,out,predictor,size=128,progress=lambda x:None):
    out=Path(out); out.mkdir(parents=True,exist_ok=False); counts=np.zeros(6,np.int64)
    with sources(folder) as rs:
        r=rs[0]; profile=r.profile.copy(); profile.update(dtype='uint8',nodata=0,count=1,compress='deflate'); total=((r.width+size-1)//size)*((r.height+size-1)//size)
        with rio.open(out/'LULC.tif','w',**profile) as dst:
            dst.write_colormap(1,COLORS)
            for i,w in enumerate(windows(r,size)):
                a,good=read(rs,w); y=np.zeros(good.shape,np.uint8)
                if good.any():
                    # Match the non-overlapping evaluation tiles.
                    halo=0; x0=max(0,int(w.col_off)-halo); y0=max(0,int(w.row_off)-halo); x1=min(r.width,int(w.col_off+w.width)+halo); y1=min(r.height,int(w.row_off+w.height)+halo)
                    ext,_=read(rs,Window(x0,y0,x1-x0,y1-y0)); p=np.asarray(predictor(ext)); oy=int(w.row_off)-y0; ox=int(w.col_off)-x0; p=p[oy:oy+good.shape[0],ox:ox+good.shape[1]]
                    if p.shape!=good.shape or not np.isin(p,list(CLASSES)).all(): raise ValueError('Invalid model prediction')
                    y[good]=p[good]; counts+=np.bincount(y[good],minlength=6)
                dst.write(y,1,window=w); progress((i+1)/total)
        area=abs(r.transform.a*r.transform.e-r.transform.b*r.transform.d)/1e6 if r.crs.is_projected and r.crs.linear_units=='metre' else None
    with rio.open(out/'LULC.tif') as r:
        from PIL import Image
        scale=min(1,900/max(r.width,r.height)); a=r.read(1,out_shape=(max(1,int(r.height*scale)),max(1,int(r.width*scale))),resampling=Resampling.nearest); palette=np.array([COLORS[c] for c in range(6)],np.uint8); Image.fromarray(palette[a]).save(out/'LULC.png')
    with (out/'area.csv').open('w',newline='') as f:
        wr=csv.writer(f); wr.writerow(['class_id','class','pixels','area_km2','percent_of_valid']); total=counts.sum()
        for c,n in CLASSES.items(): wr.writerow([c,n,int(counts[c]),float(counts[c]*area) if area is not None else '',float(100*counts[c]/total) if total else 0])
    return out
