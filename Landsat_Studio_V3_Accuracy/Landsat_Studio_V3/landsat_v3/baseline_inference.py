"""Windowed inference for the saved Landsat Studio baseline checkpoints."""
from pathlib import Path
import json, csv
import numpy as np
from engine import sources, windows, CLASSES, COLORS


def run(folder, out, root, mode, progress=lambda x: None, device='cpu'):
    import rasterio as rio
    from rasterio.enums import Resampling
    from PIL import Image
    from contextlib import ExitStack
    root, out = Path(root), Path(out)
    keys = ['rf','segformer','prithvi'] if mode == 'ensemble' else [mode]
    if not set(keys) <= {'rf','segformer','prithvi'}: raise ValueError('Unknown model')
    weights = {mode:1.0}
    if mode == 'ensemble':
        weights = json.loads((root/'ensemble'/'ensemble_metrics.json').read_text())['weights']
        if set(weights) != set(keys) or min(weights.values()) <= 0 or not np.isclose(sum(weights.values()),1): raise ValueError('Invalid saved ensemble weights')
    if 'rf' in keys:
        import joblib
        obj=joblib.load(root/'rf_baseline'/'random_forest_baseline.joblib')
        rf=obj['model']; rf.n_jobs=2; rf.verbose=0
        if list(obj['bands']) != list(range(2,8)) or list(rf.classes_) != list(range(1,6)): raise ValueError('Unexpected RF bands/classes')
    if any(k!='rf' for k in keys):
        import torch
        torch.set_num_threads(2)
        if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('GPU unavailable')
    if 'segformer' in keys:
        from transformers import SegformerForSemanticSegmentation
        from transformer import logits
        seg=SegformerForSemanticSegmentation.from_pretrained(root/'segformer_baseline'/'model',local_files_only=True).to(device).eval()
        if seg.config.num_channels!=6 or seg.config.num_labels!=5: raise ValueError('Unexpected SegFormer configuration')
    if 'prithvi' in keys:
        from prithvi import Prithvi
        pri=Prithvi(False)
        pri.load_state_dict(torch.load(root/'prithvi_baseline'/'prithvi.pt',map_location='cpu',weights_only=True))
        pri.to(device).eval()
    counts=np.zeros(6,np.int64)
    out.mkdir(parents=True,exist_ok=False)
    with sources(folder) as rs, ExitStack() as stack:
        ref=rs[0]; profile=ref.profile.copy(); profile.update(count=1,dtype='uint8',nodata=0,compress='deflate'); profile.pop('predictor',None)
        dst=stack.enter_context(rio.open(out/'LULC.tif','w',**profile)); dst.write_colormap(1,COLORS)
        profile.update(dtype='float32',nodata=-9999)
        conf=stack.enter_context(rio.open(out/'Confidence.tif','w',**profile))
        total=((ref.width+127)//128)*((ref.height+127)//128)
        for i,w in enumerate(windows(ref,128),1):
            raw=np.stack([b.read(1,window=w,masked=True).astype('float32').filled(np.nan) for b in rs]); good=np.isfinite(raw).all(0); h,ww=good.shape
            y=np.zeros((h,ww),np.uint8); score=np.full((h,ww),-9999,np.float32)
            if good.any():
                p=np.zeros((int(good.sum()),5),np.float64)
                if 'rf' in keys: p+=weights['rf']*rf.predict_proba(raw[:,good].T)
                if any(k!='rf' for k in keys):
                    x=(np.clip(np.where(np.isfinite(raw),raw,0),-.2,1.6)-.25)/.25; x[:,~good]=0
                    pad=np.zeros((6,128,128),np.float32); pad[:,:h,:ww]=x
                    t=torch.from_numpy(pad[None]).to(device)
                    with torch.inference_mode():
                        if 'segformer' in keys: p+=weights['segformer']*logits(seg,t).softmax(1)[0,:,:h,:ww].cpu().numpy()[:,good].T
                        if 'prithvi' in keys: p+=weights['prithvi']*pri(t).softmax(1)[0,:,:h,:ww].cpu().numpy()[:,good].T
                if not np.isfinite(p).all() or not np.allclose(p.sum(1),1,atol=1e-4): raise ValueError('Invalid probabilities')
                y[good]=p.argmax(1)+1; score[good]=p.max(1)
            dst.write(y,1,window=w); conf.write(score,1,window=w); counts+=np.bincount(y.ravel(),minlength=6); progress(i/total)
        area=abs(ref.transform.a*ref.transform.e-ref.transform.b*ref.transform.d)/1e6 if ref.crs.is_projected and ref.crs.linear_units=='metre' else None
    with rio.open(out/'LULC.tif') as src:
        scale=min(1,1000/max(src.width,src.height)); a=src.read(1,out_shape=(max(1,int(src.height*scale)),max(1,int(src.width*scale))),resampling=Resampling.nearest)
        Image.fromarray(np.array([COLORS[c] for c in range(6)],np.uint8)[a]).save(out/'LULC.png')
    n=int(counts[1:].sum())
    with (out/'area.csv').open('w',newline='') as f:
        wr=csv.writer(f); wr.writerow(['class_id','class','pixels','area_km2','percent_of_valid'])
        for c,name in CLASSES.items(): wr.writerow([c,name,int(counts[c]),counts[c]*area if area is not None else '',100*counts[c]/n if n else 0])
    (out/'run.json').write_text(json.dumps(dict(source=str(folder),model=mode,weights=weights,valid_pixels=n,evaluation='Predicted classes; confidence is not independent accuracy'),indent=2))
    return out
