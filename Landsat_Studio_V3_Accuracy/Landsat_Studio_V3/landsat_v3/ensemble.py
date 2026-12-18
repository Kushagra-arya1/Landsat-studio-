"""Baseline comparison on identical pseudo-label pixels. No model retraining."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np

MODELS = ('rf','segformer','prithvi')

def tiles(root, split):
    for f in sorted(root.glob(f'{split}_*.npz')):
        with np.load(f) as d:
            yield f.stem, d['x'], d['y']

def save(out, name, stem, probs, y):
    p = np.asarray(probs, dtype=np.float32)
    if p.shape != (int((y>0).sum()),5) or not np.isfinite(p).all() or not np.allclose(p.sum(1),1,atol=1e-4):
        raise ValueError(f'Invalid probabilities: {name}/{stem}')
    folder=out/name; folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/f'{stem}.npz',p=p,y=y[y>0],label_hash=np.array(hashlib.sha256(y.tobytes()).hexdigest()))

def rf(root,out,checkpoint,landsat):
    import joblib, rasterio
    from rasterio.windows import Window
    from contextlib import ExitStack
    obj=joblib.load(checkpoint); model=obj['model']; model.n_jobs=2
    if list(obj['bands'])!=list(range(2,8)) or list(model.classes_)!=list(range(1,6)): raise ValueError('Unexpected RF bands/classes')
    with ExitStack() as stack:
        bands=[stack.enter_context(rasterio.open(landsat/f'Merged_B{i}.tif')) for i in range(2,8)]
        g=bands[0]
        for b in bands:
            if (b.shape,b.crs,b.transform)!=(g.shape,g.crs,g.transform): raise ValueError('Band grid mismatch')
        for split in ('val','test'):
            for stem,x,y in tiles(root,split):
                _,r,c=stem.split('_'); r,c=int(r),int(c); h,w=min(128,g.height-r),min(128,g.width-c)
                raw=np.full((6,128,128),np.nan,np.float32)
                raw[:,:h,:w]=np.stack([b.read(1,window=Window(c,r,w,h),masked=True).astype('float32').filled(np.nan) for b in bands])
                good=y>0; X=raw[:,good].T
                if not np.isfinite(X).all() or not np.allclose((np.clip(X,-.2,1.6)-.25)/.25,x[:,good].T,atol=1e-6): raise ValueError('Raster and tile mismatch: '+stem)
                save(out,'rf',stem,model.predict_proba(X),y)
            print('RF completed:',split,flush=True)

def neural(root,out,checkpoint,name):
    import torch
    from transformer import logits
    if not torch.cuda.is_available(): raise RuntimeError('Enable GPU')
    if name=='segformer':
        from transformers import SegformerForSemanticSegmentation
        model=SegformerForSemanticSegmentation.from_pretrained(checkpoint,local_files_only=True)
        if model.config.num_channels!=6 or model.config.num_labels!=5: raise ValueError('Wrong SegFormer checkpoint')
        forward=lambda t: logits(model,t)
    else:
        from prithvi import Prithvi
        model=Prithvi(False); model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)); forward=model
    model.to('cuda').eval()
    with torch.inference_mode():
        for split in ('val','test'):
            for stem,x,y in tiles(root,split):
                p=forward(torch.from_numpy(x[None]).to('cuda')).softmax(1)[0].cpu().numpy()
                save(out,name,stem,p[:,y>0].T,y)
            print(name,'completed:',split,flush=True)

def load(root,out,split):
    yy=[]; pp=[[] for _ in MODELS]
    for stem,x,y in tiles(root,split):
        target=y[y>0]; yy.append(target.astype(int)-1)
        for i,name in enumerate(MODELS):
            with np.load(out/name/f'{stem}.npz') as d:
                if not np.array_equal(d['y'],target) or d['label_hash'].item()!=hashlib.sha256(y.tobytes()).hexdigest(): raise ValueError('Reference mismatch '+stem)
                p=d['p'];
                if p.shape!=(len(target),5) or not np.isfinite(p).all() or not np.allclose(p.sum(1),1,atol=1e-4): raise ValueError('Invalid stored probabilities')
                pp[i].append(p)
    return np.concatenate(yy),np.stack([np.concatenate(p) for p in pp])

def metrics(y,p):
    pred=p.argmax(1); cm=np.bincount(5*y+pred,minlength=25).reshape(5,5); tp=cm.diagonal(); den=cm.sum(0)+cm.sum(1)
    f=np.divide(2*tp,den,out=np.zeros(5),where=den>0); iou=np.divide(tp,den-tp,out=np.zeros(5),where=den>0)
    return dict(accuracy=float(tp.sum()/cm.sum()),macro_f1=float(f.mean()),mean_iou=float(iou.mean()),class_f1=f.tolist(),confusion_matrix=cm.tolist())

def combine(root,out):
    y,p=load(root,out,'val'); best=None
    # All three models must contribute; 0.1 grid, no test tuning.
    for a in range(1,9):
        for b in range(1,10-a):
            c=10-a-b
            if c<1: continue
            w=np.array([a,b,c])/10
            m=metrics(y,np.einsum('i,ijk->jk',w,p)); key=(m['macro_f1'],m['mean_iou'])
            if best is None or key>best[0]: best=(key,w,m)
    _,w,em=best
    val={n:metrics(y,p[i]) for i,n in enumerate(MODELS)}; val['ensemble']=em
    selected=max(val,key=lambda n:(val[n]['macro_f1'],val[n]['mean_iou']))
    del y,p
    y,p=load(root,out,'test'); test={n:metrics(y,p[i]) for i,n in enumerate(MODELS)}; test['ensemble']=metrics(y,np.einsum('i,ijk->jk',w,p))
    result=dict(evaluation='Dynamic World pseudo-label agreement, not independent accuracy',weights=dict(zip(MODELS,w.tolist())),selected_on_validation=selected,validation=val,test=test)
    (out/'ensemble_metrics.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=(*MODELS,'combine')); p.add_argument('--dataset',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--checkpoint',type=Path); p.add_argument('--landsat',type=Path); a=p.parse_args()
    if a.mode=='rf': rf(a.dataset,a.out,a.checkpoint,a.landsat)
    elif a.mode=='combine': combine(a.dataset,a.out)
    else: neural(a.dataset,a.out,a.checkpoint,a.mode)
