"""Shared evaluation protocol; select using validation, not test."""
import hashlib,json
from pathlib import Path
import numpy as np
from engine import validate_dataset

def dataset_id(root):
    root=Path(root); h=hashlib.sha256()
    for p in sorted([root/'dataset.json',*root.glob('*.npz')]):
        h.update(p.name.encode()); h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()

def summarize(cm):
    cm=np.asarray(cm,dtype=np.int64); tp=cm.diagonal(); den=cm.sum(0)+cm.sum(1)
    def ratio(a,b): return np.divide(a,b,out=np.zeros(5),where=b>0)
    return dict(confusion_matrix=cm.tolist(),accuracy=float(tp.sum()/max(1,cm.sum())),macro_f1=float(ratio(2*tp,den).mean()),mean_iou=float(ratio(tp,den-tp).mean()),class_precision=ratio(tp,cm.sum(0)).tolist(),class_recall=ratio(tp,cm.sum(1)).tolist(),class_f1=ratio(2*tp,den).tolist())

def evaluate(root,predictor,split,model):
    validate_dataset(root)
    if split not in ('val','test'): raise ValueError('Invalid split')
    cm=np.zeros((5,5),np.int64)
    for f in sorted(Path(root).glob(split+'_*.npz')):
        with np.load(f) as d:
            y=d['y']; good=y>0; p=np.asarray(predictor(d['x']))
            if p.shape!=y.shape or not np.isin(p,[1,2,3,4,5]).all(): raise ValueError('Invalid prediction')
            cm+=np.bincount(5*(y[good].astype(int)-1)+p[good].astype(int)-1,minlength=25).reshape(5,5)
    if not cm.sum(): raise ValueError('No reference pixels')
    return dict(model=model,split=split,dataset_id=dataset_id(root),**summarize(cm))

def compare(paths):
    rows=[json.loads(Path(p).read_text()) for p in paths]
    if not rows or any(r['split']!='val' for r in rows) or len({r['dataset_id'] for r in rows})!=1: raise ValueError('Use validation reports from the identical dataset only')
    if len({r['model'] for r in rows})!=len(rows): raise ValueError('Use one report per model')
    return sorted(rows,key=lambda r:(r['macro_f1'],r['mean_iou']),reverse=True)
