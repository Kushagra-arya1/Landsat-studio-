"""Experimental RF improvement: validation against pseudo-labels, not ground truth."""
from pathlib import Path
from contextlib import ExitStack
import json
import csv
import pandas as pd
from sklearn.metrics import jaccard_score
import numpy as np
import rasterio
from rasterio.windows import Window
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import joblib

ROOT = Path(__file__).resolve().parents[1]
LANDSAT = Path.home() / 'Documents/Landsat_Results/run_20261127_011113_610348'
REF = ROOT / 'outputs/reference'
OUT = ROOT / 'outputs/rf_improved'
BASE = ROOT / 'outputs/rf_baseline'
DATA = ROOT / 'outputs/transformer_improved_dataset'
NAMES = ['Forest (trees)', 'Agriculture', 'Water', 'Built-up', 'Barren land']
DW = [1, 4, 0, 6, 7]
THRESHOLDS = [0.6, 0.6, 0.6, 0.6, 0.4]
BLOCK = 128
SEED = 42


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(SEED)
    # Each group is a 3.84 km square. Assign whole groups, not individual pixels.
    pools = {split: {i: [] for i in range(1, 6)} for split in ('train', 'validation', 'test')}
    with rasterio.Env(GDAL_CACHEMAX=64 * 1024 * 1024), ExitStack() as stack:
        bands = [stack.enter_context(rasterio.open(LANDSAT / f'Merged_B{i}.tif')) for i in range(2, 8)]
        grid = bands[0]
        labels = stack.enter_context(rasterio.open(REF / 'DW_candidate_classes.tif'))
        quality = stack.enter_context(rasterio.open(REF / 'DW_quality.tif'))
        for src in bands + [labels, quality]:
            if (src.shape, src.crs, src.transform) != (grid.shape, grid.crs, grid.transform):
                raise ValueError(f'Grid mismatch: {src.name}')
        if grid.res != (30, 30) or quality.count != 3:
            raise ValueError('Unexpected resolution or quality band count')
        blocks = [(r, c) for r in range(0, grid.height, BLOCK) for c in range(0, grid.width, BLOCK)]
        # Fixed, reproducible block split. Keep a one-pixel border out of sampled data.
        order = rng.permutation(len(blocks))
        ntrain, nval = int(.7 * len(blocks)), int(.15 * len(blocks))
        assignment = {}
        for k, j in enumerate(order):
            assignment[blocks[j]] = 'train' if k < ntrain else ('validation' if k < ntrain+nval else 'test')
        saved = pd.read_csv(BASE / 'spatial_split.csv')
        original = {(int(t.row), int(t.column)): t.split for t in saved.itertuples()}
        if original != assignment:
            raise ValueError('Original split does not match baseline sampling procedure')
        print('Preparing geographically separated samples...', flush=True)
        for k, (r, c) in enumerate(blocks):
            h, w = min(BLOCK, grid.height-r), min(BLOCK, grid.width-c)
            if h < 3 or w < 3:
                continue
            win = Window(c,r,w,h)
            y = labels.read(1, window=win)
            conf, purity, coverage = quality.read(window=win)
            x = np.stack([s.read(1, window=win, masked=True).astype('float32').filled(np.nan) for s in bands], axis=-1)
            valid = np.isfinite(x).all(axis=-1) & (purity >= .8) & (coverage >= .999999) & (conf <= 1)
            valid[[0,-1],:] = False; valid[:,[0,-1]] = False
            split = assignment[r,c]
            for i, (dw, threshold) in enumerate(zip(DW, THRESHOLDS), 1):
                idx = np.flatnonzero(valid & (y == dw) & (conf >= threshold))
                if idx.size:
                    idx = rng.choice(idx, min(200, idx.size), replace=False)
                    pools[split][i].append(x.reshape(-1,6)[idx])
            if (k+1)%100 == 0 or k+1 == len(blocks):
                print(f'Sampling blocks: {k+1}/{len(blocks)}', flush=True)
        datasets = {}
        for split, classes in pools.items():
            xx, yy = [], []
            cap = 20000 if split == 'train' else 5000
            print(f'\n{split} samples:')
            for i, parts in classes.items():
                if not parts:
                    print(f'  {NAMES[i-1]}: 0'); continue
                values = np.concatenate(parts)
                values = values[rng.choice(len(values), min(cap,len(values)), replace=False)]
                xx.append(values); yy.append(np.full(len(values), i, dtype=np.uint8))
                print(f'  {NAMES[i-1]}: {len(values)}')
            if not xx:
                raise ValueError(f'No samples in {split} split')
            datasets[split] = (np.concatenate(xx), np.concatenate(yy))
        X, y = datasets['train']
        # Preserve the baseline sample selection, then append only accepted new pixels.
        report = pd.read_csv(DATA / 'supplementary_label_report.csv')
        added = report[report.status == 'Added supplementary label'].copy()
        if len(added) != 72 or added.duplicated(['row','column']).any():
            raise ValueError('Unexpected supplementary label report')
        coords = []
        for t in added.itertuples():
            r, c = int(t.row), int(t.column)
            if not (0 <= r < grid.height and 0 <= c < grid.width):
                raise ValueError('Candidate outside grid')
            if original.get((r//BLOCK*BLOCK,c//BLOCK*BLOCK)) != 'train':
                raise ValueError('Non-training candidate')
            coords.append(grid.xy(r,c))
        extra = np.column_stack([[float(v[0]) if not np.ma.is_masked(v[0]) else np.nan
                                  for v in src.sample(coords, masked=True)] for src in bands]).astype('float32')
        if not np.isfinite(extra).all():
            raise ValueError('Invalid supplementary spectrum')
        X = np.concatenate([X, extra])
        y = np.concatenate([y, np.full(len(extra),5,dtype=np.uint8)])
        counts = np.bincount(y,minlength=6)[1:]
        if np.any(counts == 0):
            raise ValueError('Missing class')
        print('Improved RF train counts:', counts.tolist(), flush=True)

        # Common full validation patches, using raw Landsat reflectance.
        vx, vy = [], []
        for path in sorted(DATA.rglob('val_*.npz')):
            r,c = map(int,path.stem.split('_')[-2:])
            if original.get((r,c)) != 'validation':
                raise ValueError(f'Wrong validation split: {path}')
            h,w = min(BLOCK,grid.height-r),min(BLOCK,grid.width-c)
            with np.load(path) as d:
                target = d['y'][:h,:w]
            raw = np.stack([src.read(1,window=Window(c,r,w,h),masked=True).astype('float32').filled(np.nan) for src in bands],axis=-1)
            keep = np.isin(target,[1,2,3,4,5])
            if not np.isfinite(raw[keep]).all():
                raise ValueError(f'Invalid validation spectrum: {path}')
            vx.append(raw[keep]); vy.append(target[keep])
        V, Y = np.concatenate(vx), np.concatenate(vy)
        if np.bincount(Y,minlength=6)[1:].tolist() != [44623,200743,7522,16404,24]:
            raise ValueError('Unexpected validation counts')
        ids = [1,2,3,4,5]
        def evaluate(model):
            pred = model.predict(V)
            return {'accuracy':float(accuracy_score(Y,pred)),
                    'macro_f1':float(f1_score(Y,pred,labels=ids,average='macro',zero_division=0)),
                    'mean_iou':float(jaccard_score(Y,pred,labels=ids,average='macro',zero_division=0)),
                    'report':classification_report(Y,pred,labels=ids,target_names=NAMES,zero_division=0,output_dict=True),
                    'confusion_matrix':confusion_matrix(Y,pred,labels=ids).tolist()}
        baseline = joblib.load(BASE/'random_forest_baseline.joblib')['model']
        baseline.n_jobs=2
        baseline.verbose=0
        base_metrics=evaluate(baseline)
        del baseline
        print('Baseline validation macro F1:',base_metrics['macro_f1'],flush=True)
        trials=[]
        best=None
        for multiplier in [1,2,4]:
            weights={i:float(len(y)/(5*counts[i-1])) for i in ids}
            weights[5]*=multiplier
            print('Training barren weight multiplier:',multiplier,flush=True)
            model=RandomForestClassifier(n_estimators=150,max_depth=20,min_samples_leaf=2,class_weight=weights,n_jobs=2,random_state=SEED,verbose=0)
            model.fit(X,y)
            result=evaluate(model)
            result['barren_weight_multiplier']=multiplier
            result['class_weights']=weights
            trials.append(result)
            print('Validation macro F1:',result['macro_f1'],'Barren:',result['report'][NAMES[4]],flush=True)
            if best is None or result['macro_f1']>best['macro_f1']:
                best=result
                joblib.dump({'model':model,'bands':[2,3,4,5,6,7],'class_names':dict(enumerate(NAMES,1)),'experimental':True},OUT/'random_forest_improved.joblib')
            del model
        metrics={'evaluation':'Held-out Dynamic World pseudo-label agreement, not independent accuracy','train_counts':counts.tolist(),'added_labels':len(extra),'validation_samples':len(Y),'baseline_validation':base_metrics,'trials':trials,'validation':best,'selected_multiplier':best['barren_weight_multiplier']}
        (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
        print('Selected multiplier:',best['barren_weight_multiplier'])
        print('Best validation macro F1:',best['macro_f1'])
        print('Baseline preserved; test evaluation and full raster deferred.')
        print('Outputs:',OUT)

if __name__ == '__main__':
    main()
