"""Experimental RF baseline: evaluation against pseudo-labels, not ground truth."""
from pathlib import Path
from contextlib import ExitStack
import json
import csv
import numpy as np
import rasterio
from rasterio.windows import Window
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import joblib

ROOT = Path(__file__).resolve().parents[1]
LANDSAT = Path.home() / 'Documents/Landsat_Results/run_20261127_011113_610348'
REF = ROOT / 'outputs/reference'
OUT = ROOT / 'outputs/rf_baseline'
NAMES = ['Forest (trees)', 'Agriculture', 'Water', 'Built-up', 'Barren land']
DW = [1, 4, 0, 6, 7]
THRESHOLDS = [0.6, 0.6, 0.6, 0.6, 0.4]
BLOCK = 128
SEED = 42


def main():
    OUT.mkdir(parents=True, exist_ok=True)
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
        with (OUT / 'spatial_split.csv').open('w', newline='') as f:
            writer = csv.writer(f); writer.writerow(['row','column','split'])
            writer.writerows((r,c,assignment[r,c]) for r,c in blocks)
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
        if len(np.unique(y)) != 5:
            raise ValueError('Training split lacks a target class. Inspect sample counts; do not silently drop classes.')
        print(f'\nTRAINING RANDOM FOREST on {len(y):,} pixels...', flush=True)
        model = RandomForestClassifier(n_estimators=150, max_depth=20, min_samples_leaf=2, class_weight='balanced', n_jobs=2, random_state=SEED, verbose=1)
        model.fit(X,y)
        joblib.dump({'model':model, 'bands':[2,3,4,5,6,7], 'class_names':dict(enumerate(NAMES,1)), 'experimental':True}, OUT/'random_forest_baseline.joblib')
        metrics = {'evaluation':'Agreement with held-out Dynamic World pseudo-labels; not independent accuracy', 'train_samples':len(y), 'thresholds':dict(zip(NAMES,THRESHOLDS)), 'split_seed':SEED}
        for split in ('validation','test'):
            Xs, ys = datasets[split]
            pred = model.predict(Xs)
            present = np.unique(ys).tolist()
            report = classification_report(ys,pred,labels=[1,2,3,4,5],target_names=NAMES,zero_division=0,output_dict=True)
            metrics[split] = {'samples':len(ys), 'accuracy':float(accuracy_score(ys,pred)), 'macro_f1_present_classes':float(f1_score(ys,pred,labels=present,average='macro',zero_division=0)), 'missing_reference_classes':[NAMES[i-1] for i in range(1,6) if i not in present], 'confusion_matrix':confusion_matrix(ys,pred,labels=[1,2,3,4,5]).tolist(), 'report':report}
            print(f'\n{split.upper()} pseudo-label agreement: {metrics[split]["accuracy"]:.2%}')
            print(classification_report(ys,pred,labels=[1,2,3,4,5],target_names=NAMES,zero_division=0))
            if metrics[split]['missing_reference_classes']:
                print('WARNING: Missing reference classes:',metrics[split]['missing_reference_classes'])
        (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
        print('\nGenerating full classification raster...',flush=True)
        profile = grid.profile.copy()
        profile.update(driver='GTiff',count=1,dtype='uint8',nodata=0,compress='deflate',tiled=True,blockxsize=128,blockysize=128)
        with rasterio.open(OUT/'RF_baseline_classification.tif','w',**profile) as dst:
            for k,(r,c) in enumerate(blocks):
                h,w = min(BLOCK,grid.height-r),min(BLOCK,grid.width-c)
                win = Window(c,r,w,h)
                x = np.stack([s.read(1,window=win,masked=True).astype('float32').filled(np.nan) for s in bands],axis=-1)
                valid = np.isfinite(x).all(axis=-1)
                result = np.zeros((h,w),dtype=np.uint8)
                if valid.any(): result[valid] = model.predict(x[valid]).astype(np.uint8)
                dst.write(result,1,window=win)
                if (k+1)%100==0 or k+1==len(blocks): print(f'Classification: {k+1}/{len(blocks)} blocks',flush=True)
        print('\nBASELINE COMPLETED. Outputs:',OUT)
        print('Experimental results only; independent reference verification remains necessary.')

if __name__ == '__main__':
    main()
