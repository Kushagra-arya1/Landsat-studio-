"""Read-only candidate inventory; no labels are accepted automatically."""
from pathlib import Path
import csv
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.warp import transform

root = Path(__file__).resolve().parent
ref = root / 'outputs' / 'reference'
splitfile = root / 'outputs' / 'rf_baseline' / 'spatial_split.csv'
with splitfile.open(newline='', encoding='utf-8-sig') as f:
    splits = {(int(r['row']), int(r['column'])): r['split'] for r in csv.DictReader(f)}
out = root / 'outputs' / 'reference_review'
out.mkdir(parents=True, exist_ok=True)
rows = []
with rasterio.open(ref / 'DW_candidate_classes.tif') as cls, rasterio.open(ref / 'DW_quality.tif') as quality:
    if (cls.shape, cls.crs, cls.transform) != (quality.shape, quality.crs, quality.transform) or quality.count != 3:
        raise ValueError('Reference grid or quality band mismatch')
    for r in range(0, cls.height, 128):
        for c in range(0, cls.width, 128):
            w = Window(c, r, min(128, cls.width-c), min(128, cls.height-r))
            a = cls.read(1, window=w)
            yy, xx = np.where(a == 7)
            if not len(yy):
                continue
            q = quality.read(window=w, masked=True).astype('float32').filled(np.nan)
            rr, cc = yy+r, xx+c
            east, north = rasterio.transform.xy(cls.transform, rr, cc)
            lon, lat = transform(cls.crs, 'EPSG:4326', east, north)
            for i, (y,x) in enumerate(zip(yy,xx)):
                conf,purity,coverage = (float(v) for v in q[:,y,x])
                rows.append(dict(row=int(rr[i]),column=int(cc[i]),split=splits.get((r,c),'unassigned'),latitude=lat[i],longitude=lon[i],confidence=conf,purity=purity,coverage=coverage,review_label='',review_source=''))
rows.sort(key=lambda x:(x['split'], -x['confidence']))
fields=['row','column','split','latitude','longitude','confidence','purity','coverage','review_label','review_source']
path=out/'bare_land_candidates.csv'
if path.exists():
    raise FileExistsError(f'{path} already exists; preserving prior review')
with path.open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
print('Total bare candidates:',len(rows))
for s in sorted(set(x['split'] for x in rows)):
    group=[x for x in rows if x['split']==s]
    print(s, 'candidates:',len(group),'quality >= 0.4:',sum(x['confidence']>=.4 and x['purity']>=.8 and x['coverage']>=.999999 for x in group))
print('Saved:',path)
print('Candidates only: no training labels changed.')
