import tempfile
from pathlib import Path
import numpy as np, rasterio as r
from rasterio.transform import from_origin
from engine import process
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp); fs=[]
 for j in range(3):
  f=p/str(j); f.mkdir(); fs.append(f); prefix=f'LC09_L2SP_TEST{j}'
  (f/f'{prefix}_MTL.txt').write_text('GROUP = IMAGE_ATTRIBUTES\nDATE_ACQUIRED = 2026-10-25\nCLOUD_COVER = 0.13\nEND_GROUP = IMAGE_ATTRIBUTES\nGROUP = LEVEL2_SURFACE_REFLECTANCE_PARAMETERS\n'+''.join(f'REFLECTANCE_MULT_BAND_{i} = 0.0000275\nREFLECTANCE_ADD_BAND_{i} = -0.2\n' for i in range(1,8))+'END_GROUP = LEVEL2_SURFACE_REFLECTANCE_PARAMETERS\n')
  for suffix,value in [(f'SR_B{i}',20000 if i==5 else 10000) for i in range(1,8)]+[('QA_PIXEL',0),('QA_RADSAT',0)]:
   with r.open(f/f'{prefix}_{suffix}.TIF','w',driver='GTiff',width=10,height=10,count=1,dtype='uint16',crs='EPSG:32644',transform=from_origin(300000+j*240,2800000,30,30)) as d: d.write(np.full((10,10),value,np.uint16),1)
 out=process(fs,p/'out')
 with r.open(out/'NDVI.tif') as d:
  a=d.read(1,masked=True); print(d.shape,a.mean()); assert d.width==26; assert abs(a.mean()-(.35-.075)/(.35+.075))<1e-5
 print('Synthetic mosaic and NDVI passed')
