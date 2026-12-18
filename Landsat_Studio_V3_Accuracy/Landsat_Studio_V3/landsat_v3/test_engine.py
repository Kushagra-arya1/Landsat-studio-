import tempfile, unittest
from pathlib import Path
import numpy as np
import rasterio as rio
from rasterio.transform import from_origin
from engine import FEATURES,inspect,prepare,train_rf,predict,validate_dataset,label_raster
class TestPipeline(unittest.TestCase):
    def test_pipeline(self):
        import joblib
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); v=p/'v2'; v.mkdir(); h,w=64,640
            labels=(np.indices((h,w))[0]%5+1).astype('uint8'); labels[:2,:]=0
            profile=dict(driver='GTiff',width=w,height=h,count=1,crs='EPSG:32644',transform=from_origin(500000,2600000,30,30),dtype='float32',nodata=-9999)
            for i,n in enumerate(FEATURES):
                a=labels.astype('float32')*.1+i*.01; a[:2,:]=-9999
                with rio.open(v/f'{n}.tif','w',**profile) as f: f.write(a,1)
            with rio.open(p/'labels.tif','w',**(profile|dict(dtype='uint8',nodata=0))) as f: f.write(labels,1)
            self.assertEqual(inspect(v)['width'],w)
            prepare(v,p/'labels.tif',p/'tiles',32); validate_dataset(p/'tiles')
            result=train_rf(p/'tiles',p/'rf'); self.assertGreater(result['accuracy'],.95)
            m=joblib.load(p/'rf'/'random_forest.joblib'); predict(v,p/'map',lambda a:m.predict(a.transpose(1,2,0).reshape(-1,6)).reshape(a.shape[1:]),32)
            with rio.open(p/'map'/'LULC.tif') as f: np.testing.assert_array_equal(f.read(1),labels)
            self.assertTrue((p/'map'/'area.csv').exists())
if __name__=='__main__': unittest.main()
