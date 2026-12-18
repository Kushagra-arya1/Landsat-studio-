import streamlit as st
import rasterio
from rasterio.enums import Resampling
import numpy as np
from pathlib import Path
import tempfile, zipfile, io
from PIL import Image

st.set_page_config(page_title='Landsat Studio', page_icon='🛰️', layout='wide')
st.title('Landsat Studio')
st.caption('Local satellite image processing • Landsat 8/9 Collection 2 Level-2')
st.info('Upload original TIFF bands from a single scene. Files stay on the computer running this local app.')
files=st.file_uploader('Select Landsat TIFF and MTL files together', type=['tif','tiff','txt'], accept_multiple_files=True)
mode=st.selectbox('Processing operation',['True colour (B4, B3, B2)','False colour (B5, B4, B3)','NDVI (B5, B4)','NDWI (B3, B5)','NDBI (B6, B5)'])
full=st.checkbox('Full resolution output (requires more RAM)',False)
if st.button('Process images', type='primary'):
    try:
        with tempfile.TemporaryDirectory() as tmp:
            paths={}
            for f in files:
                p=Path(tmp)/Path(f.name).name
                p.write_bytes(f.getbuffer()); paths[p.name.upper()]=p
            def find(suffix):
                matches=[p for n,p in paths.items() if n.endswith(suffix)]
                if len(matches)!=1: raise ValueError(f'Upload exactly one file ending in {suffix}')
                return matches[0]
            bands={'True colour (B4, B3, B2)': [4,3,2], 'False colour (B5, B4, B3)':[5,4,3], 'NDVI (B5, B4)':[5,4], 'NDWI (B3, B5)':[3,5], 'NDBI (B6, B5)':[6,5]}[mode]
            first=find(f'_SR_B{bands[0]}.TIF'); prefix=first.name.upper().split('_SR_B')[0]
            if not ('_L2SP_' in prefix or '_L2SR_' in prefix): raise ValueError('Only original Landsat Level-2 SR products are supported.')
            with rasterio.open(first) as s:
                profile=s.profile.copy(); grid=(s.crs,s.transform,s.width,s.height)
                ratio=1 if full else min(1,1600/max(s.width,s.height)); h=max(1,round(s.height*ratio)); w=max(1,round(s.width*ratio)); transform=s.transform * s.transform.scale(s.width/w,s.height/h)
            def read(suffix):
                p=find(suffix)
                if not p.name.upper().startswith(prefix+'_'): raise ValueError('Files must belong to the same scene.')
                with rasterio.open(p) as s:
                    if (s.crs,s.transform,s.width,s.height)!=grid: raise ValueError('Raster grids do not match.')
                    return s.read(1,out_shape=(h,w),masked=True,resampling=Resampling.nearest)
            qa=read('_QA_PIXEL.TIF'); sat=read('_QA_RADSAT.TIF')
            bad=np.ma.getmaskarray(qa)|np.ma.getmaskarray(sat)|((qa.filled(0)&63)!=0)|((sat.filled(0)&511)!=0)|((sat.filled(0)&2048)!=0)
            arrays=[]
            for b in bands:
                raw=read(f'_SR_B{b}.TIF'); a=raw.astype('float32').filled(np.nan); a[(raw.filled(0)==0)|bad]=np.nan; arrays.append(a*0.0000275-0.2)
            valid=np.logical_and.reduce([np.isfinite(a) for a in arrays]);
            if not valid.any(): raise ValueError('No valid pixels remain after quality masking.')
            if len(bands)==3:
                rgb=[]
                for a in arrays:
                    lo,hi=np.percentile(a[valid],[2,98]); rgb.append(np.nan_to_num(np.clip((a-lo)/max(hi-lo,1e-6),0,1)))
                result=(np.stack(rgb)*255).astype('uint8'); result[:,~valid]=0; preview=np.moveaxis(result,0,-1); dtype='uint8'; nodata=None
            else:
                a,b=arrays; den=a+b; valid &= (a>=0)&(b>=0)&(den>1e-6); idx=np.divide(a-b,den,out=np.full_like(a,np.nan),where=valid); result=np.where(valid,idx,-9999).astype('float32')[None]; dtype='float32'; nodata=-9999
                import matplotlib
                preview=(matplotlib.colormaps['RdYlGn' if mode.startswith('NDVI') else 'RdBu'](np.nan_to_num((idx+1)/2))*255).astype('uint8'); preview[~valid]=[0,0,0,0]
            profile.update(driver='GTiff',height=h,width=w,transform=transform,count=result.shape[0],dtype=dtype,nodata=nodata,compress='deflate'); profile.pop('blockxsize',None);profile.pop('blockysize',None);profile.pop('tiled',None)
            out=Path(tmp)/'processed.tif'
            with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
                with rasterio.open(out,'w',**profile) as dst: dst.write(result); dst.write_mask(valid.astype('uint8')*255)
            png=io.BytesIO(); Image.fromarray(preview).save(png,format='PNG')
            st.session_state['result']=(out.read_bytes(),png.getvalue(),mode,w,h,float(valid.mean()))
    except Exception as e: st.error(str(e))
if 'result' in st.session_state:
    tif,png,label,w,h,coverage=st.session_state['result']; st.subheader(label); st.caption(f'{w} × {h} pixels • {coverage:.1%} valid pixels'); st.image(png); c,d=st.columns(2); c.download_button('Download GeoTIFF',tif,'processed.tif','image/tiff'); d.download_button('Download PNG',png,'preview.png','image/png')
