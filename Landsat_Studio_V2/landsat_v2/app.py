from pathlib import Path
from datetime import datetime
import streamlit as st
import pandas as pd
from engine import scene, process

st.set_page_config(page_title='Landsat Studio V2',page_icon='🛰️',layout='wide')
st.title('🛰️ Landsat Studio V2')
st.caption('Local Python processing • Landsat 8/9 Collection 2 Level-2')
st.info('Select original scene folders on this computer. No cloud upload or copying of large TIFF files is required. Original data is never modified.')
root=st.text_input('USGS dataset folder (copy the full path from File Explorer)',placeholder=r'C:\Users\YourName\Desktop\NIKITA MAM\Input data\USGS')
base=Path(root.strip().strip('"')) if root.strip() else None
folders=[]
for i in range(1,4):
    default=str(base/f'landsat 8 {i}') if base else ''
    override=st.text_input(f'Scene {i} folder override (optional)',placeholder=default,key=f'folder{i}')
    if override.strip() or default: folders.append(override.strip().strip('"') or default)
clip=st.checkbox('Clip to basin boundary',value=True)
basin_override=st.text_input('Basin shapefile path override (optional)',placeholder=str(base/'BASINt.shp') if base else '')
basin=(basin_override.strip().strip('"') or (str(base/'BASINt.shp') if base else '')) if clip else ''
out=st.text_input('Output parent folder',value=str(Path.home()/'Documents'/'Landsat_Results'))
resolution=st.selectbox('Output resolution (metres)',[30,60,90,150,300],index=3,help='150 m is a faster preview. Use 30 m for final analysis if the input is 30 m.')
allow=st.checkbox('Allow different acquisition dates (review dates first)')
if st.button('Inspect input scenes'):
    try:
        rows=[scene(f) for f in folders]; st.dataframe([{k:str(s[k]) for k in ['id','date','cloud','crs','bounds']} for s in rows]); st.success('Input grids and required files verified.')
    except Exception as e: st.error(str(e))
if st.button('Process / merge all scenes',type='primary'):
    st.session_state.pop('output',None)
    try:
        if not folders: raise ValueError('Enter at least one scene folder')
        if clip and not basin: raise ValueError('Enter the basin shapefile path or disable clipping')
        parent=Path(out.strip('"')); target=parent/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
        p=st.progress(0,text='Processing rasters in blocks…')
        result=process(folders,target,basin.strip().strip('"') or None,resolution,allow,lambda v:p.progress(float(v)))
        st.session_state['output']=str(result); st.success('Processing complete')
    except Exception as e: st.error(str(e)); st.caption('If a run failed, its partial output folder should not be used.')
if 'output' in st.session_state:
    result=Path(st.session_state['output']); st.subheader('Results'); st.code(str(result)); st.caption('Full-resolution files are saved directly to this folder; PNGs are reduced-size visual previews.')
    name=st.radio('View output',['RGB','FCC','NDVI','NDWI','NDBI'],horizontal=True)
    st.image(str(result/f'{name}.png'))
    if name in ['NDVI','NDWI','NDBI']:
        import matplotlib.pyplot as plt
        import matplotlib as mpl
        fig,ax=plt.subplots(figsize=(6,.55)); fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-1,1),cmap='RdYlGn' if name=='NDVI' else 'RdBu'),cax=ax,orientation='horizontal'); st.pyplot(fig); plt.close(fig)
    st.download_button('Download PNG',(result/f'{name}.png').read_bytes(),f'{name}.png','image/png')
    tif=result/f'{name}.tif'
    if tif.stat().st_size<100_000_000: st.download_button('Download GeoTIFF',tif.read_bytes(),tif.name,'image/tiff')
    else: st.info('Large GeoTIFF: open it directly from the output folder instead of downloading.')
    st.dataframe(pd.read_csv(result/'statistics.csv')); st.download_button('Download statistics CSV',(result/'statistics.csv').read_bytes(),'statistics.csv'); st.json((result/'manifest.json').read_text())
