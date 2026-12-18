from pathlib import Path
from datetime import datetime
import json, shutil
import streamlit as st
import numpy as np
import pandas as pd
from engine import inspect,label_raster,prepare,train_rf,predict,CLASSES,COLORS

st.set_page_config(page_title='Landsat Studio V3',page_icon='🛰️',layout='wide')
st.title('Landsat Studio V3 | Geospatial AI')
st.caption('Six-band Landsat classification • Random Forest / SegFormer-B0 / Prithvi (experimental) • local data / cloud training')
st.warning('No scientific accuracy is claimed until genuine reference labels and spatially held-out testing are available. Stop V1/V2 during heavy operations on an 8 GB laptop.')
parent=Path.home()/'Documents'/'Landsat_Results'; runs=sorted([p for p in parent.glob('run_*') if (p/'Merged_B2.tif').exists()],reverse=True)
folder=st.text_input('V2 output run folder',str(runs[0]) if runs else str(parent)).strip().strip('"')
root=Path(st.text_input('V3 output parent',str(Path(__file__).resolve().parents[1]/'outputs')).strip().strip('"'))
root.mkdir(parents=True,exist_ok=True)
def target(prefix): return root/(prefix+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
def guard(fn):
    try: fn()
    except Exception as e: st.error(str(e)); st.caption('Do not use partially generated outputs from a failed run.')
tabs=st.tabs(['1 · Inspect','2 · Reference labels','3 · Dataset','4 · Random Forest','5 · Transformer','6 · Classify','7 · Compare / final test'])
with tabs[0]:
    if st.button('Inspect V2 bands'):
        def action():
            st.json(inspect(folder)); m=Path(folder)/'manifest.json';
            if m.exists(): st.json(json.loads(m.read_text()))
            st.success('Six input grids are aligned. This checks structure, not scientific validity.')
        guard(action)
    rgb=Path(folder)/'RGB.png'
    if rgb.exists(): st.image(str(rgb),caption='V2 RGB preview')
with tabs[1]:
    st.markdown('Create independent reference polygons in QGIS using contemporaneous reference imagery. Use integer `class_id` values below. Do not label solely from NDVI thresholds or model outputs. Include all classes in west, middle and east geographic strips.')
    st.table(pd.DataFrame([{'ID':c,'Class':n} for c,n in CLASSES.items()]))
    vector=st.text_input('Reference polygon GeoPackage / shapefile path')
    if st.button('Rasterize reference polygons'):
        def action():
            p=target('labels')/'labels.tif'; label_raster(folder,vector.strip().strip('"'),p); st.session_state['labels']=str(p); st.success(str(p))
        guard(action)
with tabs[2]:
    lab=st.text_input('Aligned label raster path',st.session_state.get('labels',''))
    if st.button('Prepare 128 × 128 training tiles'):
        def action():
            p=target('dataset'); bar=st.progress(0); result=prepare(folder,lab.strip().strip('"'),p,128,bar.progress); st.session_state['dataset']=str(p); st.json(result); st.success(str(p)); st.info('All five classes must have labels in each split before training. Unknown pixels are ignored.')
        guard(action)
    ds=st.text_input('Prepared dataset folder',st.session_state.get('dataset',''))
    if st.button('Create Colab dataset ZIP'):
        def action():
            p=Path(ds.strip().strip('"')); from engine import validate_dataset
            validate_dataset(p); z=shutil.make_archive(str(p),'zip',p); st.success(z); st.caption('Upload this ZIP and the provided project ZIP to Colab. Do not upload confidential data without permission.')
        guard(action)
with tabs[3]:
    rfds=st.text_input('Dataset for Random Forest',st.session_state.get('dataset',''))
    if st.button('Train Random Forest'):
        def action():
            p=target('rf'); result=train_rf(rfds.strip().strip('"'),p); st.session_state['rf']=str(p/'random_forest.joblib'); st.json(result); st.success(str(p))
        guard(action)
with tabs[4]:
    st.markdown('Open `Train_SegFormer_Colab.ipynb` in Google Colab, enable a GPU runtime, and follow its cells. Training runs in Colab, not this local app. Download the trained model ZIP and extract it on your laptop. Prithvi: use Train_Prithvi_Colab.ipynb in a separate GPU runtime; experimental, not yet GPU-tested.')
    mp=st.text_input('Extracted SegFormer model folder (contains config.json and model.safetensors)')
    metric=st.text_input('Optional Transformer metrics.json path')
    if st.button('View Transformer evaluation'):
        def action():
            d=json.loads(Path(metric.strip().strip('"')).read_text()); st.json(d); st.dataframe(pd.DataFrame(d['confusion_matrix'],index=CLASSES.values(),columns=CLASSES.values()))
        guard(action)
with tabs[5]:
    mode=st.radio('Model',['Random Forest','SegFormer-B0','Prithvi-EO 2.0']); rf=st.text_input('Trusted Random Forest .joblib path',st.session_state.get('rf',''))
    st.caption('Only load models you created or trust. CPU inference can be slow; close other applications. No large raster is loaded into memory all at once.')
    pr=st.text_input('Trusted Prithvi checkpoint (.pt)')
    if st.button('Generate classification map',type='primary'):
        def action():
            if mode=='Random Forest':
                import joblib
                model=joblib.load(rf.strip().strip('"'))
                def fn(a): return model.predict(a.transpose(1,2,0).reshape(-1,6)).reshape(a.shape[1:])
            elif mode=='Prithvi-EO 2.0':
                from prithvi import load_predictor
                fn=load_predictor(pr.strip().strip(chr(34)))
            else:
                from transformer import load_predictor
                fn=load_predictor(mp.strip().strip('"'))
            p=target('lulc'); bar=st.progress(0); predict(folder,p,fn,128,bar.progress); (p/'run.json').write_text(json.dumps({'source':folder,'model_type':mode,'model_path':rf if mode=='Random Forest' else pr if mode=='Prithvi-EO 2.0' else mp},indent=2)); st.session_state['result']=str(p)
        guard(action)
    if 'result' in st.session_state:
        p=Path(st.session_state['result']); st.success(str(p)); st.image(str(p/'LULC.png')); df=pd.read_csv(p/'area.csv'); st.dataframe(df); st.bar_chart(df.set_index('class')['percent_of_valid']); st.download_button('Download area CSV',(p/'area.csv').read_bytes(),'area.csv'); st.caption('Full-resolution LULC.tif is saved on disk. Area totals describe predicted classes, not independently verified land cover.')

with tabs[6]:
    st.markdown('Compare validation reports only. Lock model choice before opening the test split.')
    reports=st.text_area('Validation metrics.json paths, one per line')
    if st.button('Compare validation reports'):
        def action():
            from comparison import compare
            rows=compare([p.strip().strip(chr(34)) for p in reports.splitlines() if p.strip()]); st.dataframe(pd.DataFrame(rows)[['model','accuracy','macro_f1','mean_iou']]); st.success('Highest validation macro F1: '+rows[0]['model'])
        guard(action)
    testds=st.text_input('Final test dataset folder',st.session_state.get('dataset',''))
    locked=st.checkbox('I have locked model selection and will not tune using the test results')
    if st.button('Evaluate selected classification model on test',disabled=not locked):
        def action():
            from comparison import evaluate
            if mode=='Random Forest':
                import joblib
                m=joblib.load(rf.strip().strip(chr(34)))
                fn=lambda a:m.predict(a.transpose(1,2,0).reshape(-1,6)).reshape(a.shape[1:])
            elif mode=='SegFormer-B0':
                from transformer import load_predictor
                fn=load_predictor(mp.strip().strip(chr(34)))
            else:
                from prithvi import load_predictor
                fn=load_predictor(pr.strip().strip(chr(34)))
            result=evaluate(testds.strip().strip(chr(34)),fn,'test',mode); p=target('final_test');p.mkdir();(p/'metrics.json').write_text(json.dumps(result,indent=2));st.json(result);st.success(str(p))
        guard(action)
