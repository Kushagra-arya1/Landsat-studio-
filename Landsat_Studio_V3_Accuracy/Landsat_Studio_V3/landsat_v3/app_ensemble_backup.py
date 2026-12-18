from pathlib import Path
from datetime import datetime
import json, shutil
import streamlit as st
import numpy as np
import pandas as pd
from engine import inspect,label_raster,prepare,train_rf,predict,CLASSES,COLORS

st.set_page_config(page_title='Landsat Studio V3',page_icon='🛰️',layout='wide')
st.title('Landsat Studio V3 | Geospatial AI')
st.caption('Six-band Landsat classification • Random Forest / SegFormer-B0 / Prithvi / Ensemble • local results / cloud training')
st.warning('Baseline metrics measure Dynamic World pseudo-label agreement, not independently verified accuracy. Stop V1/V2 during heavy operations on an 8 GB laptop.')
parent=Path.home()/'Documents'/'Landsat_Results'; runs=sorted([p for p in parent.glob('run_*') if (p/'Merged_B2.tif').exists()],reverse=True)
folder=st.text_input('V2 output run folder',str(runs[0]) if runs else str(parent)).strip().strip('"')
root=Path(st.text_input('V3 output parent',str(Path(__file__).resolve().parents[1]/'outputs')).strip().strip('"'))
root.mkdir(parents=True,exist_ok=True)
def target(prefix): return root/(prefix+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
def guard(fn):
    try: fn()
    except Exception as e: st.error(str(e)); st.caption('Do not use partially generated outputs from a failed run.')
tabs=st.tabs(['1 · Inspect','2 · Reference labels','3 · Dataset','4 · Random Forest','5 · Transformer','6 · Classify','7 · Compare / final test','8 · Ensemble dashboard'])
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
    ds=st.text_input('Prepared dataset folder',st.session_state.get('dataset', str(root/'transformer_baseline_dataset') if (root/'transformer_baseline_dataset'/'dataset.json').is_file() else ''))
    if st.button('Create Colab dataset ZIP'):
        def action():
            p=Path(ds.strip().strip('"')); from engine import validate_dataset
            validate_dataset(p); z=shutil.make_archive(str(p),'zip',p); st.success(z); st.caption('Upload this ZIP and the provided project ZIP to Colab. Do not upload confidential data without permission.')
        guard(action)
with tabs[3]:
    rfds=st.text_input('Dataset for Random Forest',st.session_state.get('dataset', str(root/'transformer_baseline_dataset') if (root/'transformer_baseline_dataset'/'dataset.json').is_file() else ''))
    if st.button('Train Random Forest'):
        def action():
            p=target('rf'); result=train_rf(rfds.strip().strip('"'),p); st.session_state['rf']=str(p/'random_forest.joblib'); st.json(result); st.success(str(p))
        guard(action)
with tabs[4]:
    st.markdown('Open `Train_SegFormer_Colab.ipynb` in Google Colab, enable a GPU runtime, and follow its cells. Training runs in Colab, not this local app. Download the trained model ZIP and extract it on your laptop. Prithvi: use Train_Prithvi_Colab.ipynb in a separate GPU runtime; the baseline has completed GPU training. Saved baseline results are in tab 8.')
    mp=st.text_input('Extracted SegFormer model folder (contains config.json and model.safetensors)', str(root/'segformer_baseline'/'model') if (root/'segformer_baseline'/'model').is_dir() else '')
    metric=st.text_input('Optional Transformer metrics.json path')
    if st.button('View Transformer evaluation'):
        def action():
            d=json.loads(Path(metric.strip().strip('"')).read_text()); st.json(d); st.dataframe(pd.DataFrame(d['confusion_matrix'],index=CLASSES.values(),columns=CLASSES.values()))
        guard(action)
with tabs[5]:
    st.info('For the saved full-basin ensemble map and confidence, open tab 8. The controls below are the original single-model inference workflow.')
    mode=st.radio('Model',['Random Forest','SegFormer-B0','Prithvi-EO 2.0']); rf=st.text_input('Trusted Random Forest .joblib path',st.session_state.get('rf',''))
    st.caption('Only load models you created or trust. CPU inference can be slow; close other applications. No large raster is loaded into memory all at once.')
    pr=st.text_input('Trusted Prithvi checkpoint (.pt)', str(root/'prithvi_baseline'/'prithvi.pt') if (root/'prithvi_baseline'/'prithvi.pt').is_file() else '')
    if st.button('Generate classification map',type='primary'):
        def action():
            if mode=='Random Forest':
                import joblib
                model=joblib.load(rf.strip().strip('"'))
                if isinstance(model, dict): raise ValueError('This is the raw-reflectance baseline RF checkpoint. Use tab 8 for its saved evaluation; this legacy tool expects an estimator trained on normalized tiles.')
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
    st.info('The completed four-configuration common evaluation is displayed in tab 8. Do not tune using the baseline test results.')
    st.markdown('Compare validation reports only. Lock model choice before opening the test split.')
    reports=st.text_area('Validation metrics.json paths, one per line')
    if st.button('Compare validation reports'):
        def action():
            from comparison import compare
            rows=compare([p.strip().strip(chr(34)) for p in reports.splitlines() if p.strip()]); st.dataframe(pd.DataFrame(rows)[['model','accuracy','macro_f1','mean_iou']]); st.success('Highest validation macro F1: '+rows[0]['model'])
        guard(action)
    testds=st.text_input('Final test dataset folder',st.session_state.get('dataset', str(root/'transformer_baseline_dataset') if (root/'transformer_baseline_dataset'/'dataset.json').is_file() else ''))
    locked=st.checkbox('I have locked model selection and will not tune using the test results')
    if st.button('Evaluate selected classification model on test',disabled=not locked):
        def action():
            from comparison import evaluate
            if mode=='Random Forest':
                import joblib
                m=joblib.load(rf.strip().strip(chr(34)))
                if isinstance(m, dict): raise ValueError('Raw-reflectance baseline RF cannot be evaluated on normalized tiles by this legacy tool. See the common evaluation in tab 8.')
                fn=lambda a:m.predict(a.transpose(1,2,0).reshape(-1,6)).reshape(a.shape[1:])
            elif mode=='SegFormer-B0':
                from transformer import load_predictor
                fn=load_predictor(mp.strip().strip(chr(34)))
            else:
                from prithvi import load_predictor
                fn=load_predictor(pr.strip().strip(chr(34)))
            result=evaluate(testds.strip().strip(chr(34)),fn,'test',mode); p=target('final_test');p.mkdir();(p/'metrics.json').write_text(json.dumps(result,indent=2));st.json(result);st.success(str(p))
        guard(action)

# Read-only dashboard for the completed Dynamic World baseline.
BASELINE_CLASSES = ['Forest', 'Agriculture', 'Water', 'Built-up Area', 'Barren Land']
BASELINE_COLORS = ['#267542', '#A2BF43', '#3987DB', '#CE6653', '#C6A373']
MODEL_NAMES = {'rf': 'Random Forest', 'segformer': 'SegFormer-B0',
               'prithvi': 'Prithvi-EO V2', 'ensemble': 'Combined ensemble'}

@st.cache_data(show_spinner=False, max_entries=4)
def confidence_preview(path, modified):
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(path) as src:
        scale = min(1.0, 1200/max(src.width, src.height))
        a = src.read(1, out_shape=(max(1, round(src.height*scale)),
                                    max(1, round(src.width*scale))),
                     masked=True, resampling=Resampling.nearest)
    data = a.filled(np.nan)
    valid = np.isfinite(data) & (data >= 0) & (data <= 1)
    # Fixed 0–1 color scale; white is nodata, not a high confidence score.
    stops = np.array([[68,1,84], [59,82,139], [33,145,140],
                      [94,201,98], [253,231,37]], dtype=float)
    x = np.clip(np.where(valid, data, 0),0,1)
    rgb = np.stack([np.interp(x, np.linspace(0,1,5), stops[:,i])
                    for i in range(3)], axis=-1).astype(np.uint8)
    rgb[~valid] = 255
    return rgb

with tabs[7]:
    st.header('Ensemble results | October 2026 baseline')
    st.caption('Saved results from the processed Landsat 8/9 mosaic. Viewing this tab does not load model weights, train models or require Colab.')
    st.warning('Dynamic World pseudo-label agreement is not independent ground-truth accuracy. Barren-land classification is unreliable. Predicted class areas are not verified land-cover totals.')
    result_dir = root/'ensemble_classification'
    metrics_file = root/'ensemble'/'ensemble_metrics.json'
    map_file = result_dir/'Ensemble_Classification.tif'
    preview_file = result_dir/'Ensemble_Classification_Preview.png'
    conf_file = result_dir/'Ensemble_Confidence.tif'
    area_file = result_dir/'Land_Cover_Statistics.csv'
    report = None
    area = None
    if metrics_file.is_file():
        try:
            report = json.loads(metrics_file.read_text(encoding='utf-8'))
            for split_name in ('validation','test'):
                for model_key in MODEL_NAMES:
                    row = report[split_name][model_key]
                    for k in ('accuracy','macro_f1','mean_iou'):
                        if not 0 <= float(row[k]) <= 1: raise ValueError('Metric outside 0–1')
                    if np.asarray(row['confusion_matrix']).shape != (5,5): raise ValueError('Expected 5 × 5 confusion matrix')
                    if len(row['class_f1']) != 5: raise ValueError('Expected five class F1 values')
            weights = report['weights']
            if any(float(weights[k]) <= 0 for k in ('rf','segformer','prithvi')) or not np.isclose(sum(float(weights[k]) for k in ('rf','segformer','prithvi')),1):
                raise ValueError('Invalid ensemble weights')
        except Exception as e:
            st.error(f'Cannot read ensemble metrics: {e}')
            report = None
    else:
        st.info(f'Metrics report not found: {metrics_file}')
    if area_file.is_file():
        try:
            area = pd.read_csv(area_file)
            required = ['Class_ID','Land_Cover','Pixel_Count','Area_km2','Percentage']
            if not set(required).issubset(area.columns): raise ValueError('Unexpected area CSV columns')
            area = area[required].sort_values('Class_ID')
            if list(area['Class_ID']) != [1,2,3,4,5]: raise ValueError('Expected class IDs 1–5')
        except Exception as e:
            st.error(f'Cannot read area statistics: {e}')
            area = None
    else:
        st.info(f'Area CSV not found: {area_file}')
    cols = st.columns(4)
    if report is not None:
        test = report['test']['ensemble']
        cols[0].metric('Test agreement', f"{test['accuracy']:.2%}")
        cols[1].metric('Test macro F1', f"{test['macro_f1']:.2%}")
        cols[2].metric('Test mean IoU', f"{test['mean_iou']:.2%}")
    if area is not None:
        cols[3].metric('Predicted area', f"{area['Area_km2'].sum():,.2f} km²")
        st.caption(f"Valid classified pixels: {int(area['Pixel_Count'].sum()):,}")
    if report is not None:
        st.subheader('Validation-selected ensemble weights')
        wc = st.columns(3)
        for col, key in zip(wc, ('rf','segformer','prithvi')):
            col.metric(MODEL_NAMES[key], f"{weights[key]:.0%}")
        st.caption('Selected on validation macro F1, not test performance. Selected model: '+MODEL_NAMES.get(report.get('selected_on_validation'),str(report.get('selected_on_validation'))))
    st.subheader('Full basin map')
    view = st.radio('Map layer', ['Land-cover classification','Prediction confidence'], horizontal=True, key='baseline_view')
    if view == 'Land-cover classification':
        if preview_file.is_file():
            st.image(str(preview_file), caption='Saved 30 m classification preview', use_container_width=True)
        else:
            st.info(f'Preview missing: {preview_file}')
    elif conf_file.is_file():
        try:
            st.image(confidence_preview(str(conf_file),conf_file.stat().st_mtime_ns), use_container_width=True)
            st.caption('Downsampled display; full resolution in the GeoTIFF. Purple = low score (0), yellow = high score (1), white = no data. Scores are not calibrated probabilities of correctness.')
        except Exception as e: st.error(str(e))
    else:
        st.info(f'Confidence raster missing: {conf_file}')
    if map_file.is_file() and conf_file.is_file():
        with st.expander('Inspect a pixel by raster row and column'):
            try:
                import rasterio
                from rasterio.windows import Window
                with rasterio.open(map_file) as src, rasterio.open(conf_file) as cs:
                    if (src.shape,src.crs,src.transform)!=(cs.shape,cs.crs,cs.transform): raise ValueError('Classification/confidence grid mismatch')
                    st.caption(f'{src.width} columns × {src.height} rows | {src.crs} | Pixel coordinates are zero-based.')
                    c1,c2=st.columns(2)
                    rr=int(c1.number_input('Raster row',min_value=0,max_value=src.height-1,value=src.height//2,step=1,key='baseline_row'))
                    cc=int(c2.number_input('Raster column',min_value=0,max_value=src.width-1,value=src.width//2,step=1,key='baseline_col'))
                    cid=int(src.read(1,window=Window(cc,rr,1,1))[0,0]); score=float(cs.read(1,window=Window(cc,rr,1,1))[0,0]); xx,yy=src.xy(rr,cc)
                    st.write(f'Coordinate: {xx:,.2f}, {yy:,.2f} ({src.crs})')
                    if 1 <= cid <= 5 and np.isfinite(score) and 0 <= score <= 1:
                        st.write(f'Predicted class: **{BASELINE_CLASSES[cid-1]}** | Confidence score: **{score:.3f}**')
                    else: st.write('No valid classification at this pixel.')
            except Exception as e: st.error(str(e))
    if area is not None:
        st.subheader('Land-cover area statistics')
        st.dataframe(area, hide_index=True, use_container_width=True)
        st.bar_chart(area.set_index('Land_Cover')['Area_km2'])
        st.caption('Areas are calculated from classified pixels, not independently verified area estimates.')
    if report is not None:
        st.subheader('Common evaluation: three individual models and ensemble')
        split = st.radio('Evaluation split', ['validation','test'], index=1, horizontal=True,key='baseline_split')
        rows = report[split]
        df = pd.DataFrame([{'Model':MODEL_NAMES[k], 'Agreement (%)':100*rows[k]['accuracy'],
                            'Macro F1 (%)':100*rows[k]['macro_f1'], 'Mean IoU (%)':100*rows[k]['mean_iou']}
                           for k in MODEL_NAMES]).set_index('Model')
        st.dataframe(df.round(2), use_container_width=True)
        st.bar_chart(df)
        chosen = st.selectbox('Model for class-wise evaluation',list(MODEL_NAMES),index=3,format_func=lambda k:MODEL_NAMES[k],key='baseline_chosen')
        cm = np.asarray(rows[chosen]['confusion_matrix'],dtype=np.int64)
        tp=cm.diagonal(); actual=cm.sum(1); predicted=cm.sum(0)
        ratio=lambda a,b: np.divide(a,b,out=np.zeros(5,dtype=float),where=b>0)
        detail=pd.DataFrame({'Class':BASELINE_CLASSES,'Reference pixels':actual,'Correct pixels':tp,
                             'Precision (%)':100*ratio(tp,predicted),'Recall (%)':100*ratio(tp,actual),
                             'F1 (%)':100*np.asarray(rows[chosen]['class_f1'])}).set_index('Class')
        st.dataframe(detail.round(2),use_container_width=True)
        st.caption('Confusion matrix — rows: reference class; columns: predicted class.')
        st.dataframe(pd.DataFrame(cm,index=BASELINE_CLASSES,columns=BASELINE_CLASSES),use_container_width=True)
        st.warning('Rare-class limitation: inspect barren-land recall and F1 before any scientific use. Independent reference validation and further rare-class improvement remain pending.')
    st.subheader('Download centre')
    st.caption('Original GeoTIFFs and reports are read from the selected V3 output folder. No files are overwritten.')
    if st.checkbox('Prepare files for download',key='baseline_downloads'):
        for p, mime in [(map_file,'image/tiff'),(conf_file,'image/tiff'),(preview_file,'image/png'),
                        (area_file,'text/csv'),(metrics_file,'application/json')]:
            if p.is_file():
                st.download_button('Download '+p.name,p.read_bytes(),file_name=p.name,mime=mime,key='baseline_dl_'+p.name)
            else: st.caption('Missing: '+p.name)
