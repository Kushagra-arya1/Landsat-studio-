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
folder=st.text_input('V2 output run folder',str(parent/'run_20261127_011113_610348') if (parent/'run_20261127_011113_610348'/'Merged_B2.tif').is_file() else str(runs[0]) if runs else str(parent)).strip().strip('"')
root=Path(st.text_input('V3 output parent',str(Path(__file__).resolve().parents[1]/'outputs')).strip().strip('"'))
root.mkdir(parents=True,exist_ok=True)
def target(prefix): return root/(prefix+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
def guard(fn):
    try: fn()
    except Exception as e: st.error(str(e)); st.caption('Do not use partially generated outputs from a failed run.')
tabs=st.tabs(['1 · Inspect','2 · Reference labels','3 · Dataset','4 · Random Forest','5 · Transformer','6 · Classify','7 · Compare / final test','8 · Ensemble dashboard','9 · Improved results'])
def saved_json(path):
    if not path.is_file():
        st.info(f'Not found: {path}'); return None
    try: return json.loads(path.read_text(encoding='utf-8'))
    except Exception as e: st.error(str(e)); return None

def saved_metrics(path, key):
    d=saved_json(path)
    if d:
        cols=st.columns(3)
        for col,k in zip(cols,('accuracy','macro_f1','mean_iou')):
            if k in d: col.metric(k.replace('_',' ').title(),f'{d[k]:.2%}')
        if d.get('history'): st.line_chart(pd.DataFrame(d['history']).set_index('epoch'))
        with st.expander('Saved metrics',expanded=False): st.json(d)
    return d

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


# Saved baseline map viewer: no neural model imports or inference.
MAP_NAMES = {'rf':'Random Forest','segformer':'SegFormer-B0','prithvi':'Prithvi-EO V2','ensemble':'Combined ensemble'}
MAP_CLASSES = ['Forest','Agriculture','Water','Built-up Area','Barren Land']
MAP_COLORS = ['#267542','#A2BF43','#3987DB','#CE6653','#C6A373']
def map_paths(key):
    if key == 'rf':
        d=root/'rf_baseline'; return d/'RF_baseline_classification.tif',None,d/'RF_classification_preview.png'
    if key == 'ensemble': d=root/'ensemble_classification'; name='Ensemble'
    else:
        name={'segformer':'SegFormer','prithvi':'Prithvi'}[key]; d=root/'individual_classification'/name
    return d/f'{name}_Classification.tif',d/f'{name}_Confidence.tif',d/f'{name}_Classification_Preview.png'

@st.cache_data(show_spinner=False,max_entries=8)
def raster_map(path,mtime):
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(path) as src:
        scale=min(1,1000/max(src.shape)); a=src.read(1,out_shape=(max(1,round(src.height*scale)),max(1,round(src.width*scale))),resampling=Resampling.nearest,masked=True).filled(0)
        if not np.isin(a,range(6)).all(): raise ValueError('Unexpected class IDs')
        counts=np.zeros(6,np.int64)
        for _,w in src.block_windows(1):
            b=src.read(1,window=w,masked=True).filled(0)
            if not np.isin(b,range(6)).all(): raise ValueError('Unexpected class IDs')
            counts+=np.bincount(b.ravel().astype(int),minlength=6)
        area=abs(src.transform.a*src.transform.e-src.transform.b*src.transform.d)/1e6 if src.crs and src.crs.is_projected and src.crs.linear_units=='metre' else None
    palette=np.array([[255,255,255]]+[list(bytes.fromhex(c[1:])) for c in MAP_COLORS],np.uint8)
    n=counts[1:]; total=n.sum()
    stats=pd.DataFrame({'Class':MAP_CLASSES,'Pixels':n,'Area_km2':n*area if area is not None else np.nan,'Percentage':100*n/max(1,total)})
    return palette[a.astype(int)],stats

def map_legend():
    st.markdown(' &nbsp; '.join(f'<span style="color:{c}">■</span> {n}' for c,n in zip(MAP_COLORS,MAP_CLASSES))+' &nbsp; □ No data',unsafe_allow_html=True)

def show_saved_map(key,tag):
    raster,conf,preview=map_paths(key)
    if not raster.is_file(): st.info(f'Map not found: {raster}'); return
    try:
        rgb,stats=raster_map(str(raster),raster.stat().st_mtime_ns)
        view=st.radio('Saved map layer',['Classification','Confidence'],horizontal=True,key=tag+'_layer') if conf and conf.is_file() else 'Classification'
        if view=='Classification':
            st.image(rgb,caption=MAP_NAMES[key]+' | October 2026 baseline',use_container_width=True); map_legend()
        else:
            st.image(confidence_preview(str(conf),conf.stat().st_mtime_ns),use_container_width=True)
            st.caption('Purple = low score, yellow = high score, white = no data. Not calibrated accuracy.')
        if not conf or not conf.is_file(): st.caption('Saved confidence raster unavailable for this model.')
        st.dataframe(stats.round(4),hide_index=True,use_container_width=True)
        if st.checkbox('Prepare saved map downloads',key=tag+'_downloads'):
            for f in (raster,conf,preview):
                if f and f.is_file(): st.download_button('Download '+f.name,f.read_bytes(),f.name,key=tag+f.name)
            st.download_button('Download area CSV',stats.to_csv(index=False),MAP_NAMES[key]+'_area.csv',key=tag+'_csv')
    except Exception as e: st.error(str(e))

@st.cache_data(show_spinner=False,max_entries=2)
def disagreement(paths,mtimes):
    import rasterio
    from contextlib import ExitStack
    from rasterio.enums import Resampling
    with ExitStack() as es:
        rs=[es.enter_context(rasterio.open(p)) for p in paths]; r=rs[0]
        if any((s.shape,s.crs,s.transform)!=(r.shape,r.crs,r.transform) for s in rs): raise ValueError('Map grids differ; comparison stopped.')
        counts=np.zeros(3,np.int64)
        pair=np.zeros((3,3),np.int64); total=0
        for _,w in r.block_windows(1):
            a=np.stack([s.read(1,window=w,masked=True).filled(0) for s in rs]); good=np.isin(a,[1,2,3,4,5]).all(0); x=a[:,good]; total+=x.shape[1]
            eq=(x[0]==x[1]).astype(int)+(x[0]==x[2]).astype(int)+(x[1]==x[2]).astype(int)
            counts+=np.array([(eq==3).sum(),(eq==1).sum(),(eq==0).sum()])
            for i in range(3):
                for j in range(3): pair[i,j]+=(x[i]==x[j]).sum()
        scale=min(1,1000/max(r.shape)); shape=(max(1,round(r.height*scale)),max(1,round(r.width*scale)))
        a=np.stack([s.read(1,out_shape=shape,resampling=Resampling.nearest,masked=True).filled(0) for s in rs]); good=np.isin(a,[1,2,3,4,5]).all(0)
        eq=(a[0]==a[1]).astype(int)+(a[0]==a[2]).astype(int)+(a[1]==a[2]).astype(int)
        image=np.full((*shape,3),255,np.uint8)
        for v,c in [(3,[38,117,66]),(1,[230,170,50]),(0,[195,65,65])]: image[good & (eq==v)]=c
    if not total: raise ValueError('No shared valid pixels')
    return image,counts,total,100*pair/total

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
    st.subheader('Saved Dynamic World reference data')
    st.caption('Candidate pseudo-labels, not independent ground truth. Original Dynamic World classes differ from the five target classes.')
    refdir=root/'reference'
    for filename in ('DW_reference_preview.png','DW_confidence_preview.png'):
        p=refdir/filename
        if p.is_file(): st.image(str(p),caption=filename,use_container_width=True)
    q=refdir/'reference_quality_report.csv'
    if q.is_file(): st.dataframe(pd.read_csv(q),use_container_width=True)
    st.divider()
    st.subheader('Independent reference preparation')
    st.markdown('Create independent reference polygons in QGIS using contemporaneous reference imagery. Use integer `class_id` values below. Do not label solely from NDVI thresholds or model outputs. Include all classes in west, middle and east geographic strips.')
    st.table(pd.DataFrame([{'ID':c,'Class':n} for c,n in CLASSES.items()]))
    vector=st.text_input('Reference polygon GeoPackage / shapefile path')
    if st.button('Rasterize reference polygons'):
        def action():
            p=target('labels')/'labels.tif'; label_raster(folder,vector.strip().strip('"'),p); st.session_state['labels']=str(p); st.success(str(p))
        guard(action)
with tabs[2]:
    st.subheader('Saved transformer baseline dataset')
    d=saved_json(root/'transformer_baseline_dataset'/'dataset.json')
    if d:
        st.dataframe(pd.DataFrame(d['counts']).rename(index=lambda c:CLASSES.get(int(c),str(c))),use_container_width=True)
        st.write('Patch counts:',d['tiles']); st.caption(str(d.get('split','')))
        st.warning('Rare barren-land labels limit performance. Existing dataset uses pseudo-labels; do not treat them as independent ground truth.')
    st.divider()
    st.subheader('Prepare a separate new dataset')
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
    st.subheader('Saved Random Forest baseline')
    p=root/'rf_baseline'
    st.write('Checkpoint:',str(p/'random_forest_baseline.joblib'))
    saved_metrics(p/'metrics.json','rf')
    show_saved_map('rf','rf_tab')
    st.caption('Original RF report uses sampled pixels; common evaluation is in tab 7.')
    st.divider()
    st.subheader('Optional legacy normalized-input RF training')
    rfds=st.text_input('Dataset for Random Forest',st.session_state.get('dataset', str(root/'transformer_baseline_dataset') if (root/'transformer_baseline_dataset'/'dataset.json').is_file() else ''))
    if st.button('Train Random Forest'):
        def action():
            p=target('rf'); result=train_rf(rfds.strip().strip('"'),p); st.session_state['rf']=str(p/'random_forest.joblib'); st.json(result); st.success(str(p))
        guard(action)
with tabs[4]:
    st.subheader('Saved transformer models')
    for name,dirname in [('SegFormer-B0','segformer_baseline'),('Prithvi-EO V2','prithvi_baseline')]:
        with st.expander(name,expanded=True):
            st.write('Saved folder:',str(root/dirname))
            saved_metrics(root/dirname/'metrics.json',dirname)
            show_saved_map('segformer' if dirname=='segformer_baseline' else 'prithvi',dirname+'_map')
    st.divider()
    st.markdown('Open `Train_SegFormer_Colab.ipynb` in Google Colab, enable a GPU runtime, and follow its cells. Training runs in Colab, not this local app. Download the trained model ZIP and extract it on your laptop. Prithvi: use Train_Prithvi_Colab.ipynb in a separate GPU runtime; the baseline has completed GPU training. Saved baseline results are in tab 8.')
    mp=st.text_input('Extracted SegFormer model folder (contains config.json and model.safetensors)', str(root/'segformer_baseline'/'model') if (root/'segformer_baseline'/'model').is_dir() else '')
    metric=st.text_input('Optional Transformer metrics.json path')
    if st.button('View Transformer evaluation',disabled=not metric.strip()):
        def action():
            d=json.loads(Path(metric.strip().strip('"')).read_text()); st.json(d); st.dataframe(pd.DataFrame(d['confusion_matrix'],index=CLASSES.values(),columns=CLASSES.values()))
        guard(action)
with tabs[5]:
    st.subheader('Saved maps and new baseline inference')
    mode=st.radio('Model',['rf','segformer','prithvi','ensemble'],format_func=lambda k:{'rf':'Random Forest','segformer':'SegFormer-B0','prithvi':'Prithvi-EO V2','ensemble':'Combined ensemble'}[k])
    show_saved_map(mode,'classify_saved')
    st.warning('New inference uses the selected V2 folder. RF can run locally; neural models require their dependencies and may exceed the available RAM. Prefer a GPU environment for neural/ensemble inference.')
    device=st.selectbox('Inference device',['cpu','cuda']) if mode!='rf' else 'cpu'
    allowed=st.checkbox('I trust these local model checkpoints and want to run new inference')
    if st.button('Generate new classification map',type='primary',disabled=not allowed):
        def action():
            from baseline_inference import run
            p=target('baseline_'+mode); bar=st.progress(0.0)
            run(folder,p,root,mode,bar.progress,device); st.session_state['baseline_new_result']=str(p)
        guard(action)
    if 'baseline_new_result' in st.session_state:
        p=Path(st.session_state['baseline_new_result']); st.success(str(p)); st.image(str(p/'LULC.png'))
        st.dataframe(pd.read_csv(p/'area.csv')); st.json(json.loads((p/'run.json').read_text()))
        if st.checkbox('Prepare new map downloads'):
            for name in ('LULC.tif','Confidence.tif','LULC.png','area.csv','run.json'):
                st.download_button('Download '+name,(p/name).read_bytes(),name,key='new_'+name)
with tabs[6]:
    st.subheader('Saved common evaluation')
    d=saved_json(root/'ensemble'/'ensemble_metrics.json')
    if d:
        split=st.radio('Split',['validation','test'],horizontal=True,key='compare_split')
        rows=d[split]; frame=pd.DataFrame({k:{m:100*v[m] for m in ('accuracy','macro_f1','mean_iou')} for k,v in rows.items()}).T
        st.dataframe(frame.round(2)); st.bar_chart(frame)
        st.write('Selected on validation:',d['selected_on_validation']); st.write('Weights:',d['weights'])
        selected=st.selectbox('Confusion matrix',list(rows),key='compare_cm')
        st.dataframe(pd.DataFrame(rows[selected]['confusion_matrix'],index=CLASSES.values(),columns=CLASSES.values()))
        st.caption('Dynamic World pseudo-label agreement. Do not tune using the already opened test split. For a new independent test, use separate reference labels and a locked model.')
    with st.expander('Compare separate validation reports'):
        reports=st.text_area('Validation metrics.json paths, one per line')
        if st.button('Compare validation reports'):
            def action():
                from comparison import compare
                st.dataframe(pd.DataFrame(compare([p.strip().strip(chr(34)) for p in reports.splitlines() if p.strip()]))[['model','accuracy','macro_f1','mean_iou']])
            guard(action)

    with st.expander('Evaluate a separate locked model on a new test dataset (legacy workflow)'):
        legacy_mode=st.selectbox('Separate model type',['Random Forest (normalized input)','SegFormer-B0','Prithvi-EO 2.0'])
        legacy_path=st.text_input('Trusted separate checkpoint path')
        testds=st.text_input('New test dataset folder')
        locked=st.checkbox('Model is locked; no tuning on this test set')
        if st.button('Evaluate separate model',disabled=not locked):
            def action():
                from comparison import evaluate
                if legacy_mode.startswith('Random Forest'):
                    import joblib
                    m=joblib.load(legacy_path)
                    if isinstance(m,dict): raise ValueError('Raw-reflectance baseline RF must not use this normalized-input evaluator.')
                    fn=lambda a:m.predict(a.transpose(1,2,0).reshape(-1,6)).reshape(a.shape[1:])
                elif legacy_mode=='SegFormer-B0':
                    from transformer import load_predictor
                    fn=load_predictor(legacy_path)
                else:
                    from prithvi import load_predictor
                    fn=load_predictor(legacy_path)
                result=evaluate(testds,fn,'test',legacy_mode); p=target('final_test'); p.mkdir(); (p/'metrics.json').write_text(json.dumps(result,indent=2)); st.json(result)
            guard(action)

# Read-only dashboard for the completed Dynamic World baseline.
BASELINE_CLASSES = ['Forest', 'Agriculture', 'Water', 'Built-up Area', 'Barren Land']
BASELINE_COLORS = ['#267542', '#A2BF43', '#3987DB', '#CE6653', '#C6A373']
MODEL_NAMES = {'rf': 'Random Forest', 'segformer': 'SegFormer-B0',
               'prithvi': 'Prithvi-EO V2', 'ensemble': 'Combined ensemble'}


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

    st.divider()
    st.header('Four-model map comparison')
    st.caption('Identical color palette and saved October 2026 rasters. Map agreement is not ground-truth accuracy.')
    if st.checkbox('Show all four maps and area comparison',key='four_maps'):
        series={}
        for keys in [('rf','segformer'),('prithvi','ensemble')]:
            for col,k in zip(st.columns(2),keys):
                with col:
                    st.subheader(MAP_NAMES[k]); p,_,_=map_paths(k)
                    if p.is_file():
                        try:
                            rgb,stats=raster_map(str(p),p.stat().st_mtime_ns); st.image(rgb,use_container_width=True); series[MAP_NAMES[k]]=stats.set_index('Class')['Area_km2']
                        except Exception as e: st.error(str(e))
                    else: st.info(f'Missing: {p}')
        map_legend()
        if series:
            st.subheader('Predicted class area (km²)'); frame=pd.DataFrame(series); st.dataframe(frame.round(3)); st.bar_chart(frame)
    if st.checkbox('Calculate individual model disagreement',key='map_disagreement'):
        try:
            paths=[map_paths(k)[0] for k in ('rf','segformer','prithvi')]
            rgb,n,total,pair=disagreement(tuple(map(str,paths)),tuple(p.stat().st_mtime_ns for p in paths))
            st.image(rgb,caption='Green: all agree; amber: two agree; red: all differ; white: outside shared valid pixels',use_container_width=True)
            st.dataframe(pd.DataFrame({'Agreement':['All three agree','Two agree','All differ'],'Pixels':n,'Percent':100*n/total}).round(3),hide_index=True)
            st.caption('Pairwise agreement (%) on shared valid pixels; ensemble excluded because it is derived from these models.')
            st.dataframe(pd.DataFrame(pair,index=['RF','SegFormer','Prithvi'],columns=['RF','SegFormer','Prithvi']).round(2))
        except Exception as e: st.error(str(e))


# Improved results: read-only, separate from original baseline.
with tabs[8]:
    st.header('Improved land-cover classification | October 2026')
    st.warning('All evaluation metrics measure agreement with pseudo-labels, not independently verified accuracy. Barren-land test recall remains 20%. Test labels were previously examined during development.')
    improved = root / 'improved_basin_classification'
    report_path = root / 'ensemble_improved' / 'ensemble_improved_metrics.json'
    if not report_path.is_file():
        report_path = improved / 'ensemble_improved_metrics.json'
    names = {'rf': ('Random_Forest','RF'), 'segformer': ('SegFormer','SegFormer'), 'prithvi': ('Prithvi','Prithvi'), 'ensemble': ('Ensemble','Ensemble')}
    def improved_paths(k):
        d, n = names[k]
        d = improved / d
        return (d / f'{n}_Improved_Classification.tif', d / f'{n}_Improved_{"Score" if k == "ensemble" else "Confidence"}.tif', d / f'{n}_Improved_Classification_Preview.png')
    if st.checkbox('Open improved results', value=True, key='imp_open'):
        try:
            rep = saved_json(report_path)
            if rep:
                test = rep['test']['ensemble']
                for col,k,label in zip(st.columns(4), ['accuracy','macro_f1','mean_iou','class_f1'], ['Test agreement','Macro F1','Mean IoU','Barren F1']):
                    col.metric(label, f"{(test[k][4] if k=='class_f1' else test[k]):.2%}")
                st.subheader('Frozen class-specific ensemble weights')
                w = np.asarray(rep['selected_weights'],dtype=float)
                if rep['model_order'] != ['rf','segformer','prithvi'] or w.shape != (3,5) or not np.all(w>0) or not np.allclose(w.sum(0),1):
                    raise ValueError('Invalid saved weight matrix')
                st.dataframe(pd.DataFrame(w*100,index=['Random Forest','SegFormer','Prithvi'],columns=MAP_CLASSES).round(2))
                st.caption('Weights in percent. Selected on validation only; frozen before improved test evaluation.')
                split = st.radio('Evaluation split',['validation','test'],index=1,horizontal=True,key='imp_split')
                rows = rep[split]
                frame = pd.DataFrame({MAP_NAMES[k]:{m:100*rows[k][m] for m in ['accuracy','macro_f1','mean_iou']} for k in names}).T
                st.subheader('Improved model comparison (%)')
                st.dataframe(frame.round(2)); st.bar_chart(frame)
                old = root/'ensemble'/'ensemble_metrics.json'
                if old.is_file():
                    baseline = json.loads(old.read_text(encoding='utf-8'))[split]['ensemble']
                    new = rows['ensemble']
                    cmp = pd.DataFrame({'Baseline':[100*baseline[m] for m in ['accuracy','macro_f1','mean_iou']]+[100*baseline['class_f1'][4]],'Improved':[100*new[m] for m in ['accuracy','macro_f1','mean_iou']]+[100*new['class_f1'][4]]},index=['Agreement','Macro F1','Mean IoU','Barren F1'])
                    st.subheader('Baseline versus improved ensemble (%)'); st.dataframe(cmp.round(2)); st.bar_chart(cmp)
                chosen = st.selectbox('Class-wise evaluation model',list(names),index=3,format_func=lambda k:MAP_NAMES[k],key='imp_eval')
                cm = np.asarray(rows[chosen]['confusion_matrix'],dtype=np.int64)
                tp=cm.diagonal(); actual=cm.sum(1); predicted=cm.sum(0)
                ratio=lambda a,b: np.divide(a,b,out=np.zeros(5,dtype=float),where=b>0)
                st.dataframe(pd.DataFrame({'Class':MAP_CLASSES,'Reference pixels':actual,'Correct pixels':tp,'Precision (%)':100*ratio(tp,predicted),'Recall (%)':100*ratio(tp,actual),'F1 (%)':100*np.asarray(rows[chosen]['class_f1'])}).round(2),hide_index=True)
                st.caption('Confusion matrix: rows reference; columns prediction.')
                st.dataframe(pd.DataFrame(cm,index=MAP_CLASSES,columns=MAP_CLASSES))
        except Exception as e: st.error(f'Improved evaluation: {e}')
        st.subheader('Saved classification maps')
        version = st.radio('Map version',['Improved','Baseline'],horizontal=True,key='imp_version')
        k = st.selectbox('Map model',list(names),index=3,format_func=lambda k:MAP_NAMES[k],key='imp_model')
        if version=='Baseline':
            show_saved_map(k,'imp_baseline')
        else:
            raster,score,preview = improved_paths(k)
            try:
                if not raster.is_file(): raise FileNotFoundError(raster)
                rgb,stats = raster_map(str(raster),raster.stat().st_mtime_ns)
                layer=st.radio('Map layer',['Classification','Ensemble score' if k=='ensemble' else 'Confidence'],horizontal=True,key='imp_layer')
                if layer=='Classification':
                    st.image(rgb,caption=MAP_NAMES[k]+' | improved',use_container_width=True); map_legend()
                elif score.is_file():
                    st.image(confidence_preview(str(score),score.stat().st_mtime_ns),use_container_width=True)
                    st.caption('Purple: low; yellow: high; white: no data. Scores are not calibrated probabilities of correctness.')
                else: st.info(f'Missing score raster: {score}')
                st.dataframe(stats.round(4),hide_index=True); st.bar_chart(stats.set_index('Class')['Area_km2'])
                if st.checkbox('Prepare selected map downloads',key='imp_dl'):
                    for f in (raster,score,preview,raster.parent/'Land_Cover_Statistics.csv',report_path):
                        if f.is_file(): st.download_button('Download '+f.name,f.read_bytes(),file_name=f.name,key='imp_dl_'+f.name)
            except Exception as e: st.error(str(e))
        csv_path=improved/'All_Models_Land_Cover_Statistics.csv'
        if csv_path.is_file():
            try:
                area=pd.read_csv(csv_path)
                st.subheader('All four improved models: predicted areas')
                st.dataframe(area,hide_index=True)
                st.bar_chart(area.pivot(index='Land_Cover',columns='Model',values='Area_km2'))
                st.download_button('Download combined area CSV',csv_path.read_bytes(),file_name=csv_path.name,key='imp_all_csv')
                st.caption('Predicted area, not independently verified area.')
            except Exception as e: st.error(str(e))
        if st.checkbox('Show four improved maps side by side',key='imp_four'):
            for keys in [('rf','segformer'),('prithvi','ensemble')]:
                for col,m in zip(st.columns(2),keys):
                    with col:
                        st.subheader(MAP_NAMES[m]); p,_,_=improved_paths(m)
                        if p.is_file():
                            try: st.image(raster_map(str(p),p.stat().st_mtime_ns)[0],use_container_width=True)
                            except Exception as e: st.error(str(e))
                        else: st.info(f'Missing: {p}')
            map_legend()
        if st.checkbox('Show improved model disagreement',key='imp_disagree'):
            try:
                ps=[improved_paths(m)[0] for m in ('rf','segformer','prithvi')]
                rgb,n,total,pair=disagreement(tuple(map(str,ps)),tuple(p.stat().st_mtime_ns for p in ps))
                st.image(rgb,caption='Green: all agree; amber: two agree; red: all differ; white: no shared data',use_container_width=True)
                st.dataframe(pd.DataFrame({'Agreement':['All three agree','Two agree','All differ'],'Pixels':n,'Percent':100*n/total}).round(3),hide_index=True)
                st.dataframe(pd.DataFrame(pair,index=['RF','SegFormer','Prithvi'],columns=['RF','SegFormer','Prithvi']).round(2))
                st.caption('Agreement between models does not establish accuracy.')
            except Exception as e: st.error(str(e))
