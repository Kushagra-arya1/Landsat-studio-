from pathlib import Path
import json
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent.parent
st.set_page_config(page_title='Landsat Studio V4', page_icon='ðŸŒ', layout='wide')
st.title('Landsat Studio V4 | Terrain & Hydrology')
st.caption('Native DEM analysis Â· Potential drainage Â· V3 land-cover integration')
OUT = Path(st.sidebar.text_input('V4 output directory', str(ROOT / 'outputs'))).expanduser()
sections = ['Overview','DEM & Elevation','Terrain Analysis','Hydrology','Drainage Statistics','Interactive 3D Terrain','Elevation Profile','V3 + V4 Integration','Reports & Downloads']
page = st.sidebar.radio('Navigation', sections)
st.sidebar.caption('Native DEM: UTM 43N Â· Landsat: UTM 44N')
st.warning('Experimental results: vertical units assumed metres; vertical datum unconfirmed. Upstream drainage truncation remains unresolved. V3 classes are predictions, not independently validated ground truth.')

@st.cache_data
def load_json(path, modified):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))
@st.cache_data
def load_csv(path, modified):
    return pd.read_csv(path)
def report(rel):
    p = OUT / rel
    if not p.is_file():
        st.info(f'Missing report: {rel}')
        return {}
    try: return load_json(str(p), p.stat().st_mtime_ns)
    except (ValueError, OSError) as e:
        st.error(f'Cannot read {rel}: {e}'); return {}
def table(rel):
    p = OUT / rel
    if not p.is_file():
        st.info(f'Missing table: {rel}'); return None
    try:
        df = load_csv(str(p), p.stat().st_mtime_ns)
        st.dataframe(df, width="stretch", hide_index=True)
        return df
    except Exception as e: st.error(f'Cannot read {rel}: {e}'); return None

def image(rel, caption=None):
    p = OUT / rel
    if not p.exists():
        for ext in ['.webp','.jpg','.png']:
            if p.with_suffix(ext).is_file(): p=p.with_suffix(ext); break
    if p.is_file(): st.image(str(p), caption=caption, width="stretch")
    else: st.info(f'Missing preview: {rel}')
def metrics(items):
    for col,(label,value) in zip(st.columns(len(items)),items): col.metric(label,value)
def fmt(v, digits=2):
    return f'{v:,.{digits}f}' if isinstance(v,(int,float)) else 'Unavailable'
def details(d):
    if d:
        with st.expander('Processing metadata'): st.json(d)

if page == 'Overview':
    d=report('dem/DEM_Preprocessing_Report.json').get('outputs',{}).get('DEM_Basin_Native',{})
    t=report('terrain/Terrain_Report.json'); h=report('hydrology/Hydrology_Report.json'); s=report('statistics/Drainage_Statistics_Report.json'); i=report('integration/Integration_Report.json')
    metrics([('Native basin area (kmÂ²)',fmt(d.get('raster_area_km2'))),('Mean slope (Â°)',fmt(t.get('slope_mean'))),('Drainage length (km)',fmt(s.get('internal_channel_length_km')))])
    n=i.get('classification_pixels',0); m=i.get('coverage',{}).get('elevation',0)
    metrics([('Native DEM cells',fmt(d.get('valid_pixels'),0)),('Aligned coverage',f'{100*m/n:.4f}%' if n else 'Unavailable'),('Potential stream cells',fmt(h.get('stream_basin_pixels'),0))])
    image('dem/DEM_Basin_Preview.png','Native basin elevation')
    st.markdown('**Workflow:** DEM inspection â†’ native clipping â†’ terrain derivatives â†’ full-DEM hydrology â†’ drainage statistics â†’ 3D and profiles â†’ land-cover integration.')
elif page == 'DEM & Elevation':
    d=report('dem/DEM_Preprocessing_Report.json'); b=d.get('outputs',{}).get('DEM_Basin_Native',{})
    metrics([(k,fmt(b.get(v))) for k,v in [('Minimum','minimum'),('Maximum','maximum'),('Mean','mean'),('Median','median')]])
    st.caption('Elevation in source units; provisionally metres.')
    choice=st.radio('Elevation view',['Basin','Original'],horizontal=True)
    image('dem/DEM_Basin_Preview.png' if choice=='Basin' else 'dem/DEM_Original_Preview.png')
    details(d); details(report('dem/DEM_Inspection_Report.json'))
elif page == 'Terrain Analysis':
    t=report('terrain/Terrain_Report.json')
    metrics([(k,fmt(t.get(v))) for k,v in [('Minimum slope (Â°)','slope_min'),('Maximum slope (Â°)','slope_max'),('Mean slope (Â°)','slope_mean')]])
    choice=st.selectbox('Terrain map',['Slope_Degrees','Aspect_Degrees','Hillshade','Slope_Classes'])
    image(f'terrain/{choice}_Preview.png')
    df=table('terrain/Slope_Statistics.csv')
    classes=pd.DataFrame(t.get('slope_classes',[]))
    if {'slope_degrees','percentage'}.issubset(classes.columns): st.bar_chart(classes.set_index('slope_degrees')['percentage'])
    st.caption('Aspect clockwise from grid north; flat cells excluded. Horn 3 Ã— 3 at native resolution.'); details(t)
elif page == 'Hydrology':
    h=report('hydrology/Hydrology_Report.json')
    metrics([('Stream cells',fmt(h.get('stream_basin_pixels'),0)),('Max contributing area (kmÂ²)',fmt(h.get('maximum_contributing_area_km2'))),('Edge-connected cells',fmt(h.get('edge_connected_basin_pixels'),0))])
    st.warning('Potential topographic channels, not observed rivers or flood-risk estimates. Main drainage path may receive truncated upstream contributions.')
    choice=st.selectbox('Hydrology map',['Filled_DEM_Basin','D8_Pointer_Basin','Flow_Accumulation_Basin','Streams_Basin','Strahler_Order_Basin','Potential_Upstream_Truncation'])
    image(f'hydrology/{choice}_Preview.png'); details(h)
elif page == 'Drainage Statistics':
    d=report('statistics/Drainage_Statistics_Report.json')
    metrics([('Internal channel length (km)',fmt(d.get('internal_channel_length_km'))),('Density (km/kmÂ²)',fmt(d.get('drainage_density_km_per_km2'),4)),('Segments',fmt(d.get('segments_between_junctions_heads_and_terminals'),0))])
    df=table('statistics/Drainage_Order_Statistics.csv')
    if df is not None and {'order','length_km'}.issubset(df.columns): st.bar_chart(df.set_index('order')['length_km'])
    with st.expander('Drainage segments'): table('statistics/Drainage_Segments.csv')
    st.caption('Centre-to-centre D8 links inside the basin only; boundary links excluded. Experimental 1 kmÂ² threshold.'); details(d)
elif page == 'Interactive 3D Terrain':
    p=OUT/'visualizations/Basin_3D_Terrain.html'
    st.caption('Display sampling and vertical exaggeration affect visualization only, not native data.')
    if p.is_file():
        if st.checkbox('Load interactive 3D model',value=False): components.html(p.read_text(encoding='utf-8'),height=800,scrolling=True)
        st.download_button('Download offline 3D model',p.read_bytes(),file_name=p.name,mime='text/html')
    else: st.info('Missing Basin_3D_Terrain.html')
    details(report('visualizations/Visualization_Report.json'))
elif page == 'Elevation Profile':
    image('visualizations/Elevation_Profile.png')
    d=report('visualizations/Elevation_Profile_Report.json'); details(d)
    df=table('visualizations/Elevation_Profile.csv')
    if df is not None and {'distance_km','elevation_source_units'}.issubset(df.columns): st.line_chart(df.set_index('distance_km')['elevation_source_units'])
    st.caption('Demonstration transect, not a surveyed river profile.')
elif page == 'V3 + V4 Integration':
    i=report('integration/Integration_Report.json'); n=i.get('classification_pixels',0); m=i.get('coverage',{}).get('elevation',0)
    metrics([('Classification pixels',fmt(n,0)),('Terrain matched',fmt(m,0)),('Coverage',f'{100*m/n:.4f}%' if n else 'Unavailable')])
    df=pd.DataFrame(i.get('class_statistics',[]))
    if not df.empty:
        cols=['land_cover','total_area_km2','elevation_mean','slope_mean_deg','slope_below_2_pct','within_500m_of_modelled_stream_pct']
        st.dataframe(df[[c for c in cols if c in df]],hide_index=True,width="stretch")
        measures={'Mean elevation (source units)':'elevation_mean','Mean slope (Â°)':'slope_mean_deg','Slope below 2Â° (%)':'slope_below_2_pct','Within 500 m of modelled streams (%)':'within_500m_of_modelled_stream_pct'}
        measure=st.selectbox('Compare land-cover classes',list(measures))
        if measures[measure] in df: st.bar_chart(df.set_index('land_cover')[measures[measure]])
    image('integration/Land_Cover_Slope_Comparison.png')
    choice=st.selectbox('Detailed distribution',['Land_Cover_Terrain_Statistics','Land_Cover_Slope_Distribution','Land_Cover_Elevation_Distribution','Land_Cover_Aspect_Distribution'])
    table(f'integration/{choice}.csv'); details(i)
    st.caption('Nearest native cell assignment to 30 m centres; no additional terrain detail or independent samples. Stream distance is approximate and restricted to modelled channels inside the basin.')
else:
    st.subheader('Download existing outputs')
    allowed={'.tif','.png','.webp','.csv','.json','.html'}
    files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.suffix.lower() in allowed) if OUT.is_dir() else []
    if files:
        p=st.selectbox('Select file',files,format_func=lambda p:str(p.relative_to(OUT)))
        st.caption(f'{p.stat().st_size/1024**2:.2f} MiB')
        if st.checkbox('Prepare selected download'):
            if p.stat().st_size <= 100*1024**2: st.download_button('Download',p.read_bytes(),file_name=p.name)
            else: st.info(f'Large file: copy directly from {p}')
    else: st.info('No output files found. Check output directory.')
    st.markdown('**Scientific limitations:** unconfirmed elevation units/datum; experimental drainage threshold; upstream truncation; V3 pseudo-label agreement is not independently verified accuracy; barren-land reliability is limited.')

