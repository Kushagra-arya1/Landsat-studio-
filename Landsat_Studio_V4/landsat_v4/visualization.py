"""Standalone offline Plotly terrain viewer using existing native-grid products."""
import argparse
from pathlib import Path
import json
import numpy as np
import rasterio
import plotly.graph_objects as go


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dem', required=True)
    p.add_argument('--slope', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--stride', type=int, default=4)
    args = p.parse_args()
    if args.stride < 1:
        raise ValueError('Stride must be positive')
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with rasterio.open(args.dem) as dem, rasterio.open(args.slope) as slope:
        if dem.crs != slope.crs or dem.shape != slope.shape or not dem.transform.almost_equals(slope.transform):
            raise ValueError('DEM and slope grids do not match')
        if not dem.crs.is_projected or dem.crs.linear_units != 'metre' or dem.transform.b or dem.transform.d:
            raise ValueError('Expected north-up projected metre grid')
        z = dem.read(1, masked=True).astype('float64').filled(np.nan)
        s = slope.read(1, masked=True).astype('float64').filled(np.nan)
        if not np.isfinite(z).any(): raise ValueError('No valid elevation')
        if not np.array_equal(np.isfinite(z), np.isfinite(s)):
            raise ValueError('Slope and DEM masks differ')
        stride = max(args.stride, int(np.ceil(np.sqrt(z.size / 150000))))
        rows = np.arange(0, dem.height, stride); cols = np.arange(0, dem.width, stride)
        x = dem.transform.c + (cols+.5)*dem.transform.a
        y = dem.transform.f + (rows+.5)*dem.transform.e
        # coordinates relative to grid origin in km, true elevations retained in hover
        x0, y0 = float(x.min()), float(y.min())
        x=(x-x0)/1000; y=(y-y0)/1000
        zz=z[::stride,::stride]; ss=s[::stride,::stride]
        zmin,zmax=float(np.nanmin(z)),float(np.nanmax(z))
        smax=float(np.nanmax(s))
        # Scene geometry uses km on all axes; assumed metres converted to km.
        surface = go.Surface(x=x,y=y,z=zz/1000,surfacecolor=zz,customdata=np.stack([zz,ss],axis=-1),colorscale='Earth',cmin=zmin,cmax=zmax,connectgaps=False,colorbar=dict(title='Elevation (source units)'),hovertemplate='Easting offset %{x:.2f} km<br>Northing offset %{y:.2f} km<br>Elevation %{customdata[0]:.1f} source units<br>Slope %{customdata[1]:.2f}°<extra></extra>')
        fig=go.Figure(surface)
        span=max(float(np.ptp(x)),float(np.ptp(y)),1e-9)
        ratio=lambda e: dict(x=float(np.ptp(x))/span,y=float(np.ptp(y))/span,z=max((zmax-zmin)/1000/span*e,1e-6))
        fig.update_layout(title='Landsat Studio V4 | Interactive basin terrain',template='plotly_white',margin=dict(l=0,r=0,b=25,t=125),height=760,scene=dict(xaxis_title='Easting offset (km)',yaxis_title='Northing offset (km)',zaxis_title='Elevation (km, assumed metres)',aspectmode='manual',aspectratio=ratio(20),camera=dict(eye=dict(x=1.45,y=1.45,z=.9))),updatemenus=[dict(x=0,y=1.12,buttons=[dict(label='Elevation',method='restyle',args=[{'surfacecolor':[zz],'colorscale':['Earth'],'cmin':[zmin],'cmax':[zmax],'colorbar.title.text':['Elevation (source units)']}]),dict(label='Slope',method='restyle',args=[{'surfacecolor':[ss],'colorscale':['Viridis'],'cmin':[0],'cmax':[max(smax,1e-6)],'colorbar.title.text':['Slope (degrees)']}])]),dict(x=.46,y=1.12,buttons=[dict(label=f'{e}x vertical scale',method='relayout',args=[{'scene.aspectratio':ratio(e)}]) for e in [1,10,20,50,100]],active=2)],annotations=[dict(text='Display sampled only | Vertical units assumed metres; datum unconfirmed | Default vertical scale 20x',xref='paper',yref='paper',x=.5,y=-.035,showarrow=False,font=dict(size=11))])
        report=dict(crs=str(dem.crs),native_resolution_m=list(dem.res),native_shape=list(dem.shape),native_valid_pixels=int(np.isfinite(z).sum()),display_stride=stride,display_shape=list(zz.shape),display_valid_points=int(np.isfinite(zz).sum()),display_spacing_m=[float(v*stride) for v in dem.res],easting_origin_m=x0,northing_origin_m=y0,vertical_units_status='assumed metres',vertical_datum='unconfirmed',default_vertical_exaggeration=20,source_rasters_unchanged=True)
    fig.write_html(str(out/'Basin_3D_Terrain.html'),include_plotlyjs=True,full_html=True,config={'responsive':True,'displaylogo':False})
    (out/'Visualization_Report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2)); print('Saved:',out.resolve())

if __name__=='__main__': main()
