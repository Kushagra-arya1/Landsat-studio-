import argparse, json, csv, math
from pathlib import Path
import numpy as np
import rasterio

OFFSETS = {1:(-1,1),2:(0,1),4:(1,1),8:(1,0),16:(1,-1),32:(0,-1),64:(-1,-1),128:(-1,0)}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--hydrology',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    a=parser.parse_args()
    arrays=[]; grid=None
    for name in ['D8_Pointer_Basin','Streams_Basin','Strahler_Order_Basin']:
        with rasterio.open(a.hydrology/(name+'.tif')) as src:
            g=(src.crs,src.transform,src.shape)
            if grid is not None and g!=grid: raise ValueError('Raster grids differ')
            grid=g
            arrays.append(src.read(1,masked=True).astype('float64').filled(np.nan))
    crs,t,shape=grid
    if not crs.is_projected or crs.linear_units!='metre': raise ValueError('Metre-based projected CRS required')
    p,s,o=arrays; basin=np.isfinite(s); stream=s==1
    if not np.array_equal(basin,np.isfinite(p)) or not np.array_equal(stream,np.isfinite(o)): raise ValueError('Unexpected masks')
    if not np.isin(s[basin],[0,1]).all() or not np.isin(p[basin],list(OFFSETS)+[0]).all() or not np.isin(o[stream],range(1,8)).all(): raise ValueError('Unexpected raster values')
    h,w=shape; r,c=np.where(stream); n=len(r)
    ids=np.full(shape,-1,dtype=np.int32); ids[r,c]=np.arange(n)
    downstream=np.full(n,-1,dtype=np.int32); length=np.zeros(n); exits=0; nonstream=0; sinks=0
    for code,(dr,dc) in OFFSETS.items():
        ix=np.flatnonzero(p[r,c]==code); rr=r[ix]+dr; cc=c[ix]+dc
        inside=(rr>=0)&(rr<h)&(cc>=0)&(cc<w)
        exits+=int((~inside).sum()); ix=ix[inside]; rr=rr[inside]; cc=cc[inside]
        exits+=int((~basin[rr,cc]).sum()); nonstream+=int((basin[rr,cc]&~stream[rr,cc]).sum())
        good=stream[rr,cc]; ix=ix[good]; rr=rr[good]; cc=cc[good]
        downstream[ix]=ids[rr,cc]; length[ix]=math.hypot(t.a*dc+t.b*dr,t.d*dc+t.e*dr)/1000
    sinks=int((p[r,c]==0).sum())
    edges=downstream>=0; indeg=np.bincount(downstream[edges],minlength=n)
    # Maximal directed paths between heads, junctions and terminal cells.
    visited=np.zeros(n,bool); segments=[]
    for start in np.flatnonzero((indeg!=1)&edges):
        cur=int(start); total=0.; count=0
        while edges[cur]:
            if visited[cur]: raise ValueError('Repeated link or cycle')
            visited[cur]=True; total+=length[cur]; count+=1; cur=int(downstream[cur])
            if indeg[cur]!=1: break
        segments.append((int(start),cur,count,total))
    if not np.array_equal(visited,edges): raise ValueError('Unvisited links (possible cycle)')
    order=o[r,c].astype(int); area=basin.sum()*abs(t.a*t.e-t.b*t.d)/1e6
    rows=[]
    for k in sorted(set(order)):
        m=order==k; rows.append({'order':int(k),'stream_pixels':int(m.sum()),'internal_links':int((m&edges).sum()),'length_km':float(length[m].sum())})
    total=float(length.sum()); report={'crs':str(crs),'basin_pixels':int(basin.sum()),'basin_area_km2':float(area),'stream_pixels':n,'internal_links':int(edges.sum()),'internal_channel_length_km':total,'drainage_density_km_per_km2':float(total/area),'segments_between_junctions_heads_and_terminals':len(segments),'isolated_stream_pixels':int(((indeg==0)&~edges).sum()),'outgoing_boundary_links_excluded':exits,'internal_nonstream_downstream_links':nonstream,'zero_pointer_stream_pixels':sinks,'order_statistics':rows,'limitations':'Lengths connect centres of stream cells inside the rasterized basin only; boundary-crossing links excluded. Order assigned from upstream cell. Potential D8 drainage at exploratory 1 km2 threshold; upstream truncation remains unresolved. Not observed river length.'}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'Drainage_Statistics_Report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (a.out/'Drainage_Order_Statistics.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with (a.out/'Drainage_Segments.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['segment_id','start_row','start_col','end_row','end_col','links','length_km'])
        for i,(u,v,k,l) in enumerate(segments,1): writer.writerow([i,r[u],c[u],r[v],c[v],k,l])
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
