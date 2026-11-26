"""Depth-zone event responses, B1 baseline; no refitting or input modification.
Run after mounting Google Drive. Paired descriptive contrasts and cluster bootstrap
of median paired differences; no cell-level independence assumption.
"""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import xarray as xr
from itertools import combinations

ROOT=Path('/content/gdrive/MyDrive/Phuket_Similan_Data')
REV=Path('/content/gdrive/MyDrive/HAZADV_Revision')
F=ROOT/'Analysis_Data/ode_forcing_observations_2003_2025.nc'
G=ROOT/'Harmonized_Data/phuket_similan_common_grid.nc'
E=ROOT/'Results/Tables/Step_8B_Event_Level_Analysis_Dataset.csv'
C=REV/'Results/Tables/Step_4_2_Event_Clusters.csv'
OUT=REV/'Results/Tables'; DOC=REV/'Documentation'
V=['chlorophyll_retention_ratio','cumulative_deficit_baseline_relative_days','signed_cumulative_response_baseline_relative_days','response_lag_days']
Z=['Shallow (<=50 m)','Shelf (>50-200 m)','Deep (>200 m)']

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def run():
    paths=[F,G,E,C]; before={str(p):digest(p) for p in paths}; checks=[]
    def check(name,ok):
        if not bool(ok): raise ValueError('Validation failed: '+name)
        checks.append(name)
    p=pd.read_csv(E,parse_dates=['start_date','end_date','peak_date','response_window_end'])
    p=p[p.coverage_threshold_pct.eq(50)].sort_values('start_date').reset_index(drop=True)
    check('87 events, 70 eligible',len(p)==87 and p.corridor_event_id.is_unique and p.indicator_eligible.sum()==70)
    c=pd.read_csv(C)
    p=p.merge(c[['corridor_event_id','gap_cluster_60']],on='corridor_event_id',validate='one_to_one')
    check('cluster merge',len(p)==87 and p.gap_cluster_60.notna().all() and p.loc[p.indicator_eligible,'gap_cluster_60'].nunique()==24)
    with xr.open_dataset(F) as d, xr.open_dataset(G) as g:
        check('grid coordinates',np.array_equal(d.lat.values,g.lat.values) and np.array_equal(d.lon.values,g.lon.values))
        depth=g.mean_water_depth.transpose('lat','lon').values.astype(float)
        mask=d.ecological_analysis_mask.transpose('lat','lon').values.astype(bool)
        area=d.ocean_area.transpose('lat','lon').values.astype(float)
        x=d.observed_log_chlorophyll_anomaly.transpose('composite_time','lat','lon').values.astype(float)
        w=d.observation_weight.transpose('composite_time','lat','lon').values.astype(float)
        cov=d.corridor_observed_area_fraction.values.astype(float)
        t=pd.DatetimeIndex(d.composite_time.values).normalize()
        s=pd.DatetimeIndex(d.composite_start.values).normalize(); e=pd.DatetimeIndex(d.composite_end.values).normalize()
    check('1058 composites',len(t)==1058 and t.is_unique and t.is_monotonic_increasing and (s<=e).all())
    check('valid depth and area',np.isfinite(depth[mask]).all() and (depth[mask]>0).all() and np.isfinite(area[mask]).all() and (area[mask]>0).all())
    zones=[mask&(depth<=50),mask&(depth>50)&(depth<=200),mask&(depth>200)]
    check('existing depth counts', [int(z.sum()) for z in zones]==[66,150,32])
    r=np.exp(x); sw=w*area[None,:,:]
    valid=np.isfinite(r)&np.isfinite(sw)&(sw>0)&mask[None,:,:]
    def aggregate(z):
        v=valid&z[None,:,:]
        den=np.where(v,sw,0).sum(axis=(1,2)); num=np.where(v,r*sw,0).sum(axis=(1,2))
        ratio=np.divide(num,den,out=np.full(len(t),np.nan),where=den>0)
        coverage=np.where(v,area[None,:,:],0).sum(axis=(1,2))/area[z].sum()
        return ratio,coverage
    def indicators(row,ratio,coverage,q):
        ix=np.flatnonzero(q&(e>=row.start_date)&(s<=row.response_window_end))
        active=np.flatnonzero(q&(e>=row.start_date)&(s<=row.end_date))
        eligible=len(active)>=1 and len(ix)>=2
        vals=[np.nan]*4
        if eligible:
            rr=ratio[ix]; days=np.array([(min(e[k],row.response_window_end)-max(s[k],row.start_date)).days+1 for k in ix])
            vals=[min(1.,rr.min()),np.sum(np.maximum(0,1-rr)*days),np.sum((rr-1)*days),(t[ix[np.argmax(abs(rr-1))]]-row.peak_date).days]
        return dict(eligible=eligible,usable_event_composites=len(active),usable_window_composites=len(ix),**dict(zip(V,vals)))
    cr,cc=aggregate(mask)
    # Original corridor uses archived area coverage, not a reconstructed threshold.
    for row in p.itertuples():
        a=indicators(row,cr,cov,np.isfinite(cr)&(cov>=.5))
        check(f'corridor membership {row.corridor_event_id}',a['eligible']==row.indicator_eligible and a['usable_event_composites']==row.usable_event_composites and a['usable_window_composites']==row.usable_window_composites)
        if a['eligible']:
            check(f'corridor indicators {row.corridor_event_id}',np.allclose([a[v] for v in V],[getattr(row,v) for v in V],atol=1e-6,rtol=1e-6))
    records=[]; series=[]; contrasts=[]; pairs=[]; sign=[]
    for name,z in zip(Z,zones):
        rr,cv=aggregate(z)
        check('coverage bounds '+name,np.all((cv>=0)&(cv<=1+1e-12)))
        for k in range(len(t)):
            series.append(dict(zone=name,composite_date=t[k],ratio=rr[k],area_coverage=cv[k]))
        for threshold in [.25,.5,.75]:
            for row in p.itertuples():
                a=indicators(row,rr,cv,np.isfinite(rr)&(cv>=threshold))
                records.append(dict(zone=name,threshold_pct=int(threshold*100),corridor_event_id=row.corridor_event_id,gap_cluster_60=row.gap_cluster_60,corridor_eligible=row.indicator_eligible,**a))
    d=pd.DataFrame(records); check('783 zone event threshold rows',len(d)==783 and not d.duplicated(['zone','threshold_pct','corridor_event_id']).any())
    summary=d.groupby(['threshold_pct','zone']).agg(n_eligible=('eligible','sum'),n_corridor_eligible=('corridor_eligible','sum')).reset_index()
    for threshold in [25,50,75]:
        sub=d[(d.threshold_pct==threshold)&d.eligible&d.corridor_eligible]
        for a,b in combinations(Z,2):
            m=sub[sub.zone==a].merge(sub[sub.zone==b],on=['corridor_event_id','gap_cluster_60'],suffixes=('_a','_b'),validate='one_to_one')
            groups=m.gap_cluster_60.unique(); rng=np.random.default_rng(452026+threshold+Z.index(a)*10+Z.index(b))
            # Resample whole original temporal clusters among paired events; variable sample sizes.
            indices=[np.flatnonzero(m.gap_cluster_60.to_numpy()==g) for g in groups]
            draws=[np.concatenate([indices[j] for j in rng.integers(len(groups),size=len(groups))]) for _ in range(9999)] if len(groups)>=2 else []
            for v in V:
                diff=m[v+'_b'].to_numpy()-m[v+'_a'].to_numpy()
                boot=np.array([np.median(diff[ix]) for ix in draws])
                lo,hi=np.quantile(boot,[.025,.975]) if len(boot) else (np.nan,np.nan)
                contrasts.append(dict(threshold_pct=threshold,zone_a=a,zone_b=b,indicator=v,n_pairs=len(m),n_clusters=len(groups),median_a=m[v+'_a'].median(),median_b=m[v+'_b'].median(),median_difference_b_minus_a=np.median(diff) if len(diff) else np.nan,lower_95=lo,upper_95=hi,n_positive=int((diff>0).sum()),n_negative=int((diff<0).sum()),n_zero=int((diff==0).sum())))
                for j,row in enumerate(m.itertuples()): pairs.append(dict(threshold_pct=threshold,zone_a=a,zone_b=b,corridor_event_id=row.corridor_event_id,gap_cluster_60=row.gap_cluster_60,indicator=v,difference_b_minus_a=diff[j]))
            v=V[2]; av=m[v+'_a']; bv=m[v+'_b']; opposite=(av*bv<0)
            sign.append(dict(threshold_pct=threshold,zone_a=a,zone_b=b,n_pairs=len(m),opposite_signed_responses=int(opposite.sum()),a_positive_b_negative=int(((av>0)&(bv<0)).sum()),a_negative_b_positive=int(((av<0)&(bv>0)).sum())))
    contrasts=pd.DataFrame(contrasts); sign=pd.DataFrame(sign)
    check('36 paired contrasts',len(contrasts)==36)
    check('original inputs unchanged',before=={str(p):digest(p) for p in paths})
    OUT.mkdir(parents=True,exist_ok=True); DOC.mkdir(parents=True,exist_ok=True)
    for name,frame in [('Zone_Event_Indicators',d),('Zone_Composite_Series',pd.DataFrame(series)),('Zone_Eligibility',summary),('Paired_Contrasts',contrasts),('Paired_Event_Differences',pd.DataFrame(pairs)),('Opposite_Signed_Responses',sign)]:
        frame.to_csv(OUT/f'Step_4_5B_{name}.csv',index=False)
    (DOC/'Step_4_5B_Validation.json').write_text(json.dumps(dict(checks=checks,input_sha256=before,bootstrap_replicates=9999,primary_threshold=50,contrast='zone b minus zone a; corridor-eligible paired events',coverage='area of valid cells / ecological zone area; retrieval fraction used in ratio weights',intervals='descriptive percentile cluster bootstrap; no significance tests'),indent=2))
    print('ZONE ELIGIBILITY\n',summary.to_string(index=False))
    print('\nPRIMARY PAIRED CONTRASTS\n',contrasts[contrasts.threshold_pct.eq(50)].to_string(index=False))
    print('\nOPPOSITE SIGNED RESPONSES\n',sign.to_string(index=False))
    print(f'\nVALIDATION: {len(checks)} passed; 0 failed. Original inputs unchanged.')
if __name__=='__main__': run()
