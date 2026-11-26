"""Revision Step 4.3: event-weighted Spearman correlations, cluster resampling.
Run after mounting Google Drive. Original files are read-only.
Bootstrap p-values use centered bootstrap deviations, not a permutation null.
They are approximate and assume independent, exchangeable clusters within scheme.
"""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

ROOT=Path('/content/gdrive/MyDrive/Phuket_Similan_Data/Results/Tables')
REV=Path('/content/gdrive/MyDrive/HAZADV_Revision')
OUTCOMES=['chlorophyll_retention_ratio','cumulative_deficit_baseline_relative_days','signed_cumulative_response_baseline_relative_days','response_lag_days']
PREDICTORS=['duration_days','maximum_intensity_degC','cumulative_intensity_degC_days','maximum_cell_mhw_area_coverage_pct','event_year','mean_standardized_wind_anomaly','cumulative_weak_wind_anomaly_days','cumulative_strong_wind_anomaly_days']
SCHEMES=['gap_cluster_60','gap_cluster_30','calendar_year','individual_event']
SEED=432026
B=9999

def corr(x):
    # Re-rank each resample, including ties from repeated clusters.
    r=rankdata(x,axis=0); r=r-r.mean(axis=0)
    norm=np.sqrt((r*r).sum(axis=0))
    with np.errstate(divide='ignore',invalid='ignore'):
        z=r/norm
    return (z[:,:4].T@z[:,4:]).ravel()

def run(root=ROOT,rev=REV,B=B):
    root,rev=Path(root),Path(rev)
    out=rev/'Results/Tables'; doc=rev/'Documentation'
    paths=[root/'Step_8B_Event_Level_Analysis_Dataset.csv',root/'Table_6_Resilience_Indicator_Associations.csv',out/'Step_4_2_Event_Clusters.csv',out/'Step_4_2_Adjacent_Pairs.csv']
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    before={str(p):digest(p) for p in paths}
    checks={}
    def check(k,v):
        checks[k]=bool(v)
        if not v: raise ValueError('Validation failed: '+k)
    d=pd.read_csv(paths[0]); old=pd.read_csv(paths[1]); cl=pd.read_csv(paths[2]); pairs=pd.read_csv(paths[3])
    p=d[d.coverage_threshold_pct.eq(50)].sort_values('start_date').copy()
    check('87 primary events',len(p)==87 and p.corridor_event_id.is_unique)
    check('cluster assignments unique',len(cl)==87 and cl.corridor_event_id.is_unique)
    # Use archived Step 4.2 assignments, verify independently from full catalogue.
    p['start_date']=pd.to_datetime(p.start_date); p['end_date']=pd.to_datetime(p.end_date)
    gap=(p.start_date-p.end_date.shift()).dt.days-1
    for g in (30,60):
        col=f'gap_cluster_{g}'; expected=(gap.isna()|gap.gt(g)).cumsum().to_numpy()
        actual=p.corridor_event_id.map(cl.set_index('corridor_event_id')[col]).to_numpy()
        check(col+' matches full catalogue',np.array_equal(expected,actual)); p[col]=actual
    p['calendar_year']=p.start_date.dt.year
    check('calendar year matches archive',np.array_equal(p.calendar_year,p.corridor_event_id.map(cl.set_index('corridor_event_id').calendar_year)))
    check('boolean eligibility',pd.api.types.is_bool_dtype(p.indicator_eligible))
    e=p[p.indicator_eligible].copy().reset_index(drop=True); e['individual_event']=e.corridor_event_id
    check('70 eligible events',len(e)==70)
    x=e[OUTCOMES+PREDICTORS].to_numpy(float); check('complete finite data',np.isfinite(x).all())
    shared=pairs[(pairs.sequence=='eligible_sequence') & (pairs.shared_composites>0)]
    check('38 shared pairs',len(shared)==38)
    lookup=e.set_index('corridor_event_id').gap_cluster_60
    check('all shared pairs within primary clusters',(shared.event_i.map(lookup)==shared.event_j.map(lookup)).all())
    keys=[(a,b) for a in OUTCOMES for b in PREDICTORS]
    check('32 archived unique tests',len(old)==32 and not old.duplicated(['outcome','predictor']).any())
    old=old.set_index(['outcome','predictor']).loc[keys].reset_index()
    theta=corr(x); check('archived coefficients reproduced',np.allclose(theta,old.spearman_rho,atol=1e-12,rtol=0))
    rows=[]; influence=[]; diagnostics=[]
    for sidx,scheme in enumerate(SCHEMES):
        groups=[np.flatnonzero(e[scheme].to_numpy()==k) for k in sorted(e[scheme].unique())]
        K=len(groups); check(scheme+' cluster count',K==[24,36,20,70][sidx])
        rng=np.random.default_rng(SEED+sidx); draws=np.empty((B,32)); sizes=np.empty(B,int)
        for b in range(B):
            idx=np.concatenate([groups[k] for k in rng.integers(0,K,size=K)])
            sizes[b]=len(idx); draws[b]=corr(x[idx])
        valid=np.isfinite(draws).sum(axis=0); check(scheme+' >= 99% valid',np.all(valid>=.99*B))
        # Percentile intervals; two-sided centered bootstrap test of rho=0.
        # Plus-one correction avoids zero Monte Carlo p-values.
        pvals=[]; bounds=[]
        for j in range(32):
            v=draws[np.isfinite(draws[:,j]),j]
            bounds.append(np.quantile(v,[.025,.975]))
            pvals.append((1+np.count_nonzero(np.abs(v-theta[j])>=abs(theta[j])))/(len(v)+1))
        q=multipletests(pvals,method='fdr_bh')[1]
        for j,(a,b) in enumerate(keys):
            rows.append(dict(scheme=scheme,outcome=a,predictor=b,n_events=len(e),n_clusters=K,spearman_rho=theta[j],lower_95=bounds[j][0],upper_95=bounds[j][1],bootstrap_p_centered=pvals[j],p_fdr=q[j],valid_replicates=int(valid[j]),original_iid_lower_95=old.bootstrap_lower_95.iloc[j],original_iid_upper_95=old.bootstrap_upper_95.iloc[j],original_asymptotic_p=old.spearman_p_value.iloc[j],original_fdr=old.spearman_p_fdr.iloc[j]))
        diagnostics.append(dict(scheme=scheme,n_clusters=K,max_cluster_size=max(map(len,groups)),min_resample_n=int(sizes.min()),median_resample_n=float(np.median(sizes)),max_resample_n=int(sizes.max()),min_valid=int(valid.min()),seed=SEED+sidx))
        if sidx==0:
            for k,idx in zip(sorted(e[scheme].unique()),groups):
                t=corr(np.delete(x,idx,axis=0))
                for j,(a,b) in enumerate(keys):
                    influence.append(dict(cluster=int(k),removed_events=len(idx),outcome=a,predictor=b,full_rho=theta[j],deleted_rho=t[j],change=t[j]-theta[j]))
        print(f'{scheme}: {K} clusters; {valid.min()} valid replicates minimum; FDR < .05: {(q<.05).sum()}')
    res=pd.DataFrame(rows); inf=pd.DataFrame(influence); diag=pd.DataFrame(diagnostics)
    check('128 association rows',len(res)==128); check('768 deletion rows',len(inf)==768 and np.isfinite(inf.deleted_rho).all())
    check('input hashes unchanged',all(digest(Path(k))==v for k,v in before.items()))
    out.mkdir(parents=True,exist_ok=True); doc.mkdir(parents=True,exist_ok=True)
    res.to_csv(out/'Step_4_3_Cluster_Spearman_Associations.csv',index=False)
    inf.to_csv(out/'Step_4_3_Leave_One_Cluster_Out.csv',index=False)
    diag.to_csv(out/'Step_4_3_Bootstrap_Diagnostics.csv',index=False)
    (doc/'Step_4_3_Validation_Record.json').write_text(json.dumps(dict(checks=checks,input_sha256=before,replicates=B,seed=SEED,primary='gap_cluster_60',p_method='two-sided centered bootstrap deviation; plus-one correction',ci='percentile',fdr='BH separately within each 32-test scheme',limitations='approximate inference; assumes exchangeable independent clusters; unequal cluster sizes; no guarantee of independence beyond 60 days; percentile CI and centered test need not agree exactly'),indent=2))
    print('\nPRIMARY RESULTS\n',res[res.scheme.eq(SCHEMES[0])][['outcome','predictor','spearman_rho','lower_95','upper_95','bootstrap_p_centered','p_fdr']].to_string(index=False))
    print('\nBOOTSTRAP DIAGNOSTICS\n',diag.to_string(index=False))
    print('\nLARGEST CLUSTER DELETION CHANGES\n',inf.assign(abs_change=inf.change.abs()).nlargest(10,'abs_change').to_string(index=False))
    print(f'\nVALIDATION: {sum(checks.values())} passed; 0 failed. Original inputs unchanged.')

if __name__=='__main__': run()
