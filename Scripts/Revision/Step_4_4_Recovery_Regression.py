"""Revised event-level logistic models. Inputs read-only; no satellite processing.
Primary: finite-sample corrected cluster sandwich, t(G-1) reference.
Sensitivity: 30-day, calendar-year, HC3 (as implemented by statsmodels).
Separation checked by linear programming; no penalized fallback silently applied.
"""
from pathlib import Path
import hashlib,json,warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t,norm
from scipy.optimize import linprog
from statsmodels.stats.multitest import multipletests
ROOT=Path('/content/gdrive/MyDrive/Phuket_Similan_Data/Results/Tables')
REV=Path('/content/gdrive/MyDrive/HAZADV_Revision')
PRED=['duration_days','maximum_intensity_degC','cumulative_intensity_degC_days','maximum_cell_mhw_area_coverage_pct']
WIND='mean_standardized_wind_anomaly'
SEASONS=['Northeast monsoon','Pre-monsoon transition','Southwest monsoon','Post-monsoon transition']
SCHEMES=['gap_cluster_60','gap_cluster_30','calendar_year','HC3']

def separation(X,y):
    # A nonzero signed margin with all margins >=0 detects complete or quasi separation.
    A=(2*y-1)[:,None]*X
    r=linprog(-A.sum(axis=0),A_ub=-A,b_ub=np.zeros(len(y)),bounds=[(-1,1)]*X.shape[1],method='highs')
    if not r.success: raise RuntimeError('Separation LP failed: '+r.message)
    return -r.fun>1e-7

def fit(X,y):
    if np.linalg.matrix_rank(X)<X.shape[1]: raise ValueError('Rank deficient design')
    if len(np.unique(y))!=2: raise ValueError('Only one outcome class')
    if separation(X,y): raise ValueError('Complete or quasi separation')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        m=sm.GLM(y,X,family=sm.families.Binomial()).fit(maxiter=200,tol=1e-10)
    if not m.converged or not np.isfinite(m.params).all(): raise ValueError('Nonconverged or nonfinite fit')
    return m, '; '.join(str(v.message) for v in w)

def run(root=ROOT,rev=REV):
    root,rev=Path(root),Path(rev); out=rev/'Results/Tables'; doc=rev/'Documentation'
    paths=[root/'Step_8B_Event_Level_Analysis_Dataset.csv',root/'Table_7_Incomplete_Recovery_Logistic_Models.csv',out/'Step_2_3_Event_Recovery.csv',out/'Step_4_2_Event_Clusters.csv']
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    before={str(p):digest(p) for p in paths}; checks={}
    def check(k,v):
        checks[k]=bool(v)
        if not v: raise ValueError('Validation failed: '+k)
    d,old,r,c=[pd.read_csv(p) for p in paths]
    d=d[d.coverage_threshold_pct.eq(50)&d.indicator_eligible.eq(True)].copy()
    r=r[r.baseline.eq('B1')&r.coverage_pct.eq(50)&r.band_pct.eq(20)&r.eligible.eq(True)].copy()
    check('70 unique eligible events',len(d)==len(r)==70 and d.corridor_event_id.is_unique and r.event.is_unique)
    check('identical event IDs',set(d.corridor_event_id)==set(r.event))
    check('recovery flags valid',r.recovered.isin([True,False]).all())
    d=d.merge(r[['event','recovered','start_date','end_date','window_end']],left_on='corridor_event_id',right_on='event',validate='one_to_one',suffixes=('','_revised'))
    for a,b in [('start_date','start_date_revised'),('end_date','end_date_revised'),('response_window_end','window_end')]:
        check('matching '+a,pd.to_datetime(d[a]).eq(pd.to_datetime(d[b])).all())
    d=d.merge(c[['corridor_event_id']+SCHEMES[:3]],on='corridor_event_id',validate='one_to_one')
    check('70 merged rows',len(d)==70)
    d['y']=1-d.recovered.astype(int); y=d.y.to_numpy()
    check('42 unresolved 28 documented',y.sum()==42 and (y==0).sum()==28)
    check('original 38 unresolved',d.incomplete_recovery.sum()==38)
    check('four changed IDs',set(d.loc[d.y.ne(d.incomplete_recovery),'corridor_event_id'])=={35,75,101,109})
    check('season levels',set(d.season)==set(SEASONS))
    for s,n in zip(SCHEMES[:3],[24,36,20]): check(s+' count',d[s].nunique()==n and d[s].notna().all())
    check('finite predictors',np.isfinite(d[PRED+[WIND]].to_numpy()).all())
    z=(d[PRED+[WIND]]-d[PRED+[WIND]].mean())/d[PRED+[WIND]].std(ddof=1)
    # Reference Northeast; focal coefficient invariant to reference category.
    season=np.column_stack([d.season.eq(s).astype(float) for s in SEASONS[1:]])
    rows=[]; influence=[]; diagnostics=[]; terms=[]
    for pred in PRED:
        X=np.column_stack([np.ones(len(d)),z[pred],z[WIND],season]); names=['Intercept',pred,WIND]+SEASONS[1:]
        m,msg=fit(X,y); orig,_=fit(X,d.incomplete_recovery.to_numpy())
        archived=old[old.focal_mhw_predictor.eq(pred)&old.is_focal_mhw_term.eq(True)].iloc[0]
        check(pred+' original coefficient reproduced',abs(orig.params[1]-archived.log_odds_coefficient)<1e-6)
        diagnostics.append(dict(predictor=pred,n=len(y),rank=int(np.linalg.matrix_rank(X)),condition_number=float(np.linalg.cond(X)),converged=bool(m.converged),separation=False,min_probability=float(m.fittedvalues.min()),max_probability=float(m.fittedvalues.max()),max_leverage=float(m.get_influence().hat_matrix_diag.max()),aic=float(m.aic),warnings=msg))
        for s in SCHEMES:
            if s=='HC3':
                f=sm.GLM(y,X,family=sm.families.Binomial()).fit(cov_type='HC3',maxiter=200,tol=1e-10); G=len(y); df=None; crit=norm.ppf(.975); dist=norm
            else:
                groups=d[s].to_numpy(); G=len(np.unique(groups)); df=G-1
                f=sm.GLM(y,X,family=sm.families.Binomial()).fit(cov_type='cluster',cov_kwds={'groups':groups,'use_correction':True},maxiter=200,tol=1e-10); crit=t.ppf(.975,df); dist=t(df)
            check(pred+' '+s+' finite covariance',np.isfinite(f.bse).all() and (f.bse>0).all())
            for j,name in enumerate(names):
                b=float(f.params[j]); se=float(f.bse[j]); p=float(2*dist.sf(abs(b/se)))
                row=dict(predictor=pred,scheme=s,term=name,n_events=len(y),n_clusters=G,df=df,coefficient=b,se=se,odds_ratio=np.exp(b),lower_95=np.exp(b-crit*se),upper_95=np.exp(b+crit*se),p_value=p)
                terms.append(row)
                if j==1: rows.append(row.copy())
        for g in sorted(d.gap_cluster_60.unique()):
            keep=d.gap_cluster_60.ne(g).to_numpy(); record=dict(predictor=pred,cluster=int(g),removed_events=int((~keep).sum()),n_remaining=int(keep.sum()),full_coefficient=float(m.params[1]))
            try:
                f,msg2=fit(X[keep],y[keep]); record.update(status='ok',deleted_coefficient=float(f.params[1]),deleted_OR=float(np.exp(f.params[1])),change=float(f.params[1]-m.params[1]),warnings=msg2)
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as e: record.update(status=str(e),deleted_coefficient=np.nan,deleted_OR=np.nan,change=np.nan)
            influence.append(record)
    results=pd.DataFrame(rows); results['p_fdr']=np.nan
    for s in SCHEMES:
        ix=results.scheme.eq(s); results.loc[ix,'p_fdr']=multipletests(results.loc[ix,'p_value'],method='fdr_bh')[1]
    inf=pd.DataFrame(influence); check('96 deletion attempts',len(inf)==96)
    check('16 focal results',len(results)==16); check('original inputs unchanged',all(digest(p)==before[str(p)] for p in paths))
    out.mkdir(parents=True,exist_ok=True); doc.mkdir(parents=True,exist_ok=True)
    for name,frame in [('Focal_Results',results),('All_Coefficients',pd.DataFrame(terms)),('Model_Diagnostics',pd.DataFrame(diagnostics)),('Cluster_Deletion',inf),('Analysis_Dataset',d)]: frame.to_csv(out/f'Step_4_4_{name}.csv',index=False)
    (doc/'Step_4_4_Validation_Record.json').write_text(json.dumps(dict(checks=checks,input_sha256=before,primary='60-day cluster sandwich CR1, t(G-1)',standardization='full eligible sample, ddof=1',limitations='Approximate cluster inference; assumes independent clusters; HC3 label follows statsmodels GLM implementation; no causal interpretation'),indent=2))
    print('FOCAL RESULTS\n',results.drop(columns=['term','coefficient']).to_string(index=False))
    print('\nMODEL DIAGNOSTICS\n',pd.DataFrame(diagnostics).to_string(index=False))
    print('\nCLUSTER DELETION STATUS\n',inf.groupby(['predictor','status']).size().to_string())
    print('\nLARGEST DELETION CHANGES\n',inf.assign(abs_change=inf.change.abs()).sort_values('abs_change',ascending=False).head(8).to_string(index=False))
    print(f'\nVALIDATION: {len(checks)} passed; 0 failed. Original inputs unchanged.')
if __name__=='__main__': run()
