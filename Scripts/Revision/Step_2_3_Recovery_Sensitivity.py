"""Recovery-only revision audit. Run in Colab with mounted Google Drive.
Uses archived Step 1.4B.3 corridor series and event records; no baseline fitting.
Original overlap recovery is reproduced before strict midpoint results are saved.
"""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import xarray as xr

root = next((p for p in [Path('/content/gdrive/MyDrive'), Path('/content/drive/MyDrive')] if (p/'HAZADV_Revision').is_dir()), None)
if root is None: raise FileNotFoundError('Mount Google Drive first')
rev = root/'HAZADV_Revision'
orig = root/'Phuket_Similan_Data'
def locate(base, name):
    hits = list(base.rglob(name))
    if len(hits)!=1: raise RuntimeError(f'Expected one {name}; found {hits}')
    return hits[0]
series = locate(rev,'Step_1_4B_3_All_Baseline_Corridor_Response_2003_2025.nc')
events = locate(rev,'Step_1_4B_3_All_Baseline_Event_Indicators.csv')
reference = locate(orig,'corridor_chlorophyll_response_series_2003_2025.nc')
coverage_csv = locate(orig,'Table_5_Coverage_Threshold_Sensitivity.csv')
inputs = [series,events,reference,coverage_csv]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
hashes = {str(p):sha(p) for p in inputs}
checks = {}
def check(name, ok):
    checks[name]=bool(ok)
    if not ok: raise ValueError('Validation failed: '+name)
with xr.open_dataset(reference) as f: ref=f.load()
with xr.open_dataset(series) as f: ds=f.load()
print('Archived series schema:', ds)
# Resolve only explicitly named ratio variables, never a log or percent anomaly.
model_dim = next((d for d in ('model','baseline') if d in ds.dims),None)
if model_dim is None: raise ValueError('Cannot identify baseline dimension')
models = ['B1','B2','B3']
check('baseline labels',set(map(str,ds[model_dim].values))==set(models))
ratio_names = [n for n in ds.data_vars if model_dim in ds[n].dims and 'ratio' in n.lower() and 'chlorophyll' in n.lower() and 'log' not in n.lower() and ds[n].ndim==2]
if len(ratio_names)!=1: raise ValueError(f'Cannot uniquely identify corridor ratio: {ratio_names}; variables={list(ds.data_vars)}')
rv=ds[ratio_names[0]]
tdim=next(d for d in rv.dims if d!=model_dim)
t=pd.DatetimeIndex(ref.composite_time.values)
s=pd.DatetimeIndex(ref.composite_start.values).normalize(); e=pd.DatetimeIndex(ref.composite_end.values).normalize()
check('time alignment',len(t)==1058 and pd.DatetimeIndex(ds[tdim].values).equals(t))
for name, dates in [('composite_start',s),('composite_end',e)]:
    if name in ds: check(name,pd.DatetimeIndex(ds[name].values).normalize().equals(dates))
coverage=ref.corridor_observed_area_fraction.values.astype(float)
ratios={m:rv.sel({model_dim:m}).transpose(tdim).values.astype(float) for m in models}
check('B1 archived ratio agreement',np.allclose(ratios['B1'],ref.corridor_chlorophyll_ratio.values,rtol=1e-6,atol=1e-7,equal_nan=True))
# Preserve exact archived B1 series used in Steps 2.1 and 2.2.
ratios['B1']=ref.corridor_chlorophyll_ratio.values.astype(float)
for m in models: check('common missingness '+m,np.array_equal(np.isfinite(ratios[m]),np.isfinite(ratios['B1'])))
a=pd.read_csv(events,parse_dates=['start_date','end_date','response_window_end'])
model_col=next((c for c in ['baseline','model','baseline_model'] if c in a),None)
if model_col is None: raise ValueError('Cannot identify event baseline column')
a=a.rename(columns={model_col:'baseline'})
check('783 unique archived records',len(a)==783 and not a.duplicated(['baseline','coverage_threshold_pct','corridor_event_id']).any())
old=pd.read_csv(coverage_csv,parse_dates=['start_date','end_date','response_window_end'])
check('261 original coverage records',len(old)==261)
key=['coverage_threshold_pct','corridor_event_id']
b1=a[a.baseline=='B1'].merge(old,on=key,suffixes=('_new','_old'),validate='one_to_one')
check('B1 coverage records matched',len(b1)==261)
for c in ['start_date','end_date','response_window_end','indicator_eligible','recovery_status']:
    check('B1 archived '+c,(b1[c+'_new']==b1[c+'_old']).all())
check('B1 archived durations',np.allclose(b1.sustained_recovery_time_days_new,b1.sustained_recovery_time_days_old,equal_nan=True))

def calculate(b, band, strict):
    r=ratios[b.baseline]; end=b.end_date; w=b.response_window_end
    q=np.isfinite(r)&(coverage>=b.coverage_threshold_pct/100)
    ix=np.flatnonzero(q&(e>=b.start_date)&(s<=w))
    active=np.flatnonzero(q&(e>=b.start_date)&(s<=end))
    eligible=len(active)>=1 and len(ix)>=2
    if not eligible: return dict(eligible=False,recovered=False,status='Not eligible',duration=np.nan,confirmation=np.nan,n_post=0,n_pairs=0,adequacy='Not eligible',termination='Not eligible',first_date=None,confirmation_date=None)
    post=ix[t[ix].normalize()>end]
    if strict: post=post[t[post].normalize()<=w]
    pairs=[(i,j) for i,j in zip(post[:-1],post[1:]) if (t[j]-t[i]).days<=24]
    lo,hi=(100-band)/100,(100+band)/100
    pair=next(((i,j) for i,j in pairs if lo<=r[i]<=hi and lo<=r[j]<=hi),None)
    term='Next MHW' if b.window_truncated_by_next_event else ('Study end' if w<end+pd.Timedelta(days=60) else '60 days')
    status='Recovered' if pair else {'Next MHW':'Not recovered before next MHW','Study end':'Right-censored at study end','60 days':'Not recovered within 60 days'}[term]
    adequacy='No post observations' if len(post)==0 else 'One post observation' if len(post)==1 else 'No pair within 24 days' if not pairs else 'Pair available'
    return dict(eligible=True,recovered=pair is not None,status=status,duration=(t[pair[0]].normalize()-end).days if pair else np.nan,confirmation=(t[pair[1]].normalize()-end).days if pair else np.nan,n_post=len(post),n_pairs=len(pairs),adequacy=adequacy,termination=term,first_date=str(t[pair[0]].normalize().date()) if pair else None,confirmation_date=str(t[pair[1]].normalize().date()) if pair else None)

rows=[]
for b in a.itertuples(index=False):
    original=calculate(b,20,False)
    tag=f'{b.baseline}/{b.coverage_threshold_pct}/{b.corridor_event_id}'
    check('eligibility '+tag,original['eligible']==b.indicator_eligible)
    if original['eligible']:
        check('original recovery '+tag,original['status']==b.recovery_status and np.isclose(original['duration'],b.sustained_recovery_time_days,equal_nan=True))
    bands=[10,20,30] if b.baseline=='B1' and b.coverage_threshold_pct==50 else [20]
    for band in bands:
        z=calculate(b,band,True)
        rows.append(dict(baseline=b.baseline,coverage_pct=b.coverage_threshold_pct,band_pct=band,event=b.corridor_event_id,start_date=b.start_date,end_date=b.end_date,window_end=b.response_window_end,**z))
d=pd.DataFrame(rows)
check('957 configuration-event records',len(d)==957)
summary=[]
for (m,c,b),g in d.groupby(['baseline','coverage_pct','band_pct']):
    h=g[g.eligible]; rec=h[h.recovered]; u=h[~h.recovered]
    check(f'eligible count {m}/{c}/{b}',len(h)=={25:78,50:70,75:54}[c])
    summary.append(dict(baseline=m,coverage_pct=c,band_pct=b,eligible=len(h),documented=len(rec),documented_pct=100*len(rec)/len(h),unresolved=len(u),no_pair=int((u.n_pairs==0).sum()),pair_available=int((u.n_pairs>0).sum()),no_post=int((u.n_post==0).sum()),one_post=int((u.n_post==1).sum()),multiple_no_pair=int(((u.n_post>=2)&(u.n_pairs==0)).sum()),unresolved_next=int((u.termination=='Next MHW').sum()),unresolved_60d=int((u.termination=='60 days').sum()),unresolved_study_end=int((u.termination=='Study end').sum()),median_return=rec.duration.median(),q1_return=rec.duration.quantile(.25),q3_return=rec.duration.quantile(.75),median_confirmation=rec.confirmation.median()))
summ=pd.DataFrame(summary)
p=summ.query("baseline=='B1' and coverage_pct==50 and band_pct==20").iloc[0]
check('Step 2.2 primary reproduction',p.documented==28 and p.unresolved==42 and p.no_pair==31 and p.pair_available==11 and p.median_return==13.5 and p.median_confirmation==28.5)
wide=d.query("baseline=='B1' and coverage_pct==50 and eligible").pivot(index='event',columns='band_pct',values='recovered').astype(int)
check('nested recovery bands',((wide[10]<=wide[20])&(wide[20]<=wide[30])).all())
paired=[]; transitions=[]
for c in [25,50,75]:
    base=d.query("baseline=='B1' and coverage_pct==@c and band_pct==20 and eligible")
    for m in ['B2','B3']:
        alt=d.query('baseline==@m and coverage_pct==@c and band_pct==20 and eligible')
        g=base.merge(alt,on='event',suffixes=('_B1','_alt'),validate='one_to_one')
        check(f'paired eligibility {m}/{c}',len(g)==len(base)==len(alt))
        x=g.recovered_B1; y=g.recovered_alt; delta=g.loc[x&y,'duration_alt']-g.loc[x&y,'duration_B1']
        paired.append(dict(alternative=m,coverage_pct=c,n=len(g),status_agreement=int((g.status_B1==g.status_alt).sum()),binary_agreement=int((x==y).sum()),both=int((x&y).sum()),B1_only=int((x&~y).sum()),alternative_only=int((~x&y).sum()),neither=int((~x&~y).sum()),median_signed_days=delta.median(),median_absolute_days=delta.abs().median(),q90_absolute_days=delta.abs().quantile(.9),max_absolute_days=delta.abs().max()))
        for (u,v),h in g.groupby(['status_B1','status_alt']): transitions.append(dict(alternative=m,coverage_pct=c,B1_status=u,alternative_status=v,n=len(h)))
check('input hashes unchanged',all(sha(Path(p))==h for p,h in hashes.items()))
# Write only after all validation gates pass; never overwrite original inputs.
out=rev/'Results'/'Tables'; doc=rev/'Documentation'; out.mkdir(parents=True,exist_ok=True); doc.mkdir(parents=True,exist_ok=True)
for name,frame in [('Event_Recovery',d),('Summary',summ),('Baseline_Agreement',pd.DataFrame(paired)),('Status_Transitions',pd.DataFrame(transitions))]:
    frame.to_csv(out/f'Step_2_3_{name}.csv',index=False)
(doc/'Step_2_3_Validation_Record.json').write_text(json.dumps(dict(checks=checks,input_sha256=hashes,ratio_variable=ratio_names[0],configurations=11),indent=2))
print('\nRECOVERY SENSITIVITY\n',summ.to_string(index=False))
print('\nBASELINE AGREEMENT\n',pd.DataFrame(paired).to_string(index=False))
print('\nSTATUS TRANSITIONS\n',pd.DataFrame(transitions).to_string(index=False))
print(f'\n{len(checks)} validation checks passed. STEP 2.3 COMPLETED SUCCESSFULLY')
