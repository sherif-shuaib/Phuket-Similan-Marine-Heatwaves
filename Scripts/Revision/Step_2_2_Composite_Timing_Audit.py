"""Step 2.2: timestamp sensitivity and recovery boundary diagnostics.
Run with --nc PATH --csv PATH --output-dir PATH. Inputs read-only.
Calendar dates match archived Step 8; start/end are timestamp scenarios,
not confidence intervals or bounds on biological timing. No baseline refit.
"""
import argparse, hashlib, json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd

def run(nc, csv, out):
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (nc,csv)}
    checks={}
    def check(name, ok):
        checks[name]=bool(ok)
        if not ok: raise ValueError(name)
    with h5py.File(nc,'r') as f:
        def dates(k):
            u,o=f[k].attrs['units'].split(' since ')
            return pd.DatetimeIndex(pd.Timestamp(o)+pd.to_timedelta(f[k][:],unit={'days':'D','hours':'h'}[u]))
        t,s,e=(dates(k) for k in ('composite_time','composite_start','composite_end'))
        r=f['corridor_chlorophyll_ratio'][:]
        q=np.isfinite(r)&(f['corridor_observed_area_fraction'][:]>=.5)
        check('quality',np.array_equal(q,f['primary_quality_mask'][:].astype(bool)))
    check('midpoints',len(t)==1058 and t.is_unique and t.is_monotonic_increasing and (t==s+(e-s)/2).all())
    a=pd.read_csv(csv,parse_dates=['start_date','end_date','peak_date','response_window_end','response_date'])
    check('catalogue',len(a)==87 and a.corridor_event_id.is_unique and (a.coverage_threshold_pct==50).all())
    def pairs(ix): return [(i,j) for i,j in zip(ix[:-1],ix[1:]) if (t[j]-t[i]).days<=24]
    def days(x,ref): return (x.normalize()-ref).days
    rows=[]
    for b in a.itertuples():
        ix=np.flatnonzero(q&(e>=b.start_date)&(s<=b.response_window_end))
        active=np.flatnonzero(q&(e>=b.start_date)&(s<=b.end_date))
        eligible=len(active)>=1 and len(ix)>=2
        check(f'eligibility {b.corridor_event_id}',eligible==b.indicator_eligible and len(ix)==b.usable_window_composites and len(active)==b.usable_event_composites)
        if not eligible: continue
        i=ix[np.argmax(abs(r[ix]-1))]
        d=dict(event=b.corridor_event_id,lag_start=days(s[i],b.peak_date),lag_mid=days(t[i],b.peak_date),lag_end=days(e[i],b.peak_date))
        check(f'lag {b.corridor_event_id}',d['lag_mid']==b.response_lag_days and t[i].normalize()==b.response_date)
        post=ix[t[ix].normalize()>b.end_date]
        for name,ids in [('original',post),('strict',post[t[post].normalize()<=b.response_window_end]),('full',post[(s[post]>b.end_date)&(e[post]<=b.response_window_end)])]:
            ps=pairs(ids); pair=next(((i,j) for i,j in ps if .8<=r[i]<=1.2 and .8<=r[j]<=1.2),None)
            d.update({name+'_n_post':len(ids),name+'_n_pairs':len(ps),name+'_recovered':pair is not None})
            for label in ('start','mid','end','confirmation','gap'): d[name+'_'+label]=np.nan
            if pair:
                i,j=pair
                for label,ts in [('start',s),('mid',t),('end',e)]: d[name+'_'+label]=days(ts[i],b.end_date)
                d[name+'_confirmation']=days(t[j],b.end_date)
                d[name+'_gap']=(t[j]-t[i]).days
        check(f'recovery {b.corridor_event_id}',d['original_recovered']==(b.recovery_status=='Recovered') and np.isclose(d['original_mid'],b.sustained_recovery_time_days,equal_nan=True))
        rows.append(d)
    d=pd.DataFrame(rows)
    check('counts',len(d)==70 and [int(d[k+'_recovered'].sum()) for k in ('original','strict','full')]==[32,28,22])
    check('nested',(~d.full_recovered|d.strict_recovered).all() and (~d.strict_recovered|d.original_recovered).all())
    check('inputs unchanged',all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items()))
    def stats(x):
        x=x.dropna(); return dict(n=len(x),median=float(x.median()),q1=float(x.quantile(.25)),q3=float(x.quantile(.75)),min=float(x.min()),max=float(x.max()))
    summary={'lag':{k:stats(d['lag_'+k]) for k in ('start','mid','end')},'recovery':{k:{**{j:stats(d[k+'_'+j]) for j in ('start','mid','end','confirmation','gap')},'unresolved_no_pair':int((~d[k+'_recovered']&(d[k+'_n_pairs']==0)).sum()),'unresolved_pair':int((~d[k+'_recovered']&(d[k+'_n_pairs']>0)).sum())} for k in ('original','strict','full')},'lost_strict':d.loc[d.original_recovered&~d.strict_recovered,'event'].tolist(),'lost_full_vs_strict':d.loc[d.strict_recovered&~d.full_recovered,'event'].tolist(),'checks':checks,'input_sha256':hashes}
    out.mkdir(parents=True,exist_ok=True); d.to_csv(out/'Step_2_2_Composite_Timing_Audit.csv',index=False)
    (out/'Step_2_2_Validation_Record.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='checks'},indent=2)); print(len(checks),'validation checks passed')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('nc','csv','output-dir'): p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args(); run(a.nc,a.csv,a.output_dir)
