"""HAZADV revision, Step 2.1: reproduce archived recovery and audit observation opportunities.
Run: python Step_2_1_Event_Recovery_Audit.py --input-dir PATH --output-dir PATH
Dependencies: numpy, pandas, h5py. Inputs are read-only. Dates are inclusive calendar
 dates; original recovery uses normalized midpoint dates and integer gap days.
Boundary alternatives are diagnostics, not replacements for the primary definition.
"""
import argparse, hashlib, json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd

NC = 'corridor_chlorophyll_response_series_2003_2025.nc'
CSV = 'Table_5_Event_Specific_Phytoplankton_Resilience_Indicators.csv'

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def run(nc, csv, out):
    hashes = {str(p): digest(p) for p in (nc,csv)}
    checks = {}
    def check(name, condition):
        checks[name] = bool(condition)
        if not condition: raise ValueError('Validation failed: '+name)
    with h5py.File(nc,'r') as f:
        def dates(key):
            unit, origin = f[key].attrs['units'].split(' since ')
            return pd.DatetimeIndex(pd.Timestamp(origin)+pd.to_timedelta(f[key][:],unit={'days':'D','hours':'h'}[unit]))
        t,s,e = (dates(k) for k in ('composite_time','composite_start','composite_end'))
        r = f['corridor_chlorophyll_ratio'][:]
        q = np.isfinite(r)&(f['corridor_observed_area_fraction'][:]>=.5)
        check('quality mask',np.array_equal(q,f['primary_quality_mask'][:].astype(bool)))
    check('1058 ordered composites',len(t)==1058 and t.is_monotonic_increasing and t.is_unique)
    check('midpoints', (t==s+(e-s)/2).all())
    a=pd.read_csv(csv,parse_dates=['start_date','end_date','response_window_end'])
    check('87 unique events',len(a)==87 and a.corridor_event_id.is_unique)
    check('primary coverage',(a.coverage_threshold_pct==50).all())
    a=a.sort_values('start_date').reset_index(drop=True)
    rows=[]
    def pairs(ix):
        return [(i,j) for i,j in zip(ix[:-1],ix[1:]) if (t[j]-t[i]).days<=24]
    def recovery(ix):
        return next(((i,j) for i,j in pairs(ix) if .8<=r[i]<=1.2 and .8<=r[j]<=1.2),None)
    for k,b in a.iterrows():
        start,end,w=b.start_date,b.end_date,b.response_window_end
        nominal=end+pd.Timedelta(days=60)
        expected=min(nominal,pd.Timestamp('2025-12-31'))
        next_start=a.iloc[k+1].start_date if k+1<len(a) else None
        truncated=next_start is not None and next_start<=expected
        if truncated: expected=next_start-pd.Timedelta(days=1)
        check(f'window {b.corridor_event_id}',w==expected and truncated==b.window_truncated_by_next_event)
        ix=np.flatnonzero(q&(e>=start)&(s<=w))
        active=np.flatnonzero(q&(e>=start)&(s<=end))
        eligible=len(active)>=1 and len(ix)>=2
        check(f'eligibility/counts {b.corridor_event_id}',eligible==b.indicator_eligible and len(active)==b.usable_event_composites and len(ix)==b.usable_window_composites)
        if not eligible: continue
        post=ix[t[ix].normalize()>end]
        pair=recovery(post)
        recovered=pair is not None
        termination='Next MHW' if truncated else ('Study end' if w<nominal else '60 days')
        status='Recovered' if recovered else {'Next MHW':'Not recovered before next MHW','Study end':'Right-censored at study end','60 days':'Not recovered within 60 days'}[termination]
        duration=(t[pair[0]].normalize()-end).days if recovered else np.nan
        check(f'recovery {b.corridor_event_id}',status==b.recovery_status and np.isclose(duration,b.sustained_recovery_time_days,equal_nan=True))
        n=len(post); npairs=len(pairs(post))
        adequacy='No post observations' if n==0 else 'One post observation' if n==1 else 'No pair within 24 days' if not npairs else 'Pair available'
        strict=post[t[post].normalize()<=w]
        full=post[(s[post]>end)&(e[post]<=w)]
        rows.append(dict(event=int(b.corridor_event_id),recovered=recovered,termination=termination,adequacy=adequacy,n_post=n,n_pairs=npairs,max_gap=max(((t[j]-t[i]).days for i,j in zip(post[:-1],post[1:])),default=np.nan),first_post=t[post[0]] if n else pd.NaT,last_post=t[post[-1]] if n else pd.NaT,window_days=(w-end).days,post_mid_after_end=int((t[post].normalize()>w).sum()),post_end_after_end=int((e[post]>w).sum()),recovered_midpoint_strict=recovery(strict) is not None,recovered_full_composite=recovery(full) is not None,recovery_confirmation_after_end=bool(recovered and t[pair[1]].normalize()>w)))
    d=pd.DataFrame(rows)
    check('70 eligible, 32 recovered',len(d)==70 and d.recovered.sum()==32)
    check('inputs unchanged',all(digest(Path(p))==h for p,h in hashes.items()))
    out.mkdir(parents=True,exist_ok=True)
    d.to_csv(out/'Step_2_1_Event_Recovery_Audit.csv',index=False)
    summary={'quality_composites':int(q.sum()),'eligible':len(d),'recovered':int(d.recovered.sum()),'unresolved_adequacy':d.loc[~d.recovered,'adequacy'].value_counts().to_dict(),'midpoint_strict':int(d.recovered_midpoint_strict.sum()),'full_composite':int(d.recovered_full_composite.sum()),'confirmation_after_end':d.loc[d.recovery_confirmation_after_end,'event'].tolist(),'checks':checks,'input_sha256':hashes}
    (out/'Step_2_1_Validation_Record.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='checks'},indent=2)); print(f'{len(checks)} validation checks passed')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,default=Path('/mnt/data'))
    p.add_argument('--nc',type=Path); p.add_argument('--csv',type=Path)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args(); run(args.nc or args.input_dir/NC,args.csv or args.input_dir/CSV,args.output_dir)
