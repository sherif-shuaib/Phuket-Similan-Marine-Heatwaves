"""Read-only audit of archived event indicators; writes new diagnostics only.
Run in Colab after mounting Drive. No inferential tests or model fitting.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import spearmanr

ROOT = Path('/content/gdrive/MyDrive/Phuket_Similan_Data')
REV = Path('/content/gdrive/MyDrive/HAZADV_Revision')
EVENT = ROOT / 'Results/Tables/Step_8B_Event_Level_Analysis_Dataset.csv'
SERIES = ROOT / 'Analysis_Data/corridor_chlorophyll_response_series_2003_2025.nc'
OUT = REV / 'Results/Tables'
DOC = REV / 'Documentation'
OUTCOMES = ['chlorophyll_retention_ratio', 'cumulative_deficit_baseline_relative_days',
            'signed_cumulative_response_baseline_relative_days', 'response_lag_days']
PREDICTORS = ['duration_days', 'maximum_intensity_degC', 'cumulative_intensity_degC_days',
              'maximum_cell_mhw_area_coverage_pct', 'mean_standardized_wind_anomaly']

def run(event_file=EVENT, series_file=SERIES, out=OUT, doc=DOC):
    event_file, series_file, out, doc = map(Path, (event_file, series_file, out, doc))
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    before = {str(p): digest(p) for p in (event_file, series_file)}
    checks = {}
    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise ValueError('Validation failed: ' + name)
    d = pd.read_csv(event_file, parse_dates=['start_date','end_date','peak_date','response_window_end'])
    check('261 unique event-threshold rows', len(d)==261 and not d.duplicated(['corridor_event_id','coverage_threshold_pct']).any())
    p = d.loc[d.coverage_threshold_pct.eq(50)].sort_values('start_date').reset_index(drop=True)
    check('87 unique primary events', len(p)==87 and p.corridor_event_id.is_unique)
    check('boolean eligibility', pd.api.types.is_bool_dtype(p.indicator_eligible))
    check('70 eligible', p.indicator_eligible.sum()==70)
    check('valid dates', (p.start_date<=p.end_date).all() and (p.end_date<=p.response_window_end).all())
    check('nonoverlapping successive event windows', (p.response_window_end.iloc[:-1].to_numpy()<p.start_date.iloc[1:].to_numpy()).all())
    with xr.open_dataset(series_file) as ds:
        s = pd.DatetimeIndex(ds.composite_start.values).normalize()
        e = pd.DatetimeIndex(ds.composite_end.values).normalize()
        t = pd.DatetimeIndex(ds.composite_time.values)
        ratio = ds.corridor_chlorophyll_ratio.values
        coverage = ds.corridor_observed_area_fraction.values
        archived = ds.primary_quality_mask.values.astype(bool)
    check('1058 ordered unique composites', len(t)==1058 and t.is_unique and t.is_monotonic_increasing)
    check('valid composite bounds', (s<=e).all())
    # Use archived mask, avoiding threshold changes from float32 storage.
    q = archived
    check('quality mask agrees with archived ratio and coverage', np.array_equal(q, np.isfinite(ratio)&(coverage>=.5)))
    memberships = []
    for r in p.itertuples():
        w = set(np.flatnonzero(q & (e>=r.start_date) & (s<=r.response_window_end)))
        a = set(np.flatnonzero(q & (e>=r.start_date) & (s<=r.end_date)))
        check(f'window count {r.corridor_event_id}', len(w)==r.usable_window_composites)
        check(f'event count {r.corridor_event_id}', len(a)==r.usable_event_composites)
        check(f'eligibility {r.corridor_event_id}', (len(a)>=1 and len(w)>=2)==r.indicator_eligible)
        memberships.append(w)
    p['calendar_year'] = p.start_date.dt.year
    check('archived year agrees with start year', p.calendar_year.eq(p.event_year).all())
    p['gap_from_previous_days'] = (p.start_date-p.end_date.shift()).dt.days-1
    for cutoff in (14,30,60):
        p[f'gap_cluster_{cutoff}'] = (p.gap_from_previous_days.isna() | p.gap_from_previous_days.gt(cutoff)).cumsum()
    # Build clusters on all 87 events, then subset, so ineligible events do not break chains.
    eligible_idx = np.flatnonzero(p.indicator_eligible)
    pairs=[]
    for kind, indices in [('all_catalogue',np.arange(len(p))), ('eligible_sequence',eligible_idx)]:
        for i,j in zip(indices[:-1],indices[1:]):
            a,b=p.iloc[i],p.iloc[j]
            shared=sorted(memberships[i]&memberships[j])
            row={'sequence':kind,'event_i':a.corridor_event_id,'event_j':b.corridor_event_id,
                 'gap_days':(b.start_date-a.end_date).days-1,'intervening_events':j-i-1,
                 'both_eligible':bool(a.indicator_eligible and b.indicator_eligible),
                 'same_calendar_year':bool(a.calendar_year==b.calendar_year),
                 'previous_window_truncated':bool(a.window_truncated_by_next_event),
                 'shared_composites':len(shared),'shared_composite_dates':';'.join(t[k].isoformat() for k in shared)}
            for v in OUTCOMES+PREDICTORS:
                row[v+'_i']=a[v]; row[v+'_j']=b[v]
            pairs.append(row)
    pairs=pd.DataFrame(pairs)
    check('86 catalogue and 69 eligible pairs', (pairs.sequence=='all_catalogue').sum()==86 and (pairs.sequence=='eligible_sequence').sum()==69)
    # Descriptive correlations only: adjacent pairs are not independent.
    corr=[]; gap_summary=[]
    for kind,g in pairs.groupby('sequence',sort=False):
        for label,mask in [('all',np.ones(len(g),dtype=bool)),('le_14',g.gap_days<=14),('le_30',g.gap_days<=30),('le_60',g.gap_days<=60),('gt_60',g.gap_days>60)]:
            h=g.loc[mask]
            gap_summary.append({'sequence':kind,'gap_group':label,'n_pairs':len(h),'both_eligible':int(h.both_eligible.sum()),'pairs_sharing_composites':int(h.shared_composites.gt(0).sum()),'cross_year_pairs':int((~h.same_calendar_year).sum())})
            for v in OUTCOMES+PREDICTORS:
                z=h[[v+'_i',v+'_j']].dropna()
                # At least 5 pairs and nonconstant margins; still descriptive.
                rho=spearmanr(z.iloc[:,0],z.iloc[:,1]).statistic if len(z)>=5 and (z.nunique()>1).all() else np.nan
                corr.append({'sequence':kind,'gap_group':label,'variable':v,'n_pairs':len(z),'spearman_rho':rho})
    cluster_rows=[]; cluster_summary=[]
    for col in ['calendar_year','gap_cluster_14','gap_cluster_30','gap_cluster_60']:
        for key,g in p.groupby(col):
            cluster_rows.append({'scheme':col,'cluster':int(key),'n_events':len(g),'n_eligible':int(g.indicator_eligible.sum()),'start':g.start_date.min().date().isoformat(),'end':g.end_date.max().date().isoformat()})
        sizes=p.loc[p.indicator_eligible].groupby(col).size()
        cluster_summary.append({'scheme':col,'all_clusters':p[col].nunique(),'eligible_clusters':len(sizes),'singleton_eligible_clusters':int(sizes.eq(1).sum()),'max_eligible_cluster_size':int(sizes.max()),'median_eligible_cluster_size':float(sizes.median()),'largest_cluster_fraction':float(sizes.max()/70)})
    check('input checksums unchanged', before=={str(p):digest(p) for p in (event_file,series_file)})
    out.mkdir(parents=True,exist_ok=True); doc.mkdir(parents=True,exist_ok=True)
    tables={'Event_Clusters':p[['corridor_event_id','start_date','end_date','response_window_end','indicator_eligible','calendar_year','gap_from_previous_days','gap_cluster_14','gap_cluster_30','gap_cluster_60']], 'Adjacent_Pairs':pairs,'Gap_Summary':pd.DataFrame(gap_summary),'Adjacent_Correlations':pd.DataFrame(corr),'Cluster_Details':pd.DataFrame(cluster_rows),'Cluster_Summary':pd.DataFrame(cluster_summary)}
    for name,table in tables.items():
        table.to_csv(out/f'Step_4_2_{name}.csv',index=False)
    record={'checks':checks,'input_sha256':before,'method':'Descriptive diagnostics; no p-values or model fitting','gap_cutoffs_days':[14,30,60],'minimum_correlation_pairs':5,'outputs':list(tables)}
    (doc/'Step_4_2_Validation_Record.json').write_text(json.dumps(record,indent=2))
    print('VALIDATION:',len(checks),'passed; 0 failed')
    print('\nGAP SUMMARY\n',tables['Gap_Summary'].to_string(index=False))
    print('\nCLUSTER SUMMARY\n',tables['Cluster_Summary'].to_string(index=False))
    print('\nADJACENT CORRELATIONS (descriptive)\n',tables['Adjacent_Correlations'].to_string(index=False))
    print('\nSHARED COMPOSITE PAIRS\n',pairs.loc[pairs.shared_composites.gt(0),['sequence','event_i','event_j','gap_days','both_eligible','same_calendar_year','shared_composite_dates']].to_string(index=False))
    print('\nOriginal inputs unchanged. Outputs:',out)
    return tables

if __name__=='__main__':
    run()
