"""Research-only near-repeat descriptions; never called by nurse decision paths.

Small residuals do not identify why an image is stationary. Pixel tolerances are
descriptive decoded-code values, not accepted noise limits or clinical cutoffs.
"""
import numpy as np
from .engine import evaluate,zscores,persist,event_list,event_mask

def residual_profiles(frames):
    f=np.asarray(frames)
    if f.ndim!=3 or len(f)<2 or not np.isfinite(f).all() or f.min()<0 or f.max()>255:
        raise ValueError('Finite 0..255 grayscale [T,H,W] with >=2 frames required')
    rows=[]
    for i in range(1,len(f)):
        d=np.abs(f[i].astype(np.float32)-f[i-1].astype(np.float32))
        c=float(np.percentile(f[i],99)-np.percentile(f[i],1))
        rows.append({'end_frame':i,'adjacent_mae':float(d.mean()),'residual_p95':float(np.percentile(d,95)),
                     'fraction_within_1':float(np.mean(d<=1)),'fraction_within_2':float(np.mean(d<=2)),
                     'fraction_within_5':float(np.mean(d<=5)),
                     'mae_over_contrast':float(d.mean()/c) if c>0 else None,
                     'exact_grayscale_pair':bool(np.array_equal(f[i],f[i-1]))})
    return {'status':'DESCRIPTIVE_ONLY','rows':rows,'pixel_tolerances':[1,2,5],
        'limitation':'No frame-level near-duplicate threshold. Grayscale/proxy equality is not necessarily native-channel equality; cause and clinical significance unknown.'}

def compare(rows):
    """Frozen hypothesis: exact OR agreement of low adjacent and matched-lag z.

    Adjacent-only is a separately reported comparator, never an implicit fallback
    when the requested matched lag is unavailable. All z gates use existing 3 and
    persistence0.2s research settings. Whole-video abnormal references remain weak.
    """
    old=evaluate(rows);issue=old['issues']['low_change'];n=len(rows)
    values=[r.get('adjacent_frame_mae') if r.get('adjacent_frame_mae') is not None else np.nan for r in rows]
    za,ref=zscores(values);zl,lagref=zscores([r.get('matched_lag_mae') if r.get('matched_lag_mae') is not None else np.nan for r in rows])
    valid=old['status']=='EXPERIMENTAL'
    adj=persist(za<=-3,rows,.2,True) if valid else np.zeros(n,bool)
    agreement=persist((za<=-3)&(zl<=-3),rows,.2,True) if valid else np.zeros(n,bool)
    exact=event_mask(issue['methods']['baseline']['events'],n)
    out={'exact':issue['methods']['baseline'],'matched_adaptive':issue['methods']['adaptive'],
         'previous_fusion':issue['methods']['fusion'],
         'adjacent_adaptive':{'status':'EXPERIMENTAL' if valid and ref['status']=='EXPERIMENTAL' else 'UNAVAILABLE',
                             'events':event_list(adj,rows) if valid else [],'reference':ref},
         'selective_fusion':{'status':'EXPERIMENTAL' if valid and (issue['methods']['baseline']['status']=='EXPERIMENTAL' or (ref['status']=='EXPERIMENTAL' and lagref['status']=='EXPERIMENTAL')) else 'UNAVAILABLE',
                             'events':event_list(exact|agreement,rows) if valid else [],
                             'adaptive_branch_status':'EXPERIMENTAL' if valid and ref['status']=='EXPERIMENTAL' and lagref['status']=='EXPERIMENTAL' else 'UNAVAILABLE',
                             'rule':'Qualified exact repeats OR low adjacent AND low matched-lag change; no cause inference'}}
    return {'status':old['status'],'methods':out,'adjacent_reference':ref,'lag_reference':lagref,
            'limitation':'Correlated residuals are sampling-context guards, not independent evidence of probe freezing. Events use pair-end display intervals.'}
