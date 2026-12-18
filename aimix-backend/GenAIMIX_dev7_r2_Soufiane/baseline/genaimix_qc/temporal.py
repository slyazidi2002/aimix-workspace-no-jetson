"""Timing evidence, documented experimental events, and threshold-free profiles."""
import numpy as np


def timing(starts, count, metadata, decode_error, config, tail=None):
    issues=[]
    declared=metadata.get('declared_frames')
    if decode_error: issues.append({'kind':'DECODE_ERROR','classification':'CONFIRMED_PROCESSING_ERROR','evidence':decode_error})
    if declared is not None and declared!=count:
        issues.append({'kind':'FRAME_COUNT_MISMATCH','classification':'CONFIRMED_COUNT_DISAGREEMENT',
                       'declared':declared,'decoded':count,'cause':'UNKNOWN; metadata error/truncation/decoder behavior cannot be distinguished'})
    ts=np.asarray(starts,dtype=float)
    usable=len(ts)==count and count>=2 and np.isfinite(ts).all() and np.all(np.diff(ts)>0)
    result={'declared_frames':declared,'decoded_frames':count,'issues':issues,
            'timestamp_source':metadata.get('timestamps_source','UNKNOWN'),
            'nominal_fps':metadata.get('nominal_fps'), 'observed_fps':None,'duration_s':None,
            'duration_interpretation':'Playback duration; final-frame interval estimated unless supplied. Not proof of acquisition completeness.',
            'missing_frames':'UNKNOWN','truncation_cause':'UNKNOWN'}
    ends=None
    if usable:
        intervals=np.diff(ts);origin=float(ts[0]);ts=ts-ts[0]
        final=float(tail) if tail is not None else float(np.median(intervals))
        if not np.isfinite(final) or final<=0: usable=False
        else:
            ends=np.r_[ts[1:],ts[-1]+final]
            result.update(timestamp_status='ORDERED',timestamp_origin_s=origin,
                          duration_s=float(ends[-1]), observed_fps=float((count-1)/ts[-1]),
                          final_frame_duration_s=final, final_frame_duration_estimated=tail is None,
                          frame_interval_min_s=float(intervals.min()),frame_interval_median_s=float(np.median(intervals)),
                          frame_interval_max_s=float(intervals.max()))
            gap=np.flatnonzero(intervals>config.timing_gap_factor*np.median(intervals))
            for index in gap:
                issues.append({'kind':'TIMESTAMP_GAP','classification':'SUSPICIOUS',
                               'after_frame':int(index),'start_s':float(ts[index]),'end_s':float(ts[index+1]),
                               'interval_s':float(intervals[index]),
                               'method':f'interval > {config.timing_gap_factor} x median interval; engineering heuristic, not proof of lost frames'})
    if not usable:
        ends=None
        result['timestamp_status']='UNVERIFIABLE' if len(ts)!=count or count<2 else 'IRREGULAR'
        if len(ts)==count and count>=2:
            issues.append({'kind':'TIMESTAMP_ORDER_OR_VALUES','classification':'SUSPICIOUS',
                           'reason':'Nonfinite, repeated or decreasing timestamps; no sorting or nominal-FPS substitution'})
        ts=np.arange(count,dtype=float)*np.nan
    p=config.protocol
    if p is None:
        result['protocol_duration']={'status':'UNKNOWN','reason':'No documented acquisition minimum supplied; 10 s app clip setting is not a minimum-sweep protocol'}
    elif ends is None or decode_error or (declared is not None and declared!=count):
        result['protocol_duration']={'status':'UNKNOWN','protocol':p,'reason':'Timing or decoded extent unverifiable'}
    else:
        result['protocol_duration']={'status':'MEETS_MINIMUM' if result['duration_s']+1e-9>=p['minimum_duration_s'] else 'PROTOCOL_DURATION_VIOLATION',
                                     'protocol':p,'note':'Meets duration only; prescribed movement completeness remains UNKNOWN'}
    result['status']='ERROR' if decode_error or (declared is not None and declared!=count) else 'SUSPICIOUS' if issues else 'MEASURED' if usable else 'UNKNOWN'
    return ts,ends,result


def groups(flags):
    indices=np.flatnonzero(flags)
    return np.split(indices,np.flatnonzero(np.diff(indices)>1)+1) if len(indices) else []


def events(flags, kind, rows, starts, ends, scope, method, minimum_seconds=None, pair_based=False, objective=False):
    result=[]
    for g in groups(flags):
        first,last=int(g[0]),int(g[-1])
        if pair_based: first=max(0,first-1)
        duration=float(ends[last]-starts[first]) if ends is not None else None
        if minimum_seconds is not None and (duration is None or duration+1e-9<minimum_seconds):continue
        supporting={}
        for key in ['mean','near_black_fraction','near_white_fraction','contrast','gradient_detail_proxy','adjacent_frame_mae']:
            vals=[r[key] for r in rows[first:last+1] if r[key] is not None]
            supporting[key]={'min':float(min(vals)),'max':float(max(vals))} if vals else None
        result.append({'type':kind,'start_frame':first,'end_frame_inclusive':last,
                       'start_s':float(starts[first]) if ends is not None else None,
                       'end_s_exclusive':float(ends[last]) if ends is not None else None,
                       'duration_s':duration,'fraction_of_recording_time':duration/float(ends[-1]) if ends is not None else None,
                       'fraction_of_recording_frames':(last-first+1)/len(rows),'region':scope,
                       'method':method,'supporting_measurements':supporting,
                       'validation_status':'OBJECTIVE_PIXEL_OBSERVATION' if objective else 'EXPERIMENTAL_UNVALIDATED',
                       'interpretation':'Observation/candidate only. Cause and clinical significance UNKNOWN.'})
    return result


def relative(values, z, floor=0):
    v=np.array(values,dtype=float)
    if not np.isfinite(v).all():return None,{'status':'UNAVAILABLE','reason':'Missing/nonfinite metric'}
    center=float(np.median(v));mad=float(np.median(np.abs(v-center)));scale=max(1.4826*mad,floor)
    if scale<=0:return None,{'status':'UNCERTAIN','reason':'Zero robust spread; no arbitrary detail/contrast scale floor','median':center,'mad':mad}
    return (v-center)/scale,{'status':'EXPERIMENTAL','median':center,'mad':mad,'scale':scale,'lower':center-z*scale,'upper':center+z*scale}


def window_profiles(rows, starts, ends, window):
    if ends is None:return {'status':'UNAVAILABLE','reason':'Reliable playback timing required','windows':[]}
    result=[]
    for a in np.arange(0,float(ends[-1]),window):
        b=min(a+window,float(ends[-1]));w=np.maximum(0,np.minimum(ends,b)-np.maximum(starts,a));sel=w>0
        entry={'start_s':float(a),'end_s_exclusive':float(b),'duration_s':float(b-a)}
        for k in ['mean','near_black_fraction','near_white_fraction','contrast','gradient_detail_proxy','adjacent_frame_mae','variance']:
            valid=sel & np.array([r[k] is not None for r in rows])
            entry[k]=float(np.average([rows[i][k] for i in np.flatnonzero(valid)],weights=w[valid])) if valid.any() else None
        result.append(entry)
    return {'status':'DESCRIPTIVE_ONLY','window_seconds':window,'windows':result,
            'note':'Time-weighted fixed bins; window size is a display/analysis parameter, not a defect-duration cutoff'}


def persistence_profile(rows, starts, ends):
    if ends is None:return {'status':'UNAVAILABLE','reason':'Timing unknown'}
    black=np.array([r['near_black_fraction'] for r in rows]);weights=ends-starts
    # Measured coverage values, at up to 101 quantiles, NOT selected decision thresholds.
    levels=np.unique(np.quantile(black,np.linspace(0,1,min(101,len(rows)))))
    envelope=[]
    for level in levels:
        runs=groups(black>=level)
        best=max(runs,key=lambda g:ends[g[-1]]-starts[g[0]])
        a,b=int(best[0]),int(best[-1])
        envelope.append({'observed_coverage_level':float(level),'longest_run_s':float(ends[b]-starts[a]),
                         'start_s':float(starts[a]),'end_s_exclusive':float(ends[b]),
                         'fraction_time_at_or_above':float(weights[black>=level].sum()/weights.sum())})
    return {'status':'DESCRIPTIVE_ONLY_NO_DEFECT_CUTOFF',
            'time_weighted_near_black_fraction':float(np.average(black,weights=weights)),
            'coverage_duration_envelope':envelope,
            'note':'Represents persistent darkness even when relative cutoff is negative; normal anatomy/borders remain confounders. These runs are not confirmed defects.'}


def brightness_persistence_profile(rows, starts, ends, config):
    """Descriptive upper-end coverage; no clinical brightness cutoff or alert."""
    result = {'status':'UNAVAILABLE', 'reason':'Timing unknown',
              'near_white_ge':config.near_white_ge, 'decoded_intensity_range':[0,255],
              'time_weighted_near_white_fraction':None, 'coverage_duration_envelope':[],
              'recording_duration_s':None,
              'intensity_percentile_ranges':{k:{'min':float(min(r[k] for r in rows)),
                                                 'max':float(max(r[k] for r in rows))} for k in ('p5','p95','p99')},
              'note':'Exploratory pixel cutoff, not a clinical threshold. Observed coverage levels describe persistence; anatomy, gain, borders and overlays affect interpretation.'}
    if ends is None:
        return result
    # Reuse the exact existing duration logic without changing darkness outputs.
    mapped = [{**r,'near_black_fraction':r['near_white_fraction']} for r in rows]
    profile = persistence_profile(mapped,starts,ends)
    duration = float(ends[-1]-starts[0])
    result.pop('reason')
    result.update(status='DESCRIPTIVE_ONLY_NO_DEFECT_CUTOFF',recording_duration_s=duration,
                  time_weighted_near_white_fraction=profile['time_weighted_near_black_fraction'])
    for entry in profile['coverage_duration_envelope']:
        entry=dict(entry)
        entry['total_time_at_or_above_s']=entry['fraction_time_at_or_above']*duration
        entry['longest_run_fraction_of_recording']=entry['longest_run_s']/duration
        result['coverage_duration_envelope'].append(entry)
    return result


def assess(rows, starts, ends, scope, config, exact_flags=None):
    out=[]; assessments={};n=len(rows)
    for key,name in [('all_black','all_black_frames'),('all_white','all_white_frames')]:
        out+=events([r[key] for r in rows],name,rows,starts,ends,scope,'Every measured pixel exactly at decoded endpoint',objective=True)
    for key,name in [('near_black_fraction','near_black_frames'),('near_white_fraction','near_white_frames')]:
        out+=events([r[key]>=config.endpoint_fraction for r in rows],name,rows,starts,ends,scope,
                    f'Existing brightness-audit endpoint coverage >= {config.endpoint_fraction}')
    for metric,name,floor in [('mean','relative_darkness',config.brightness_scale_floor),
                               ('contrast','relative_contrast_loss',0),('gradient_detail_proxy','relative_detail_loss',0)]:
        scores,base=relative([r[metric] if r[metric] is not None else np.nan for r in rows],config.relative_z,floor)
        assessments[name]=base
        for i,r in enumerate(rows):r[metric+'_relative_score']=float(scores[i]) if scores is not None else None
        if scores is not None:
            out+=events(scores < -config.relative_z,name,rows,starts,ends,scope,
                        'Whole-recording median/MAD relative rule; contrast/detail extensions experimental, not validated')
            if metric=='mean':
                out+=events(scores > config.relative_z,'relative_brightness',rows,starts,ends,scope,'Existing relative brightness audit rule')
    changes=[None]+[rows[i]['mean']-rows[i-1]['mean'] for i in range(1,n)]
    scores,base=relative(changes[1:],config.relative_z,config.brightness_scale_floor) if n>1 else (None,{'status':'UNAVAILABLE'})
    assessments['sudden_brightness_drop']=base
    for i,r in enumerate(rows):
        r['mean_change_from_previous_frame']=changes[i]
        r['mean_change_per_second']=changes[i]/float(starts[i]-starts[i-1]) if i and ends is not None else None
    if scores is not None:
        out+=events(np.r_[False,scores < -config.relative_z],'sudden_brightness_drop',rows,starts,ends,scope,'Experimental relative rule on adjacent mean changes; frame-rate sensitive')
    if exact_flags is not None:
        out+=events(exact_flags,'exact_duplicate_sequence',rows,starts,ends,scope,'Exact equality of consecutive full decoded frames',pair_based=True,objective=True)
    if config.darkness_fraction_min is None:
        assessments['sustained_darkness']={'status':'UNCERTAIN','reason':'No validated coverage/duration cutoff; consult persistence profile and windows'}
    elif scope!=config.absolute_rule_region:
        assessments['sustained_darkness']={'status':'UNAVAILABLE','reason':'Configured rule targets a different measurement region'}
    else:
        out+=events([r['near_black_fraction']>=config.darkness_fraction_min for r in rows], 'sustained_darkness_candidate',rows,starts,ends,scope,
                    f'User-supplied coverage/duration rule: {config.experimental_rule_source}',config.darkness_min_seconds)
        assessments['sustained_darkness']={'status':'EXPERIMENTAL' if ends is not None else 'UNAVAILABLE','source':config.experimental_rule_source}
    if config.near_identical_mae_max is None:
        assessments['possible_freezing']={'status':'UNCERTAIN','reason':'No validated MAE/duration tolerance. Adjacent-frame MAE and exact duplicate runs supplied.'}
    elif scope!=config.absolute_rule_region:
        assessments['possible_freezing']={'status':'UNAVAILABLE','reason':'Configured rule targets a different measurement region'}
    else:
        out+=events([r['adjacent_frame_mae'] is not None and r['adjacent_frame_mae']<=config.near_identical_mae_max for r in rows],
                    'possible_freezing',rows,starts,ends,scope,f'User-supplied MAE/duration: {config.experimental_rule_source}',config.freeze_min_seconds,pair_based=True)
        assessments['possible_freezing']={'status':'EXPERIMENTAL' if ends is not None else 'UNAVAILABLE','source':config.experimental_rule_source}
    return {'events':out,'assessments':assessments,'darkness_persistence':persistence_profile(rows,starts,ends),
            'brightness_persistence':brightness_persistence_profile(rows,starts,ends,config),
            'windows':window_profiles(rows,starts,ends,config.window_seconds)}
