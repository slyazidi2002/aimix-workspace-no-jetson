"""Summarize evidence without upgrading candidates to confirmed defects."""
from ._version import __version__, SCHEMA_VERSION


def evidence_summary(report):
    summary = {'schema_version':'1.0', 'OBSERVED':[], 'CANDIDATE':[], 'UNCERTAIN':[],
               'interpretation':'Categories describe evidence, not clinical severity. No category implies PASS, FAIL or a repeat-sweep recommendation.'}
    def add(category, kind, measurements, source, scope='recording', interval=None, limitations=None):
        limits=['Does not establish clinical adequacy, defect cause or a need to repeat the sweep.']
        if scope=='unapproved_region':
            limits.append('Measurements depend on an unreviewed mask; anatomical region validity is unknown.')
        summary[category].append({'type':kind, 'scope':scope, 'measurements':measurements,
                                  'interval':interval, 'source':source,
                                  'limitations':limits+(limitations or [])})

    error=report.get('error')
    if error:
        add('UNCERTAIN' if report['status']=='UNSUPPORTED' else 'OBSERVED',
            'unsupported_processing' if report['status']=='UNSUPPORTED' else 'processing_error',
            error,'error',limitations=['A processing/configuration failure does not prove recording corruption.'])
        add('UNCERTAIN','assessment_unavailable',{'status':report['status']},'status')
    integrity=report.get('recording_integrity',{})
    duration=integrity.get('duration_s')
    whole={'start_frame':0,'end_frame_inclusive':integrity['decoded_frames']-1,
           'start_s':0.0 if duration is not None else None, 'end_s_exclusive':duration,
           'duration_s':duration} if integrity.get('decoded_frames') else None
    if integrity.get('decoded_frames'):
        add('OBSERVED','recording_measurements',
            {k:integrity.get(k) for k in ('declared_frames','decoded_frames','duration_s','timestamp_status','exact_duplicate_pairs')},
            'recording_integrity',interval=whole,
            limitations=['Playback duration and successful decoding do not establish acquisition completeness.'])
        add('UNCERTAIN','sweep_completeness',{'status':'UNKNOWN'},'recording_integrity.protocol_duration',
            limitations=['Completion of the prescribed probe movement cannot be established from these measurements.'])
    for issue in integrity.get('issues',[]):
        kind=issue.get('kind','integrity_issue')
        interval=None
        if 'after_frame' in issue:
            interval={'start_frame':issue['after_frame'],'end_frame_inclusive':issue['after_frame']+1,
                      'start_s':issue.get('start_s'),'end_s_exclusive':issue.get('end_s'),
                      'duration_s':issue.get('interval_s')}
        add('CANDIDATE' if kind=='TIMESTAMP_GAP' else 'OBSERVED',kind,issue,'recording_integrity.issues',interval=interval,
            limitations=['Count/timestamp inconsistency or decoder failure does not by itself confirm missing frames or corruption.'])
    if integrity.get('timestamp_status') in ('UNVERIFIABLE','IRREGULAR'):
        add('UNCERTAIN','timing_unavailable',{'status':integrity['timestamp_status']},'recording_integrity.timestamp_status')
    protocol=integrity.get('protocol_duration',{})
    if protocol:
        add('UNCERTAIN' if protocol.get('status')=='UNKNOWN' else 'OBSERVED','protocol_duration',protocol,'recording_integrity.protocol_duration',
            limitations=['Only the supplied duration requirement is checked; this is not a clinical completeness decision.'])
    config=report.get('configuration',{})
    add('UNCERTAIN','configuration_validity',{k:config.get(k) for k in ('id','status')},'configuration',
        limitations=['Device/settings calibration and cross-configuration clinical validity are not established.'])
    mask=report.get('measurement_region')
    if mask and mask.get('status')!='REVIEWED':
        add('UNCERTAIN','measurement_region',mask,'measurement_region')
    historical=report.get('historical_baseline',{})
    if historical.get('status')=='UNAVAILABLE':
        add('UNCERTAIN','historical_baseline_unavailable',historical,'historical_baseline')
    for scope, technical in report.get('technical_image_quality',{}).items():
        add('OBSERVED','pixel_measurement_summary',technical['summary'],f'technical_image_quality.{scope}.summary',scope,whole,
            ['Brightness, contrast, texture and gradients describe pixels; none alone identifies a technical defect.'])
        common=technical.get('common_scale_gradient',{})
        if common.get('status')=='UNCERTAIN':
            add('UNCERTAIN','common_scale_gradient',common,f'technical_image_quality.{scope}.common_scale_gradient',scope)
    objective={'all_black_frames','all_white_frames','exact_duplicate_sequence'}
    for scope, temporal in report.get('temporal_quality',{}).items():
        for e in temporal.get('events',[]):
            category='OBSERVED' if e['type'] in objective and e['validation_status']=='OBJECTIVE_PIXEL_OBSERVATION' else 'CANDIDATE'
            interval={k:e.get(k) for k in ('start_frame','end_frame_inclusive','start_s','end_s_exclusive','duration_s')}
            measurements={**e['supporting_measurements'],
                          'fraction_of_recording_frames':e['fraction_of_recording_frames'],
                          'fraction_of_recording_time':e['fraction_of_recording_time'],
                          'method':e['method'],'validation_status':e['validation_status']}
            add(category,e['type'],measurements,f'temporal_quality.{scope}.events',scope,interval,
                [e['interpretation'],'Overlapping event durations must not be summed without merging their intervals.'])
        for name in ('darkness_persistence','brightness_persistence'):
            profile=temporal.get(name,{})
            if profile.get('status')=='DESCRIPTIVE_ONLY_NO_DEFECT_CUTOFF':
                compact={k:v for k,v in profile.items() if k not in ('coverage_duration_envelope','note')}
                compact['observed_coverage_levels']=len(profile['coverage_duration_envelope'])
                add('OBSERVED',name,compact,f'temporal_quality.{scope}.{name}',scope,whole,
                    ['Full coverage-duration curve is in the referenced output. Persistent darkness/brightness is not proof of signal loss or excessive gain.'])
            elif profile:
                add('UNCERTAIN',name,profile,f'temporal_quality.{scope}.{name}',scope)
        for name,a in temporal.get('assessments',{}).items():
            if a.get('status') in ('UNCERTAIN','UNAVAILABLE'):
                add('UNCERTAIN',name,a,f'temporal_quality.{scope}.assessments.{name}',scope)
        motion=temporal.get('matched_lag_motion',{})
        if motion.get('status')=='UNCERTAIN':
            add('UNCERTAIN','matched_lag_motion',{k:v for k,v in motion.items() if k!='pairs'},
                f'temporal_quality.{scope}.matched_lag_motion',scope)
    return summary


def error_report(error, status='ERROR', stage='configuration', *, protocol_applies=None):
    result={'schema_version':SCHEMA_VERSION,'package_version':__version__,'status':status,
            'clinical_status':'UNKNOWN','clinical_pass_fail_enabled':False,'automatic_repeat_sweep':False,
            'error':{'type':type(error).__name__,'message':str(error),'stage':stage},
            'recording_integrity':{'status':status if stage=='read_decode' else 'UNKNOWN','protocol_duration':{'status':'UNKNOWN'}},
            'configuration':{'status':'UNKNOWN_UNVALIDATED'}}
    result['evidence_summary']=evidence_summary(result)
    from .nurse import recording_decision, research_preview
    result['nurse_decision']=recording_decision(result, protocol_applies=protocol_applies)
    result['research_preview']=research_preview(result)
    return result
