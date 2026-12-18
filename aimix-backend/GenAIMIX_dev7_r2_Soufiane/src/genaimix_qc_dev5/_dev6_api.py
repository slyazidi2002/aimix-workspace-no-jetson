"""Additive research envelope. No dev4 source, defaults or thresholds are changed."""
from copy import deepcopy
import json
from importlib.resources import files
from genaimix_qc import analyze as baseline_analyze
from genaimix_qc.api import clean
from .engine import evaluate
from .region import reviewed_region_binding

VERSION = '0.2.3.dev6'
ISSUES = ('darkness','brightness','contrast','texture','detail','low_change','rapid_change','irregular_change')
APPEARANCE_CODES = {'IMAGE_VERY_DARK_REVIEW','IMAGE_VERY_BRIGHT_REVIEW'}
# Stage-reviewed policy, deliberately not a caller-configurable bypass.
# Retaining a baseline review is not clinical validation of its thresholds.
NURSE_REVIEW_METHODS = frozenset({('darkness','baseline'),('brightness','baseline')})
LIMITS = ['Research finding, not a confirmed technical or clinical defect.',
          'No independent clinical defect labels or validated clinical sensitivity are available.',
          'Absence of a finding does not establish clinical adequacy or sweep completeness.']


def _configuration(settings):
    if settings is None: settings = {}
    if not isinstance(settings, dict): raise ValueError('Experimental settings must be an object')
    allowed = {'enabled','nurse_review_enabled','nurse_issues','issue_methods','engine_settings'}
    if not settings.keys() <= allowed: raise ValueError('Unknown experimental configuration keys')
    out = {'enabled':False,'nurse_review_enabled':False,'nurse_issues':[],
           'issue_methods':{'darkness':'baseline','brightness':'baseline'},'engine_settings':{}}
    out.update(deepcopy(settings))
    if any(type(out[k]) is not bool for k in ('enabled','nurse_review_enabled')):
        raise ValueError('Experimental opt-ins must be explicit booleans')
    if not isinstance(out['nurse_issues'],list) or any(v not in ISSUES for v in out['nurse_issues']):
        raise ValueError('Unknown nurse issue')
    if not isinstance(out['issue_methods'],dict) or any(k not in ISSUES or v not in ('baseline','fixed','adaptive','fusion') for k,v in out['issue_methods'].items()):
        raise ValueError('Invalid issue/method selection')
    if not set(out['nurse_issues']) <= out['issue_methods'].keys():
        raise ValueError('Every selected nurse issue requires an explicit issue_methods entry; missing assessments cannot be silently omitted')
    if not isinstance(out['engine_settings'],dict): raise ValueError('engine_settings must be an object')
    return out


def _observations(report, scope):
    rows = deepcopy(report.get('frame_measurements',{}).get(scope,[]))
    from genaimix_qc.nurse import _pixel_observations
    pixel_evidence = _pixel_observations(report)
    exact = {i for event in pixel_evidence[1]
             for i in range(event['start_frame'],event['end_frame_inclusive']+1)}
    duplicate = {i for event in pixel_evidence[2]
                 for i in range(event['start_frame']+1,event['end_frame_inclusive']+1)}
    for i,r in enumerate(rows):
        r['matched_lag_mae'] = None
        r['exact_black_eligible'] = i in exact
        if pixel_evidence[4]: r['exact_duplicate_eligible'] = i in duplicate
    matched = report.get('temporal_quality',{}).get(scope,{}).get('matched_lag_motion',{})
    if matched.get('status') == 'EXPERIMENTAL':
        for p in matched.get('pairs',[]):
            if type(p.get('end_frame')) is int and 0 <= p['end_frame'] < len(rows):
                rows[p['end_frame']]['matched_lag_mae'] = p['mae']
                rows[p['end_frame']]['matched_lag_start_s'] = p['start_s']
                rows[p['end_frame']]['achieved_lag_s'] = p['achieved_lag_s']
    return rows


def _evidence(rows, event):
    a,b = event['start_frame'],event['end_frame_inclusive']
    names=('mean','p5','p95','near_black_fraction','near_white_fraction','contrast',
           'variance','gradient_detail_proxy','adjacent_frame_mae','matched_lag_mae')
    summary={}
    for name in names:
        values=[r[name] for r in rows[a:b+1] if r.get(name) is not None]
        if values: summary[name]={'min':min(values),'max':max(values)}
    return summary


def _group(flags):
    """Group overlapping visibility findings without voting or added confidence."""
    def compatible(group,flag):
        prior={f.get('issue') for f in group.get('supporting_findings',[group])}
        return not ((flag.get('issue')=='darkness' and 'brightness' in prior)
                    or (flag.get('issue')=='brightness' and 'darkness' in prior))
    output=[]
    for flag in sorted(flags,key=lambda x:(x['interval']['start_s'],x['interval']['end_s_exclusive'])):
        group=next((g for g in output if g['family']==flag['family'] and compatible(g,flag) and
                    g['interval']['start_s'] <= flag['interval']['end_s_exclusive'] and
                    flag['interval']['start_s'] <= g['interval']['end_s_exclusive']),None)
        if group is None:
            group=deepcopy(flag);group['supporting_findings']=[deepcopy(flag)];output.append(group)
        else:
            group['supporting_findings'].append(deepcopy(flag))
            interval=group['interval']; other=flag['interval']
            interval['start_s']=min(interval['start_s'],other['start_s']);interval['end_s_exclusive']=max(interval['end_s_exclusive'],other['end_s_exclusive'])
            interval['start_frame']=min(interval['start_frame'],other['start_frame']);interval['end_frame_inclusive']=max(interval['end_frame_inclusive'],other['end_frame_inclusive'])
            interval['duration_s']=interval['end_s_exclusive']-interval['start_s']
            kinds={f['issue'] for f in group['supporting_findings']}
            if len(kinds)>1:
                group['reason_code']='IMAGE_VISIBILITY_REVIEW'
                group['message']='Image visibility may be reduced. Check image clarity and settings. Repeat if needed.'
                group['suggested_check']='Check image visibility, clarity and settings.'
                group['conditional_repeat']='Repeat only if the visibility problem persists after review.'
            for key,values in flag.get('supporting_measurements',{}).items():
                existing=group.setdefault('supporting_measurements',{}).get(key)
                if existing is None:group['supporting_measurements'][key]=deepcopy(values)
                else:
                    existing['min']=min(existing['min'],values['min'])
                    existing['max']=max(existing['max'],values['max'])
    return output


def _deduplicate_against_objective(flags, objectives, rows):
    """Retain research triggers, surface only portions not already explained.

    Blank-frame findings take precedence for all pixel candidates. Exact repeat
    findings take precedence over low-change candidates only. Residual intervals
    are display deduplication, not newly thresholded detector events.
    """
    from genaimix_qc.temporal import groups
    output=[]
    for flag in flags:
        codes={'BLANK_IMAGES_DETECTED'}
        if flag['issue']=='low_change':codes.add('REPEATED_IMAGES_DETECTED')
        covered=set()
        for objective in objectives:
            if objective.get('reason_code') not in codes:continue
            for interval in objective.get('intervals') or [objective.get('interval')]:
                if interval is not None:
                    covered.update(range(interval['start_frame'],interval['end_frame_inclusive']+1))
        event=flag['interval'];a,b=event['start_frame'],event['end_frame_inclusive']
        remaining=[a<=i<=b and i not in covered for i in range(len(rows))]
        if not any(i in covered for i in range(a,b+1)):
            output.append(flag);continue
        for group in groups(remaining):
            first,last=int(group[0]),int(group[-1]);part=deepcopy(flag)
            part['trigger_interval']=deepcopy(event)
            interval={'start_frame':first,'end_frame_inclusive':last,'start_s':rows[first]['start_s'],
                      'end_s_exclusive':rows[last]['end_s_exclusive'],
                      'duration_s':rows[last]['end_s_exclusive']-rows[first]['start_s']}
            part['interval']=interval;part['supporting_measurements']=_evidence(rows,interval)
            part['uncertainty'].append('Displayed interval excludes portions already covered by an objective blank/repeat finding; the original trigger interval is retained separately.')
            output.append(part)
    return output


def from_report(report, experimental=None):
    """Append research-only comparisons to an unchanged dev4 report.

    Cached reports must include frame_measurements. This API never treats a
    caller-supplied status string as evidence of mask validation. Reviewed scope
    must have been emitted by the source-bound dev4 API; callers are responsible
    for the authenticity of reports passed to this low-level research function.
    The file API and worker compute that report locally.
    """
    baseline=deepcopy(report)
    out={'schema_version':'1.1','experimental_package_version':VERSION,'baseline_package_version':report.get('package_version'),
         'clinical_pass_fail_enabled':False,'automatic_repeat_sweep':False,'clinical_status':'UNKNOWN',
         'baseline':baseline,'experimental':{'status':'DISABLED','findings':[], 'comparisons':{}},
         'nurse_review':{'status':'DISABLED','flags':[],'notices':[],
            'interpretation':'Experimental review only. Retained baseline is separately available; no clinical acceptance decision.'}}
    # Baseline appearance findings remain archived, but are not exposed as a
    # bypass around the wrapper's region gate. Objective recording flags survive.
    out['objective_recording_flags']=[deepcopy(f) for f in report.get('nurse_decision',{}).get('flags',[])
                                     if f.get('reason_code') not in APPEARANCE_CODES]
    # Availability is visible even when appearance experiments are disabled.
    # These remain non-actionable notices, never converted into defect flags.
    out['recording_assessment_notices']=deepcopy(report.get('nurse_decision',{}).get('notices',[]))
    try:
        cfg=_configuration(experimental)
        out['experimental']['configuration']=cfg
        if not cfg['enabled']: return out
        if report.get('package_version') != '0.2.3.dev4': raise ValueError('Requires a dev4 report')
        out['experimental']['reference_definition']={
            'label':'fixed_standard_dev4_reference','near_black_le':5.0,'near_white_ge':250.0,
            'note':'Comparison baseline methods use the fixed standard dev4 reference, not caller-configured appearance rules or relative thresholds.'}
        measurement_settings=report.get('effective_research_settings',{})
        if measurement_settings.get('near_black_le') != 5.0 or measurement_settings.get('near_white_ge') != 250.0:
            raise ValueError('Measurement definition incompatible with experimental comparison: requires near_black_le=5 and near_white_ge=250; custom or unavailable endpoint fractions cannot be interpreted as the standard dev4 reference.')
        integrity=report.get('recording_integrity',{})
        reliable=report.get('status')=='MEASURED' and integrity.get('timestamp_status')=='ORDERED' and not integrity.get('issues')
        region=report.get('measurement_region',{})
        binding=reviewed_region_binding(report)
        verified=binding['verified']
        scope='reviewed_region' if verified else 'full_frame'
        status='SUPPORTED_REVIEWED' if verified else ('APPROXIMATE_UNREVIEWED' if 'unapproved_region' in report.get('frame_measurements',{}) else 'UNSUPPORTED')
        comparisons={}
        for name in ('full_frame','reviewed_region','unapproved_region'):
            # Inconsistent cached region rows are not another measurement scope.
            if name=='reviewed_region' and not verified:continue
            rows=_observations(report,name)
            if not rows: continue
            region_status='REVIEWED' if name=='reviewed_region' and verified else 'APPROXIMATE_UNREVIEWED' if name=='unapproved_region' else 'FULL_FRAME_UNSUPPORTED'
            comparisons[name]=evaluate(rows,timing_reliable=reliable,
                final_frame_estimated=integrity.get('final_frame_duration_estimated',True),
                region_status=region_status,settings=cfg['engine_settings'])
        if not comparisons: raise ValueError('Frame measurements unavailable; enable retained frames in the baseline report')
        findings=[]; rows=_observations(report,scope); candidate=comparisons[scope]
        catalog=json.loads(files('genaimix_qc_dev5').joinpath('catalog.json').read_text())
        for issue, method in cfg['issue_methods'].items():
            item=candidate.get('issues',{}).get(issue,{})
            result=item.get('methods',{}).get(method,{})
            if result.get('status')!='EXPERIMENTAL':
                findings.append({'category':'UNCERTAIN','issue':issue,'type':'issue_assessment_unavailable',
                    'reason_code':'ISSUE_ASSESSMENT_UNAVAILABLE','method':method,'interval':None,
                    'supporting_measurements':{'status':result.get('status'),'reason':result.get('reason','Method unavailable')},
                    'scope':scope,'measurement_region_status':status,
                    'observation':'Selected assessment is unavailable; no conclusion about image quality can be made.',
                    'uncertainty':LIMITS})
            for event in result.get('events',[]):
                findings.append({'category':'CANDIDATE','issue':issue,'type':issue,'reason_code':catalog[issue]['reason_code'],
                    'method':method,'observation':result.get('rule','Experimental pixel-statistic finding'),
                    'interval':deepcopy(event),'supporting_measurements':_evidence(rows,event),
                    'scope':scope,'measurement_region_status':status,'uncertainty':LIMITS+item.get('limitations',[]),
                    'accepted_for_clinical_use':False,'source':'Experimental comparison; no clinical ground truth'})
        if not verified:
            findings.append({'category':'UNCERTAIN','type':'measurement_region','reason_code':'IMAGE_REGION_UNVERIFIED',
                'interval':None,'supporting_measurements':deepcopy(region),'scope':scope,'measurement_region_status':status,
                'observation':'No source-bound whole-recording reviewed fixed imaging field is available.',
                'uncertainty':['Full-frame appearance may be dominated by borders and overlays; candidates are descriptive only.']})
        out['experimental'].update(status=candidate['status'],comparisons=comparisons,findings=findings,
            region={'status':status,'source':deepcopy(region),'selected_scope':scope,'binding':binding},limitations=LIMITS)
        if not cfg['nurse_review_enabled']: return clean(out)
        selected_eligible={(i,cfg['issue_methods'][i]) for i in cfg['nurse_issues']} & NURSE_REVIEW_METHODS
        out['nurse_review']['promotion_policy']={
            'id':'dev5_stage_review_v1','eligible_methods':[{'issue':i,'method':m} for i,m in sorted(NURSE_REVIEW_METHODS)],
            'interpretation':'Retained baseline reviews only; new detail/movement/appearance fusion methods are research-only and not promoted.'}
        out['nurse_review']['status']='SUPERVISED_EXPERIMENTAL' if verified and reliable and selected_eligible else 'UNAVAILABLE'
        for issue in cfg['nurse_issues']:
            selected=cfg['issue_methods'][issue]
            if (issue,selected) not in NURSE_REVIEW_METHODS:
                out['nurse_review']['notices'].append({'reason_code':'METHOD_NOT_PROMOTED','promotion_status':'NOT_PROMOTED',
                    'issue':issue,'method':selected,'category':'UNCERTAIN','interruptive':False,
                    'message':'This experimental check is available for research only; no nurse recommendation is enabled.',
                    'limitation':'Current evidence does not justify promoting this method to nurse-facing review.'})
        if not verified:
            out['nurse_review']['notices'].append({'reason_code':'IMAGE_REGION_UNVERIFIED',
               'message':'Imaging region could not be verified. Check the recording if needed.',
               'interruptive':False,'category':'UNCERTAIN'})
        if not reliable:
            out['nurse_review']['notices'].append({'reason_code':'EXPERIMENTAL_TIMING_UNAVAILABLE',
               'message':'Some automatic image checks are unavailable. Review the recording if needed.',
               'interruptive':False,'category':'UNCERTAIN'})
        flags=[]
        for f in findings:
            if f.get('type')=='issue_assessment_unavailable' and f.get('issue') in cfg['nurse_issues']:
                out['nurse_review']['notices'].append({'reason_code':'ISSUE_ASSESSMENT_UNAVAILABLE',
                    'issue':f['issue'],'method':f['method'],'message':'Some image checks are unavailable. Review the recording if needed.',
                    'interruptive':False,'category':'UNCERTAIN'})
        if verified and reliable:
            for f in findings:
                if f['category']!='CANDIDATE' or f['issue'] not in cfg['nurse_issues']: continue
                if (f['issue'],f['method']) not in NURSE_REVIEW_METHODS:continue
                entry=catalog[f['issue']]
                flags.append({**deepcopy(f),'action':'REVIEW_RECORDING','message':entry['message'],
                    'suggested_check':entry['suggested_check'],'conditional_repeat':entry['conditional_repeat'],
                    'family':entry['family'],'automatic_repeat':False})
        out['nurse_review']['flags']=_group(_deduplicate_against_objective(flags,out['objective_recording_flags'],rows))
        return clean(out)
    except Exception as exc:
        out['experimental'].update(status='UNAVAILABLE',error={'type':type(exc).__name__,'message':str(exc)},comparisons={},findings=[])
        out['nurse_review'].update(status='UNAVAILABLE',flags=[],notices=[{'reason_code':'EXPERIMENTAL_QC_UNAVAILABLE',
            'message':'Experimental image checks are unavailable. The recording has been retained.','category':'UNCERTAIN','interruptive':False}])
        return clean(out)


def analyze(source, baseline_config=None, experimental=None, *, timestamps=None, acquisition=None):
    """Decode once using unchanged dev4; caller-decoded arrays are supported too."""
    return from_report(baseline_analyze(source,baseline_config,timestamps=timestamps,acquisition=acquisition),experimental)
