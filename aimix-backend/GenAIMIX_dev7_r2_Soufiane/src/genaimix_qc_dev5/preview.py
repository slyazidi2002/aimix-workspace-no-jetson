"""Visible experimental feedback for all eight issues; never authorized flags."""
from copy import deepcopy
from html import escape
import math
from .engine import evaluate, DEFAULT_SETTINGS
from ._dev6_api import _observations, _evidence

# Exact selections shipped in dev6 configs/research_comparison.json.
METHODS = {'darkness':'baseline','brightness':'baseline','contrast':'fusion',
           'detail':'fusion','texture':'adaptive','low_change':'fusion',
           'rapid_change':'fusion','irregular_change':'fusion'}
MESSAGES = {
    'darkness':'Some images look very dark. Please check image visibility and settings.',
    'brightness':'Some images look very bright. Please check image visibility and settings.',
    'contrast':'Image contrast may be low. Please check that the required view is visible.',
    'detail':'Image detail may be unclear. Please review image clarity.',
    'texture':'Some images have little texture. Please check that the required view is visible.',
    'low_change':'Little image change was detected. Please check playback and sweep completeness.',
    'rapid_change':'The image changes quickly. Please review this section for clarity.',
    'irregular_change':'The image changes unevenly. Please check recording continuity.',
}


def format_intervals(intervals):
    """Human display only. Numeric second values in the JSON stay unchanged."""
    def clock(value):
        # Round to tenths before splitting, so 59.96 becomes 01:00.0.
        ticks = int(math.floor(float(value) * 10 + .5))
        minutes, remainder = divmod(ticks, 600)
        seconds, tenth = divmod(remainder, 10)
        return f'{minutes:02d}:{seconds:02d}.{tenth}'
    labels=[]
    for event in intervals:
        a,b=event.get('start_s'),event.get('end_s_exclusive')
        if (type(a) not in (int,float) or type(b) not in (int,float)
                or not math.isfinite(a) or not math.isfinite(b) or a<0 or b<=a):
            labels.append('Time unavailable')
        else:labels.append(f'{clock(a)} – {clock(b)}')
    return '; '.join(labels) if labels else 'Time unavailable'


def _intervals(events):
    out=[]
    for ev in sorted(events,key=lambda e:e['start_frame']):
        e={k:ev[k] for k in ('start_frame','end_frame_inclusive','start_s','end_s_exclusive','duration_s')}
        if out and e['start_frame']<=out[-1]['end_frame_inclusive']+1:
            out[-1]['end_frame_inclusive']=max(out[-1]['end_frame_inclusive'],e['end_frame_inclusive'])
            out[-1]['end_s_exclusive']=max(out[-1]['end_s_exclusive'],e['end_s_exclusive'])
            out[-1]['duration_s']=out[-1]['end_s_exclusive']-out[-1]['start_s']
        else:out.append(e)
    return out


def build(report, cone, measurements):
    available=measurements.get('status')=='MEASURED'
    scope=measurements.get('scope') if available else 'full_frame_region_unavailable'
    native=_observations(report,'full_frame')
    rows=deepcopy(measurements['frame_measurements'] if available else native)
    if available:
        for i,row in enumerate(rows):
            for k in ('exact_black_eligible','exact_duplicate_eligible'):
                if k in native[i]:row[k]=native[i][k]
        for row in rows:row['matched_lag_mae']=None
        for pair in measurements['temporal_quality']['matched_lag_motion'].get('pairs',[]):
            row=rows[pair['end_frame']]
            row.update(matched_lag_mae=pair['mae'],matched_lag_start_s=pair['start_s'],achieved_lag_s=pair['achieved_lag_s'])
    integrity=report.get('recording_integrity',{})
    reliable=report.get('status')=='MEASURED' and integrity.get('timestamp_status')=='ORDERED' and not integrity.get('issues')
    # Preserve the frozen engine's endpoint definitions. Other definitions must
    # not masquerade as the standard comparator.
    effective=report.get('effective_research_settings',{})
    compatible=effective.get('near_black_le')==5.0 and effective.get('near_white_ge')==250.0
    comparison=evaluate(rows,timing_reliable=reliable and compatible,
                        final_frame_estimated=integrity.get('final_frame_duration_estimated',True),
                        region_status=cone.get('reliability','UNAVAILABLE'))
    out={'schema_version':'1.0','status':'EXPERIMENTAL' if reliable and compatible and rows else 'UNAVAILABLE',
         'label':'Experimental QC','authorized_clinical_warning':False,
         'automatic_repeat':False,'repeat_recommended':False,'measurement_region':scope,
         'region_reliability':cone.get('reliability','UNAVAILABLE'),
         'selected_methods':dict(METHODS),'detector_settings':dict(DEFAULT_SETTINGS),
         'assessments':[],'findings':[],'cards':[],'comparisons':comparison,
         'limitations':['Unvalidated findings require human review; they are not confirmed defects.',
             'No result establishes clinical adequacy or a need to repeat.',
             'The same dev6 thresholds are being tested on a different measurement region; region thresholds are not calibrated.',
             'Correlated measurements are not independent confirmation.',
             'One summary card per issue limits duplicates; every underlying event remains in findings.']}
    if not available:out['limitations'].append('Region unavailable: research-only full-frame fallback includes borders and overlays.')
    if not compatible:out['limitations'].append('Endpoint settings differ from dev6 standard; research preview unavailable.')
    for issue,method in METHODS.items():
        result=comparison['issues'][issue]['methods'][method]
        events=result.get('events',[])
        state='CANDIDATE' if events else 'NO_CANDIDATE_DETECTED' if result['status']=='EXPERIMENTAL' else 'UNAVAILABLE'
        assessment={'issue':issue,'method':method,'status':state,'event_count':len(events),
                    'message':MESSAGES[issue] if events else ('Assessment unavailable.' if state=='UNAVAILABLE' else 'No candidate detected; adequacy is not established.'),
                    'reason':result.get('reason')}
        out['assessments'].append(assessment)
        for e in events:
            # Do not relabel exact-repeat research events as a clinical diagnosis.
            observation_category=e.get('evidence_type','CANDIDATE_PIXEL_PATTERN')
            out['findings'].append({'category':'CANDIDATE','issue':issue,'method':method,
                'reason_code':'EXPERIMENTAL_'+issue.upper()+'_REVIEW',
                'label':'Experimental QC','message':MESSAGES[issue],
                'interval':deepcopy(e),'supporting_measurements':_evidence(rows,e),
                'thresholds':{'rule':result.get('rule'),'engine_parameters':dict(DEFAULT_SETTINGS),
                    'appearance_parameters':deepcopy(comparison.get('absolute_parameters',{})),
                    'pixel_cutoffs':{'near_black_le':5.,'near_white_ge':250.},
                    'reference':deepcopy(result.get('reference'))},
                'measurement_region':scope,'mask_sha256':(cone.get('mask') or {}).get('sha256'),
                'mask_reliability':cone.get('reliability'),'observation_category':observation_category,
                'authorized_clinical_warning':False,'repeat_recommended':False,'automatic_repeat':False,
                'uncertainty':list(out['limitations'])})
        if events:
            merged=_intervals(events)
            # Objective repeats/blackouts keep their more precise existing message.
            objective_codes={x['reason_code'] for x in report.get('nurse_decision',{}).get('flags',[])}
            duplicate_notice=issue=='low_change' and 'REPEATED_IMAGES_DETECTED' in objective_codes
            message='Repeated images are also reported by the recording checks; review playback once.' if duplicate_notice else MESSAGES[issue]
            out['cards'].append({'issue':issue,'label':'Experimental QC','message':message,
                'intervals':merged,'time_label':format_intervals(merged),
                'event_count':len(events),'finding_indices':[i for i,f in enumerate(out['findings']) if f['issue']==issue],
                'display_role':'NONINTERRUPTIVE_RESEARCH_PREVIEW','suggested_check':message,
                'repeat_recommended':False,'automatic_repeat':False,
                'authorized_clinical_warning':False,'measurement_region':scope,
                'region_reliability':cone.get('reliability')})
    return out


def render_html(result):
    """Local notebook/app preview. Escapes strings; includes every issue/status."""
    p=result.get('experimental_preview',{})
    cards=[]
    for c in p.get('cards',[]):
        cards.append('<div style="border:1px solid #9c7a25;padding:12px;margin:8px 0">'
                     '<b>Experimental QC</b> — '+escape(c['issue'].replace('_',' '))+
                     '<p>'+escape(c['message'])+'</p><p>'+escape(format_intervals(c['intervals']))+'</p>'
                     '<small>'+escape(c['measurement_region'])+'; '+escape(str(c['region_reliability']))+
                     '. Unvalidated; no automatic repeat.</small></div>')
    rows=''.join('<tr><td>'+escape(a['issue'])+'</td><td>'+escape(a['status'])+'</td></tr>' for a in p.get('assessments',[]))
    return '<div><h3>Experimental QC preview</h3><p>Research findings, separate from authorized nurse warnings.</p>'+''.join(cards)+'<table><tr><th>Check</th><th>Assessment</th></tr>'+rows+'</table></div>'
