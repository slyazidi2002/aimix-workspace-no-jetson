"""Defensive validation of the worker's consumed JSON contract (stdlib only).

This is not an exhaustive clinical or research-schema validator. It rejects malformed
or contradictory reports before an acquisition application displays nurse messages.
"""
import math
from .nurse import duration_evidence, recording_decision


_ACTIONS = {'RECORDING_PROBLEM','REVIEW_RECORDING','NO_ACTIONABLE_ISSUE_DETECTED','QC_UNAVAILABLE'}
_CATALOG = {
    'VIDEO_DECODING_FAILED': ('RECORDING_PROBLEM','Video decoding failed. Please check the recording.'),
    'QC_UNAVAILABLE': ('QC_UNAVAILABLE','Automatic QC unavailable. Please check the recording.'),
    'RECORDING_READ_COMPLETED': ('NO_ACTIONABLE_ISSUE_DETECTED','Recording read successfully.'),
    'DURATION_UNAVAILABLE': ('REVIEW_RECORDING','Recording duration could not be verified. Please check the recording.'),
    'RECORDING_TOO_SHORT': ('RECORDING_PROBLEM','Recording is too short (minimum 10 seconds). Please repeat the sweep.'),
    'MINIMUM_DURATION_MET': ('NO_ACTIONABLE_ISSUE_DETECTED','Recording meets the 10-second duration requirement.'),
    'DURATION_PROTOCOL_NOT_APPLICABLE': ('NO_ACTIONABLE_ISSUE_DETECTED','Duration measured without an applicable minimum-duration rule.'),
    'DURATION_PROTOCOL_UNSPECIFIED': ('NO_ACTIONABLE_ISSUE_DETECTED','Minimum-duration protocol applicability is unknown.'),
    'BLANK_IMAGES_DETECTED': ('REVIEW_RECORDING','Blank images were detected. Please review this section.'),
    'REPEATED_IMAGES_DETECTED': ('REVIEW_RECORDING','Repeated images were detected. Please check playback.'),
    'IMAGE_REGION_UNAVAILABLE': ('QC_UNAVAILABLE','Imaging region could not be verified. Check the saved video and contact technical support if needed.'),
    'NATIVE_PIXEL_CHECK_UNAVAILABLE': ('QC_UNAVAILABLE','Some image checks are unavailable.'),
}
from .appearance import MESSAGES
_CATALOG.update({k:('REVIEW_RECORDING',v) for k,v in MESSAGES.items()})
_CATALOG['APPEARANCE_REVIEW_UNAVAILABLE']=('QC_UNAVAILABLE','Some image checks are unavailable.')
_FLAGS = {'VIDEO_DECODING_FAILED','QC_UNAVAILABLE','DURATION_UNAVAILABLE','RECORDING_TOO_SHORT',
          'BLANK_IMAGES_DETECTED','REPEATED_IMAGES_DETECTED',*MESSAGES}
_NOTICES = {'IMAGE_REGION_UNAVAILABLE','NATIVE_PIXEL_CHECK_UNAVAILABLE','APPEARANCE_REVIEW_UNAVAILABLE'}


def _require(condition, message):
    if not condition:
        raise ValueError('Invalid QC worker report: '+message)


def _number(value):
    return type(value) in (float,int) and math.isfinite(value)


def _json_values(value):
    """Reject NaN/Inf, arbitrary Python objects, and non-string dictionary keys."""
    if isinstance(value,dict):
        _require(all(type(k) is str for k in value),'non-string JSON key')
        for v in value.values():_json_values(v)
    elif isinstance(value,list):
        for v in value:_json_values(v)
    elif type(value) is float:
        _require(math.isfinite(value),'nonfinite JSON number')
    else:
        _require(value is None or type(value) in (str,int,bool),'non-JSON value')


def _interval(interval, count, duration):
    if interval is None:return
    _require(isinstance(interval,dict),'interval must be an object or null')
    keys={'start_frame','end_frame_inclusive','start_s','end_s_exclusive','duration_s'}
    _require(set(interval)==keys,'interval fields missing or unexpected')
    a,b=interval['start_frame'],interval['end_frame_inclusive']
    _require((a is None and b is None) or (type(a) is int and type(b) is int and 0<=a<=b),'invalid frame bounds')
    if a is not None:
        _require(type(count) is int and 0<=a<=b<count,'frame interval exceeds decoded frames')
    t0,t1,dt=interval['start_s'],interval['end_s_exclusive'],interval['duration_s']
    _require(all(t is None or (_number(t) and t>=0) for t in (t0,t1,dt)),'invalid interval time')
    if t0 is None or t1 is None:
        _require(dt is None,'duration supplied without both time endpoints')
    else:
        _require(t1>=t0 and dt is not None and abs(dt-(t1-t0))<=1e-8,'inconsistent interval duration')
    if duration is not None:
        _require(all(t is None or t<=duration+1e-8 for t in (t0,t1,dt)),'time interval exceeds recording duration')


def _native_supported(report):
    meta=report.get('metadata',{})
    if meta.get('format')=='ARRAY' or meta.get('decoder_profile')=='generic_8bit_MONOCHROME2':return True
    native=meta.get('native_pixel_observations',{})
    count=report.get('recording_integrity',{}).get('decoded_frames')
    return (native.get('status')=='MEASURED' and type(count) is int and count>0
            and all(isinstance(native.get(k),list) and len(native[k])==count and all(type(v) is bool for v in native[k])
                    for k in ('all_black','exact_duplicate')) and native['exact_duplicate'][0] is False)


def validate_worker_report(report):
    """Raise ValueError on unsafe/malformed consumption data; return None otherwise."""
    _require(isinstance(report,dict),'root must be an object')
    _json_values(report)
    _require(report.get('schema_version')=='1.2','unsupported report schema')
    _require(report.get('status') in ('MEASURED','PARTIAL','ERROR','UNSUPPORTED'),'unknown report status')
    _require(report.get('status')!='MEASURED' or report.get('error') is None,'measured report contains processing error')
    _require(report.get('clinical_status')=='UNKNOWN','unexpected clinical status')
    _require(report.get('clinical_pass_fail_enabled') is False and report.get('automatic_repeat_sweep') is False,'clinical/automatic actions enabled')
    _require(isinstance(report.get('metadata',{}),dict),'metadata must be an object')
    _require(report.get('error') is None or isinstance(report.get('error'),dict),'error must be an object')
    evidence=report.get('evidence_summary')
    _require(isinstance(evidence,dict) and all(isinstance(evidence.get(k),list) for k in ('OBSERVED','CANDIDATE','UNCERTAIN')),'missing evidence arrays')
    n=report.get('nurse_decision')
    _require(isinstance(n,dict) and n.get('schema_version') in ('2.0','2.1'),'unsupported/missing nurse schema')
    _require(n.get('status') in _ACTIONS,'unknown nurse status')
    enabled = report.get('effective_research_settings',{}).get('appearance_review_enabled') is True and report['status']=='MEASURED'
    _require(n.get('appearance_alerts_enabled') is enabled and n.get('automatic_repeat_sweep') is False,'unauthorized appearance or automatic actions enabled')
    _require(n.get('schema_version')==('2.1' if enabled else '2.0'),'nurse schema/mode disagreement')
    _require(n.get('clinical_adequacy')=='NOT_ASSESSED','unexpected clinical adequacy claim')
    _require(type(n.get('repeat_recommended')) is bool,'repeat recommendation must be boolean')
    protocol=n.get('protocol')
    _require(isinstance(protocol,dict) and protocol.get('minimum_duration_s')==10.0,'unexpected protocol minimum')
    _require(protocol.get('applies') is None or type(protocol.get('applies')) is bool,'invalid protocol applicability')
    integrity=report.get('recording_integrity',{})
    _require(isinstance(integrity,dict),'recording integrity must be an object')
    count=integrity.get('decoded_frames');duration=integrity.get('duration_s')
    _require(count is None or type(count) is int and count>=0,'invalid decoded frame count')
    _require(report['status']!='MEASURED' or type(count) is int and count>0,'measured report has no decoded frames')
    _require(duration is None or _number(duration) and duration>=0,'invalid recording duration')
    try:
        verified_timing=duration_evidence(report)
    except (TypeError,ValueError,AttributeError,KeyError) as exc:
        raise ValueError('Invalid QC worker report: malformed timing evidence') from exc
    if verified_timing.get('reliable_for_decision') and _number(verified_timing.get('duration_s')):
        duration=max(duration or 0,verified_timing['duration_s'])
    required={'reason_code','message','action','check_completed','measured_value','interval','intervals','technical_evidence','limitations','repeat_recommended'}
    for name in ('flags','notices','checks'):
        entries=n.get(name)
        _require(isinstance(entries,list),name+' must be a list')
        codes=[]
        for f in entries:
            _require(isinstance(f,dict) and required<=set(f),'missing finding fields')
            code=f['reason_code'];codes.append(code)
            _require(type(code) is str and code in _CATALOG,'unknown finding reason')
            _require((f['action'],f['message'])==_CATALOG[code],'reason/action/message mismatch')
            _require(type(f['check_completed']) is bool and type(f['repeat_recommended']) is bool,'finding booleans invalid')
            _require(f['measured_value'] is None or _number(f['measured_value']),'finding value must be finite number or null')
            _require(isinstance(f['technical_evidence'],dict),'missing technical evidence')
            _require(isinstance(f['limitations'],list) and f['limitations'] and all(type(x) is str and x for x in f['limitations']),'missing limitations')
            _require(isinstance(f['intervals'],list),'intervals must be a list')
            _interval(f['interval'],count,duration)
            for interval in f['intervals']:
                _require(interval is not None,'null event interval');_interval(interval,count,duration)
            _require(f['interval'] is None or f['intervals']==[f['interval']],'single interval disagrees with intervals')
            _require(len(f['intervals'])!=1 or f['interval']==f['intervals'][0],'single event interval missing')
            if name=='flags':_require(code in _FLAGS,'unvalidated/informational finding in nurse flags')
            if name=='notices':_require(code in _NOTICES,'actionable finding in notices')
            if code in MESSAGES:
                _require(enabled and f['technical_evidence'].get('validation_status')=='EXPERIMENTAL_UNVALIDATED' and not f['repeat_recommended'],'unapproved appearance flag')
            if f['repeat_recommended']:_require(code=='RECORDING_TOO_SHORT','repeat from an unapproved reason')
            if code=='RECORDING_TOO_SHORT':
                e=f['technical_evidence'];d=e.get('duration_s');bounds=e.get('decision_bounds_s')
                _require(report['status']=='MEASURED' and protocol.get('applies') is True,'repeat without applicable protocol/completed QC')
                _require(f['check_completed'] is True and f['repeat_recommended'] is True,'short recording decision incomplete')
                _require(e.get('reliable_for_decision') is True and _number(d) and 0<d<10,'repeat without reliable short duration')
                _require(_number(f['measured_value']) and abs(f['measured_value']-d)<=1e-9,'repeat duration value mismatch')
                _require(isinstance(bounds,list) and len(bounds)==2 and all(_number(x) for x in bounds) and 0<bounds[0]<=d<=bounds[1]<10,'duration bounds do not support repeat')
                _require(e.get('source') in ('video_stream_duration_cross_checked_against_decoded_timestamps','declared_final_frame_interval'),'repeat from inferred endpoint')
                _require(not e.get('protocol_boundary_conflict'),'repeat despite conflicting duration sources')
                _require(verified_timing.get('reliable_for_decision') is True and _number(verified_timing.get('duration_s'))
                         and abs(verified_timing['duration_s']-d)<=1e-9 and verified_timing.get('source')==e.get('source'),
                         'repeat not supported by recomputed source timing evidence')
            if code in ('BLANK_IMAGES_DETECTED','REPEATED_IMAGES_DETECTED'):
                _require(f['check_completed'] is True and f['intervals'] and _native_supported(report),'pixel flag without native observation support')
                if code=='BLANK_IMAGES_DETECTED':
                    scopes=f['technical_evidence'].get('measurement_scopes')
                    _require(isinstance(scopes,list) and scopes and set(scopes)<= {'full_native_frame','full_frame','reviewed_region'},'invalid blank measurement region')
                    if 'reviewed_region' in scopes:_require(report.get('measurement_region',{}).get('status')=='REVIEWED','unreviewed mask caused blank flag')
            if code=='VIDEO_DECODING_FAILED':
                explicit=report.get('error',{}).get('type')=='DecodingFailure' or any(i.get('kind')=='DECODE_ERROR' and i.get('evidence',{}).get('type')=='DecodingFailure' for i in integrity.get('issues',[]))
                _require(explicit,'decoding flag lacks typed decoder failure')
        _require(len(codes)==len(set(codes)), 'duplicate reason messages in '+name)
    _require(all(f in n['checks'] for f in n['flags']),'nurse flag missing corresponding check')
    _require(n['repeat_recommended']==any(f['repeat_recommended'] for f in n['flags']),'inconsistent repeat summary')
    priority={'RECORDING_PROBLEM':0,'QC_UNAVAILABLE':1,'REVIEW_RECORDING':2,'NO_ACTIONABLE_ISSUE_DETECTED':3}
    expected=min((f['action'] for f in n['flags']),key=priority.get) if n['flags'] else 'NO_ACTIONABLE_ISSUE_DETECTED'
    _require(n['status']==expected,'nurse status contradicts findings')
    _require(report['status']=='MEASURED' or n['status']!='NO_ACTIONABLE_ISSUE_DETECTED','failed processing reported as no actionable issue')
    try:
        derived=recording_decision(report,protocol_applies=protocol.get('applies'))
    except (TypeError,ValueError,AttributeError,KeyError,IndexError) as exc:
        raise ValueError('Invalid QC worker report: unable to rederive recording evidence') from exc
    actual_codes={f['reason_code'] for f in n['flags']}
    derived_flags={f['reason_code']:f for f in derived['flags']}
    _require(actual_codes==set(derived_flags),'nurse flags contradict underlying recording evidence')
    for f in n['flags']:
        d=derived_flags[f['reason_code']]
        if f['reason_code'] in MESSAGES:
            _require(f==d,'appearance flag contradicts reproducible measurement evidence')
        _require(f['measured_value']==d['measured_value'] and f['check_completed']==d['check_completed'],
                 'nurse measured value contradicts underlying evidence')
        actual_bounds=[(i['start_frame'],i['end_frame_inclusive']) for i in f['intervals']]
        derived_bounds=[(i['start_frame'],i['end_frame_inclusive']) for i in d['intervals']]
        _require(actual_bounds==derived_bounds,'nurse frame intervals contradict underlying evidence')
        for actual_interval, derived_interval in zip(f['intervals'],d['intervals']):
            for key in ('start_s','end_s_exclusive','duration_s'):
                if derived_interval[key] is not None:
                    _require(_number(actual_interval[key]) and abs(actual_interval[key]-derived_interval[key])<=1e-8,
                             'nurse interval time contradicts available timing evidence')
    preview=report.get('research_preview')
    if preview is not None:
        _require(isinstance(preview,dict) and preview.get('nurse_alerts_enabled') is False,'research preview enabled as nurse alerts')
