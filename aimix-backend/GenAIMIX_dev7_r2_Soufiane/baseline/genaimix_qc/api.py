"""One research API for files or caller-decoded grayscale arrays."""
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import platform

import cv2
import numpy as np
import pydicom
from .config import QCConfig
from .io import decoded, Unsupported
from .measurements import choose_region, frame_rows, summarize
from .temporal import timing, assess
from .sampling import matched_lag_motion, common_scale_gradient
from ._version import __version__, SCHEMA_VERSION
from .evidence import evidence_summary, error_report
from .nurse import recording_decision, research_preview
from ._historical import vscan_mp4_qc as historical


def clean(value):
    if isinstance(value,(bool,np.bool_)): return bool(value)
    if isinstance(value,dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)): return [clean(v) for v in value]
    if isinstance(value,(float,np.floating)): return float(value) if np.isfinite(value) else None
    if isinstance(value,(int,np.integer)): return int(value)
    if isinstance(value,Path): return str(value)
    return value


def configuration(metadata):
    observed={k:metadata.get(k) for k in ['format','manufacturer','device','software_versions','app_version','preset','gain','width','height','nominal_fps','codec','transfer_syntax','decoder_profile','intensity_processing','native_or_converted']}
    observed['reported_acquisition']=metadata.get('reported_acquisition',{})
    fingerprint=hashlib.sha256(json.dumps(clean(observed),sort_keys=True).encode()).hexdigest()
    return {'id':fingerprint,'fields':observed,'status':'UNKNOWN_UNVALIDATED',
            'note':'Device labels and reported versions do not establish cross-configuration performance. Unknown fields are retained, not inferred.'}


def _measure(frames, starts, metadata, decode_error, tail, config):
    frames=np.asarray(frames)
    if frames.ndim!=3 or len(frames)<1 or min(frames.shape[1:])<2:
        raise Unsupported('Expected grayscale [T,H,W], with nonempty frames >=2x2')
    for f in frames:
        if not np.issubdtype(f.dtype,np.number) or not np.isfinite(f).all() or f.min()<0 or f.max()>255:
            raise Unsupported('Expected finite decoded 0–255 pixels; other scales require an explicit supported decoder')
    metadata.update(width=int(frames.shape[2]),height=int(frames.shape[1]),decoded_frames=len(frames))
    profile=configuration(metadata)
    for candidate in config.calibration_profiles:
        if candidate.get('configuration_id')==profile['id']:
            if not candidate.get('source'):raise ValueError('Calibration profile requires evidence source')
            allowed={'darkness_fraction_min','darkness_min_seconds','near_identical_mae_max','freeze_min_seconds','absolute_rule_region'}
            rules=candidate.get('rules',{})
            if not rules.keys()<=allowed:raise ValueError('Unsupported calibration rule fields')
            config=replace(config,**rules,experimental_rule_source=candidate['source']).validate()
            profile.update(status='USER_SUPPLIED_CALIBRATION_UNVERIFIED',profile=candidate)
            break
    starts,ends,integrity=timing(starts,len(frames),metadata,decode_error,config,tail)
    result={'schema_version':SCHEMA_VERSION,'package_version':__version__,'status':'PARTIAL' if integrity['status']=='ERROR' else 'MEASURED',
            'clinical_status':'UNKNOWN','clinical_pass_fail_enabled':False,'automatic_repeat_sweep':False,
            'metadata':metadata,'configuration':profile,'effective_research_settings':config.to_dict(),
            'recording_integrity':integrity,'technical_image_quality':{},'temporal_quality':{},'frame_measurements':{},
            'runtime':{'python':platform.python_version(),'numpy':np.__version__,'opencv':cv2.__version__,'pydicom':pydicom.__version__},
            'limitations':['Offline analysis; whole-video relative statistics are not a validated streaming detector.',
                           'Pixel findings do not establish defect cause, clinical adequacy or sweep completeness.',
                           'Appearance rules are unvalidated; review messages require explicit supervised opt-in; clinical PASS/FAIL remains disabled.']}
    if len(frames)<2 or integrity['status']=='ERROR':
        result['historical_baseline']={'status':'UNAVAILABLE','reason':'Historical baseline requires >=2 frames and a complete matching frame count'}
    else:
        result['historical_baseline']={'status':'REPRODUCED_DEFINITIONS','scope':'full_frame',
              'metrics':historical.compute_metrics(iter(frames),len(frames)),
              'thresholds_applied':False,'definition':'Unmodified historical vscan compute_metrics, same five Lumify formulas; 20 sampled frames, all adjacent differences',
              'module_sha256':hashlib.sha256(Path(historical.__file__).read_bytes()).hexdigest()}
    mask,mask_info=choose_region(frames,metadata,config)
    result['measurement_region']=mask_info
    scopes={'full_frame':None}
    if mask is not None:scopes['reviewed_region' if mask_info['status']=='REVIEWED' else 'unapproved_region']=mask
    exact=[False]+[bool(np.array_equal(frames[i],frames[i-1])) for i in range(1,len(frames))]
    result['recording_integrity']['exact_duplicate_pairs']=sum(exact)
    for scope,support in scopes.items():
        rows=frame_rows(frames,config,support)
        result['technical_image_quality'][scope]={'summary':summarize(rows),
            'common_scale_gradient':common_scale_gradient(frames,config,support),
            'note':'Gradient magnitude is an edge/detail proxy, NOT a validated blur score; region metrics have no historical cutoffs'}
        result['temporal_quality'][scope]=assess(rows,starts,ends,scope,config,exact if scope=='full_frame' else None)
        result['temporal_quality'][scope]['matched_lag_motion']=matched_lag_motion(frames,starts,integrity,config,support)
        for i,row in enumerate(rows):
            row.update(start_s=float(starts[i]) if ends is not None else None,
                       end_s_exclusive=float(ends[i]) if ends is not None else None)
        result['frame_measurements'][scope]=rows
    result['recording_integrity']['exact_duplicate_intervals']=[e for e in result['temporal_quality']['full_frame']['events'] if e['type']=='exact_duplicate_sequence']
    from .appearance import prepare
    if config.appearance_review_enabled:
        result['appearance_review']=prepare(frames,result,config)
    result['evidence_summary']=evidence_summary(result)
    result['nurse_decision']=recording_decision(result)
    result['research_preview']=research_preview(result)
    return clean(result)


def analyze(source, config=None, *, timestamps=None, acquisition=None):
    """Analyze MP4/DICOM path OR decoded grayscale [T,H,W] without a second decode.

    Array inputs must use the documented decoded 0–255 scale. Pass playback
    timestamps explicitly; missing timing remains unknown. acquisition is reported
    provenance, never inferred from pixels. Clinical decisions are always disabled.
    """
    stage='configuration'
    try:
        config = QCConfig(**config) if isinstance(config,dict) else config or QCConfig()
        config.validate()
        if isinstance(source,(str,Path)):
            stage='read_decode'
            with decoded(source,config) as (frames,starts,metadata,error,tail):
                stage='measurement'
                metadata['reported_acquisition']=acquisition or {}
                return _measure(frames,starts,metadata,error,tail,config)
        frames=np.asarray(source)
        stage='measurement'
        supplied=acquisition or {}
        metadata={'format':'ARRAY','decoder_profile':'caller_supplied_grayscale','intensity_processing':'Caller declares decoded 0–255 scale; no normalization',
                  'declared_frames':supplied.get('declared_frames'), 'nominal_fps':supplied.get('nominal_fps'),
                  'timestamps_source':'Caller-provided playback timestamps' if timestamps is not None else 'UNKNOWN',
                  'reported_acquisition':supplied}
        return _measure(frames,[] if timestamps is None else timestamps,metadata,None,None,config)
    except Exception as exc:
        status='UNSUPPORTED' if isinstance(exc,Unsupported) else 'ERROR'
        applies = config.recording_protocol_applies if isinstance(config, QCConfig) and (config.recording_protocol_applies is None or type(config.recording_protocol_applies) is bool) else None
        return error_report(exc,status,stage,protocol_applies=applies)
