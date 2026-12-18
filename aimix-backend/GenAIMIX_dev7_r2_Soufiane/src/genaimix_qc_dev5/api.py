"""Dev7: additive automatic-region measurements and explicit research preview.

Authorized recording/nurse decisions remain the frozen dev6 adapter's output.
No automatic mask is supplied as reviewed_mask to that adapter.
"""
from pathlib import Path
from copy import deepcopy
import os
import hashlib
import numpy as np
from genaimix_qc import QCConfig
from genaimix_qc.api import analyze as baseline_analyze, _measure, clean
from genaimix_qc.io import decoded, Unsupported
from genaimix_qc.evidence import error_report
from genaimix_qc.measurements import frame_rows, summarize, choose_region
from genaimix_qc.temporal import assess
from genaimix_qc.sampling import matched_lag_motion
from . import _dev6_api as legacy
from ._dev6_api import _configuration, _observations, _group, _deduplicate_against_objective
from .region import reviewed_region_binding
from .cone import detect, encode_mask, decode_mask
from .preview import build
from .engine import ISSUES

VERSION='0.2.3.dev7'

# GENAIMIX_QC_SKIP_RESEARCH_PREVIEW=1 skips the research-only additions of dev7: the automatic fan detection,
# the second full set of per-frame measurements inside it, and the experimental preview cards. The authorized
# output (objective recording flags, assessment notices, dev6 nurse review, baseline report) comes from the dev6
# adapter and is not affected. The worker child inherits the variable and verify_report reads the same one, so
# both sides rebuild the same (skipped) extension.
SKIP_RESEARCH_PREVIEW_REASON='Research preview skipped by host setting (GENAIMIX_QC_SKIP_RESEARCH_PREVIEW=1)'


def research_preview_skipped():
    return os.environ.get('GENAIMIX_QC_SKIP_RESEARCH_PREVIEW','').strip().lower() in ('1','true','yes')


def _skipped_preview():
    return {'schema_version':'1.0','status':'SKIPPED','label':'Experimental QC',
            'authorized_clinical_warning':False,'automatic_repeat':False,'repeat_recommended':False,
            'findings':[],'cards':[],'assessments':[],'reason':SKIP_RESEARCH_PREVIEW_REASON}


def _empty(reason):
    return ({'status':'UNAVAILABLE','reliability':'INSUFFICIENT_EVIDENCE',
             'review_status':'UNREVIEWED','eligible_for_authorized_nurse_review':False,
             'mask':None,'reasons':[reason]},
            {'status':'UNAVAILABLE','reason':reason})


def _region_measurements(frames, report):
    if research_preview_skipped():return _empty(SKIP_RESEARCH_PREVIEW_REASON)
    if report.get('status')!='MEASURED':return _empty('Complete decoded recording required for automatic-region assessment')
    config=QCConfig(**report['effective_research_settings'])
    binding=reviewed_region_binding(report)
    if binding['verified']:
        mask,info=choose_region(frames,report['metadata'],config)
        if mask is None:return _empty('Reviewed mask failed re-verification')
        cone={'status':'REVIEWED','reliability':'SOURCE_BOUND_USER_REVIEW',
              'review_status':'REVIEWED','eligible_for_authorized_nurse_review':True,
              'mask':encode_mask(mask),'source_sha256':report['metadata'].get('source_sha256'),
              'reasons':['Existing source-bound fixed reviewed mask retained; no automatic approval'],
              'limitations':['Mask review is not clinical threshold validation.']}
        scope='reviewed_region'
    elif config.reviewed_mask:
        return _empty('Explicit reviewed mask invalid: no automatic-region substitution')
    else:
        mask,cone=detect(frames,report['metadata'].get('source_sha256'))
        scope='automatic_region'
    if mask is None:return cone,{'status':'UNAVAILABLE','reason':'; '.join(cone['reasons'])}
    rows=frame_rows(frames,config,mask)
    full=report['frame_measurements']['full_frame']
    for a,b in zip(rows,full):a.update(start_s=b['start_s'],end_s_exclusive=b['end_s_exclusive'])
    starts=np.array([r['start_s'] if r['start_s'] is not None else np.nan for r in rows])
    ends=np.array([r['end_s_exclusive'] for r in rows]) if all(r['end_s_exclusive'] is not None for r in rows) else None
    temporal=assess(rows,starts,ends,scope,config)
    temporal['matched_lag_motion']=matched_lag_motion(frames,starts,report['recording_integrity'],config,mask)
    indices=np.linspace(0,len(rows)-1,min(20,len(rows)),dtype=int)
    arr=lambda key:np.array([rows[i][key] for i in indices],dtype=np.float32)
    grad=arr('gradient_detail_proxy')
    metrics={'dyn_median':float(np.median(arr('contrast'))),
             'var_p10':float(np.percentile(arr('variance'),10)),
             'grad_p10':float(np.percentile(grad,10)) if np.isfinite(grad).all() else None,
             'diff_mean':float(np.array([r['adjacent_frame_mae'] for r in rows[1:]],dtype=np.float32).mean()) if len(rows)>1 else None}
    return cone,{'status':'MEASURED','scope':scope,'validation_status':'EXPERIMENTAL_UNVALIDATED',
                 'metrics':metrics,'summary':summarize(rows),'frame_measurements':rows,
                 'temporal_quality':temporal,'sample_indices':indices.tolist(),
                 'thresholds_applied':False,
                 'definition':'Same sampled aggregation and native pixel formulas; fixed region; interior neighbour pairs only. No historical region thresholds.',
                 'mask_sha256':cone['mask']['sha256']}


def from_report(report, experimental=None, *, region_extension=None):
    """Trusted cached report adapter; without frames no automatic cone is invented."""
    out=legacy.from_report(report,experimental)
    out.update(schema_version='1.2',experimental_package_version=VERSION)
    cone,measurements=_empty('Decoded frames unavailable to cached-report adapter') if region_extension is None else deepcopy(region_extension)
    if research_preview_skipped():
        cone,measurements=_empty(SKIP_RESEARCH_PREVIEW_REASON)
        out.update(cone_assessment=cone,region_measurements=measurements,experimental_preview=_skipped_preview())
        return clean(out)
    try:
        preview=build(report,cone,measurements)
    except Exception as exc:
        cone,measurements=_empty('Region/preview processing unavailable: '+type(exc).__name__)
        preview={'schema_version':'1.0','status':'UNAVAILABLE','label':'Experimental QC',
                 'authorized_clinical_warning':False,'automatic_repeat':False,'repeat_recommended':False,
                 'findings':[],'cards':[],'assessments':[],
                 'error':{'type':type(exc).__name__,'message':str(exc)}}
    out.update(cone_assessment=cone,region_measurements=measurements,experimental_preview=preview)
    return clean(out)


def analyze(source, baseline_config=None, experimental=None, *, timestamps=None, acquisition=None):
    """Decode once. Native objective checks, dev6 gate and repeat policy unchanged."""
    stage='configuration';config=None
    try:
        config=QCConfig(**baseline_config) if isinstance(baseline_config,dict) else baseline_config or QCConfig()
        config.validate()
        if isinstance(source,(str,Path)):
            stage='read_decode'
            with decoded(source,config) as (frames,starts,metadata,error,tail):
                stage='measurement';metadata['reported_acquisition']=acquisition or {}
                report=_measure(frames,starts,metadata,error,tail,config)
                try:extension=_region_measurements(frames,report)
                except Exception as exc:extension=_empty('Automatic-region computation failed: '+type(exc).__name__)
                return from_report(report,experimental,region_extension=extension)
        report=baseline_analyze(source,config,timestamps=timestamps,acquisition=acquisition)
        try:extension=_region_measurements(np.asarray(source),report)
        except Exception as exc:extension=_empty('Automatic-region computation failed: '+type(exc).__name__)
        return from_report(report,experimental,region_extension=extension)
    except Exception as exc:
        applies=config.recording_protocol_applies if isinstance(config,QCConfig) else None
        report=error_report(exc,'UNSUPPORTED' if isinstance(exc,Unsupported) else 'ERROR',stage,
                            protocol_applies=applies if type(applies) is bool else None)
        return from_report(report,experimental)


def verify_report(result, experimental=None):
    """Worker rechecks frozen decisions and recomputes previews from bound rows.

    This is a local-worker consistency check, not authentication of untrusted JSON.
    Native pixels are not decoded again. Measurement truth still depends on the
    trusted decoder child, just as for the retained baseline report.
    """
    base=result['baseline'];legacy_expected=legacy.from_report(base,experimental)
    for key,value in legacy_expected.items():
        if key not in ('schema_version','experimental_package_version') and result.get(key)!=value:
            raise ValueError('Dev6 decision regression or altered worker output: '+key)
    cone=result['cone_assessment'];m=result['region_measurements']
    if m.get('status')=='MEASURED':
        mask=decode_mask(cone['mask'])
        meta=base['metadata']; full=base['frame_measurements']['full_frame']; rows=m['frame_measurements']
        if mask.shape!=(meta['height'],meta['width']) or not mask.any() or cone.get('source_sha256')!=meta.get('source_sha256'):
            raise ValueError('Region/source geometry binding mismatch')
        if m['mask_sha256']!=cone['mask']['sha256'] or len(rows)!=len(full):raise ValueError('Region count/checksum mismatch')
        for i,(a,b) in enumerate(zip(rows,full)):
            if a['frame_index']!=i or any(a.get(k)!=b.get(k) for k in ('start_s','end_s_exclusive')):
                raise ValueError('Region row/time mismatch')
        if m['scope']=='automatic_region' and (cone['review_status']!='UNREVIEWED' or cone['eligible_for_authorized_nurse_review'] is not False):
            raise ValueError('Automatic region cannot be approved')
    if result!=from_report(base,experimental,region_extension=(cone,m)):
        raise ValueError('Research preview/configuration mismatch')
    if result['automatic_repeat_sweep'] or result['clinical_pass_fail_enabled']:
        raise ValueError('Clinical/automatic action forbidden')
    return True
