"""Opt-in experimental visibility review, not a diagnosis or clinical threshold.

Rules are engineering hypotheses fixed before evaluation. No intensity normalization,
frame subsampling, brightness-derived cropping, or majority-vote scoring is used.
"""
import hashlib
import math
import numpy as np
from .measurements import frame_rows
from .io import digest

RULE_ID = 'visibility-review-v1'
DEFAULT_RULES = {
    'dark_mean_max': 20., 'dark_p95_max': 80., 'dark_coverage_min': .75,
    'bright_mean_min': 200., 'bright_p5_min': 80., 'bright_coverage_min': .25,
    'dip_mean_max': 35., 'dip_p95_max': 120., 'dip_coverage_min': .50,
    'rise_mean_min': 160., 'rise_p5_min': 40., 'rise_coverage_min': .10,
    'persistent_min_seconds': 1., 'change_min_seconds': .2,
    'relative_z': 3., 'relative_scale_floor': 5.,
}
MESSAGES = {
    'IMAGE_VERY_DARK_REVIEW': 'Image appears too dark. Check gain and image visibility. Repeat if the problem persists.',
    'IMAGE_VERY_BRIGHT_REVIEW': 'Image appears too bright. Check gain and image visibility. Repeat if the problem persists.',
}
KEYS = ('frame_index','start_s','end_s_exclusive','mean','median','p5','p95',
        'near_black_fraction','near_white_fraction')
LIMITATIONS = [
    'Experimental review trigger, not a confirmed technical failure or clinically validated threshold.',
    'Dark anatomy, fluid, shadowing, gain, compression and overlays can mimic or conceal these findings.',
    'Does not identify a gain error, probe-contact failure, or clinical inadequacy; repeat is a human decision.',
]


def rules(config):
    override = config.appearance_review_rules
    if not isinstance(override,dict) or not override.keys() <= DEFAULT_RULES.keys():
        raise ValueError('Unknown appearance_review_rules key')
    result = {**DEFAULT_RULES, **override}
    for k,v in result.items():
        if type(v) not in (int,float) or not math.isfinite(v):
            raise ValueError('Appearance rules must be finite numeric values')
        if 'coverage' in k:
            if not 0 < v <= 1: raise ValueError('Appearance coverage must be in (0,1]')
        elif 'seconds' in k or k in ('relative_z','relative_scale_floor'):
            if v <= 0: raise ValueError('Appearance time/relative settings must be positive')
        elif not 0 <= v <= 255: raise ValueError('Appearance intensity must be in [0,255]')
    if (result['dark_mean_max'] > result['dip_mean_max'] or result['dark_p95_max'] > result['dip_p95_max']
            or result['dark_coverage_min'] < result['dip_coverage_min']
            or result['bright_mean_min'] < result['rise_mean_min'] or result['bright_p5_min'] < result['rise_p5_min']
            or result['bright_coverage_min'] < result['rise_coverage_min']
            or result['dip_mean_max'] >= result['rise_mean_min']):
        raise ValueError('Appearance strong/relative gates must be consistently ordered and nonoverlapping')
    return result


def _support(frames, report, config):
    """A fixed explicit field; never infer its geometry from the dark event."""
    existing=report.get('measurement_region',{})
    if existing.get('status')=='REVIEWED':
        return 'reviewed_region',None,{'status':'REVIEWED','source':existing}
    if config.reviewed_mask is not None:
        return None,None,{'status':'UNAVAILABLE','reason':'Explicit reviewed region was not verified; no alternative region or full-frame fallback permitted','source':existing}
    entry=config.appearance_review_region
    if entry is not None:
        # Invalid explicit regions NEVER fall back to full-frame or another mask.
        try:
            if not isinstance(entry,dict) or not isinstance(entry.get('source'),str) or not entry['source'].strip() or entry.get('status')!='UNREVIEWED_FIXED':
                raise ValueError('Fixed region needs source and status=UNREVIEWED_FIXED')
            if config.appearance_allow_unreviewed_region is not True:
                raise ValueError('Unreviewed fixed-region use was not explicitly enabled')
            if entry.get('shape_hw')!=list(frames.shape[1:]):raise ValueError('Fixed-region geometry mismatch')
            source=report['metadata'].get('source_sha256')
            if not source or entry.get('recording_sha256')!=source:raise ValueError('Fixed-region recording identity mismatch')
            if digest(entry['mask_path'])!=entry['mask_sha256']:raise ValueError('Fixed-region file hash mismatch')
            m=np.load(entry['mask_path'],allow_pickle=False)
            if m.shape!=frames.shape[1:] or not np.isin(m,[0,1]).all() or not m.any():raise ValueError('Invalid fixed-region mask')
            return 'experimental_fixed_region',m.astype(bool),{'status':'UNREVIEWED_FIXED','source':entry,
                'area_fraction':float(m.mean()),'mask_array_sha256':hashlib.sha256(m.astype(bool).tobytes()).hexdigest()}
        except (OSError,ValueError,KeyError,TypeError) as exc:
            return None,None,{'status':'UNAVAILABLE','reason':str(exc)}
    if config.appearance_allow_full_frame is True:
        return 'full_frame',None,{'status':'FULL_FRAME_FALLBACK','reason':'Explicitly permitted; borders and overlays are not excluded'}
    return None,None,{'status':'UNAVAILABLE','reason':'No reviewed field or explicitly authorized fixed region/full-frame fallback'}


def prepare(frames, report, config):
    out={'schema_version':'1.0','enabled':config.appearance_review_enabled,'status':'DISABLED',
         'rule_id':RULE_ID,'events':[],'limitations':list(LIMITATIONS)}
    if not config.appearance_review_enabled:return out
    if config.appearance_darkness_method!='hybrid_v1':
        out['darkness_method']=config.appearance_darkness_method
    if config.appearance_brightness_method!='hybrid_v1':
        out['brightness_method']=config.appearance_brightness_method
    out.update(status='UNAVAILABLE',rules=rules(config),pixel_cutoffs={
        'near_black_le':config.near_black_le,'near_white_ge':config.near_white_ge},
        observations=[],scope=None,region={'status':'UNAVAILABLE'},
        rule_provenance='Engineering hypotheses fixed before pilot; configurable and not clinically calibrated')
    if report['status']!='MEASURED':
        out['reason']='Complete decoding required';return out
    scope,mask,region=_support(frames,report,config)
    out.update(scope=scope,region=region)
    if scope is None:out['reason']=region['reason'];return out
    if scope=='experimental_fixed_region':
        rows=frame_rows(frames,config,mask)
        base=report['frame_measurements']['full_frame']
        for row,t in zip(rows,base):row.update(start_s=t['start_s'],end_s_exclusive=t['end_s_exclusive'])
    else:rows=report['frame_measurements'][scope]
    out['observations']=[{k:r[k] for k in KEYS} for r in rows]
    # Exact blank observations already have a more specific factual review message.
    from .nurse import _pixel_observations
    out['exact_blank_intervals']=_pixel_observations(report)[1]
    return evaluate(out,report,config)


def evaluate(payload, report, config):
    """Reproducible rule evaluator; retained observations survive CLI frame stripping."""
    out=dict(payload);out['events']=[]
    if not config.appearance_review_enabled:
        out.update(enabled=False,status='DISABLED');return out
    out['enabled']=True
    if out.get('darkness_method','hybrid_v1')!=config.appearance_darkness_method:
        raise ValueError('Darkness method disagrees with effective configuration')
    if out.get('brightness_method','hybrid_v1')!=config.appearance_brightness_method:
        raise ValueError('Brightness method disagrees with effective configuration')
    cfg=rules(config)
    if out.get('rules')!=cfg or out.get('pixel_cutoffs')!={'near_black_le':config.near_black_le,'near_white_ge':config.near_white_ge}:
        raise ValueError('Appearance rules disagree with effective configuration')
    if out.get('scope') is None:return out
    rows=out.get('observations',[]);integrity=report.get('recording_integrity',{})
    if report.get('status')!='MEASURED' or integrity.get('timestamp_status')!='ORDERED' or integrity.get('issues'):
        out.update(status='UNAVAILABLE',reason='Complete decoding and ordered timing without gaps required; no nominal-FPS fallback');return out
    if len(rows)!=integrity.get('decoded_frames') or not rows:
        raise ValueError('Appearance observation count mismatch')
    for i,row in enumerate(rows):
        if set(row)!=set(KEYS) or row['frame_index']!=i:raise ValueError('Appearance observation order/fields invalid')
        for k in KEYS[1:]:
            if type(row[k]) not in (int,float) or not math.isfinite(row[k]):raise ValueError('Invalid appearance observation')
        if any(not 0<=row[k]<=255 for k in ('mean','median','p5','p95')) or not row['p5']<=row['median']<=row['p95']:
            raise ValueError('Invalid appearance intensity/percentile order')
        if any(not 0<=row[k]<=1 for k in ('near_black_fraction','near_white_fraction')):raise ValueError('Invalid appearance coverage')
        if row['start_s']<0 or row['end_s_exclusive']<=row['start_s'] or i and abs(row['start_s']-rows[i-1]['end_s_exclusive'])>1e-8:
            raise ValueError('Appearance timestamps must be positive contiguous display intervals')
    if abs(rows[0]['start_s'])>1e-8 or abs(rows[-1]['end_s_exclusive']-integrity['duration_s'])>1e-8:
        raise ValueError('Appearance extent disagrees with recording duration')
    mean=np.array([r['mean'] for r in rows]);center=float(np.median(mean))
    scale=max(1.4826*float(np.median(np.abs(mean-center))),cfg['relative_scale_floor'])
    z=(mean-center)/scale
    out.update(status='EXPERIMENTAL',reference={'median_mean':center,'robust_scale':scale},
               timestamp_endpoint_estimated=integrity.get('final_frame_duration_estimated',True))
    out.pop('reason',None)
    from .temporal import groups
    blank={i for e in out.get('exact_blank_intervals',[]) for i in range(e['start_frame'],e['end_frame_inclusive']+1)}
    for kind,code in [('dark','IMAGE_VERY_DARK_REVIEW'),('bright','IMAGE_VERY_BRIGHT_REVIEW')]:
        if kind=='dark':
            strong=[r['mean']<=cfg['dark_mean_max'] and r['p95']<=cfg['dark_p95_max'] and
                    (config.appearance_darkness_method=='intensity_persistence_v1' or r['near_black_fraction']>=cfg['dark_coverage_min']) for r in rows]
            change=[r['mean']<=cfg['dip_mean_max'] and r['p95']<=cfg['dip_p95_max'] and r['near_black_fraction']>=cfg['dip_coverage_min'] and z[i]<=-cfg['relative_z'] for i,r in enumerate(rows)]
        else:
            endpoint_optional=config.appearance_brightness_method=='intensity_hybrid_v1'
            strong=[r['mean']>=cfg['bright_mean_min'] and r['p5']>=cfg['bright_p5_min'] and (endpoint_optional or r['near_white_fraction']>=cfg['bright_coverage_min']) for r in rows]
            change=[r['mean']>=cfg['rise_mean_min'] and r['p5']>=cfg['rise_p5_min'] and (endpoint_optional or r['near_white_fraction']>=cfg['rise_coverage_min']) and z[i]>=cfg['relative_z'] for i,r in enumerate(rows)]
        accepted=np.zeros(len(rows),dtype=bool);branches=[set() for _ in rows]
        persistent_name=('persistent_intensity_without_endpoint_coverage' if kind=='dark' and config.appearance_darkness_method=='intensity_persistence_v1' else 'persistent_absolute')
        change_name='relative_and_absolute'
        if kind=='bright' and config.appearance_brightness_method=='intensity_hybrid_v1':
            persistent_name='persistent_intensity_without_endpoint_coverage'
            change_name='relative_and_absolute_without_endpoint_coverage'
        for name,flags,seconds in [(persistent_name,strong,cfg['persistent_min_seconds']),(change_name,change,cfg['change_min_seconds'])]:
            if kind=='dark':flags=[v and i not in blank for i,v in enumerate(flags)]
            for g in groups(flags):
                a,b=int(g[0]),int(g[-1]);duration=rows[b]['end_s_exclusive']-rows[a]['start_s']
                # Never let an inferred final display hold establish minimum persistence.
                proven=duration-(rows[b]['end_s_exclusive']-rows[b]['start_s'] if b==len(rows)-1 and out['timestamp_endpoint_estimated'] else 0)
                if proven+1e-9>=seconds:
                    accepted[g]=True
                    for i in g:branches[i].add(name)
        for g in groups(accepted):
            a,b=int(g[0]),int(g[-1]);dt=rows[b]['end_s_exclusive']-rows[a]['start_s']
            interval={'start_frame':a,'end_frame_inclusive':b,'start_s':rows[a]['start_s'],
                      'end_s_exclusive':rows[b]['end_s_exclusive'],'duration_s':dt}
            out['events'].append({'reason_code':code,'interval':interval,
                'fraction_of_recording_time':dt/integrity['duration_s'],
                'branches':sorted(set().union(*(branches[i] for i in g))),
                'measurement_ranges':{k:{'min':min(rows[i][k] for i in g),'max':max(rows[i][k] for i in g)} for k in KEYS[3:]},
                'relative_score_range':[float(z[g].min()),float(z[g].max())],
                'validation_status':'EXPERIMENTAL_UNVALIDATED','cause':'UNKNOWN'})
    return out


def findings(report):
    """Return strictly REVIEW findings, including enough evidence for human review."""
    from .config import QCConfig
    cfg=QCConfig(**report.get('effective_research_settings',{})).validate()
    if not cfg.appearance_review_enabled:return [],None
    payload=report.get('appearance_review')
    if not isinstance(payload,dict):raise ValueError('Missing opted-in appearance assessment')
    from .nurse import _pixel_observations
    measured_blank=_pixel_observations(report)[1]
    bounds=lambda entries:[(e['start_frame'],e['end_frame_inclusive']) for e in entries]
    if payload.get('scope') is not None and bounds(payload.get('exact_blank_intervals',[]))!=bounds(measured_blank):
        raise ValueError('Appearance blank suppression contradicts native pixel evidence')
    result=evaluate(payload,report,cfg)
    scope=result.get('scope');status=result.get('region',{}).get('status')
    if scope not in (None,'full_frame','experimental_fixed_region','reviewed_region'):
        raise ValueError('Unknown appearance measurement scope')
    if scope=='full_frame' and not cfg.appearance_allow_full_frame:raise ValueError('Full-frame appearance not authorized')
    if cfg.reviewed_mask is not None and scope not in (None,'reviewed_region'):
        raise ValueError('Explicit reviewed region was not verified; alternative scope is not authorized')
    if scope=='experimental_fixed_region' and (not cfg.appearance_allow_unreviewed_region or result['region'].get('source')!=cfg.appearance_review_region):raise ValueError('Fixed region not authorized')
    if scope=='reviewed_region' and report.get('measurement_region',{}).get('status')!='REVIEWED':raise ValueError('Region was not reviewed')
    expected_status={'full_frame':'FULL_FRAME_FALLBACK','experimental_fixed_region':'UNREVIEWED_FIXED','reviewed_region':'REVIEWED'}
    if scope is not None and status!=expected_status[scope]:raise ValueError('Appearance region status mismatch')
    if scope in report.get('frame_measurements',{}):
        expected=[{k:r[k] for k in KEYS} for r in report['frame_measurements'][scope]]
        if expected!=result['observations']:raise ValueError('Appearance observations differ from measured frames')
    flags=[]
    for code,message in MESSAGES.items():
        es=[e for e in result['events'] if e['reason_code']==code]
        if not es:continue
        intervals=[e['interval'] for e in es]
        limits=list(LIMITATIONS)
        if status!='REVIEWED':limits.append('Measurement region is '+str(status)+'; its ultrasound coverage is not validated.')
        if result.get('timestamp_endpoint_estimated'):limits.append('Final frame end is estimated; estimated tail was excluded when testing minimum persistence.')
        flags.append({'reason_code':code,'message':message,'action':'REVIEW_RECORDING',
            'check_completed':True,'measured_value':sum(e['duration_s'] for e in intervals),
            'interval':intervals[0] if len(intervals)==1 else None,'intervals':intervals,
            'repeat_recommended':False,'limitations':limits,
            'technical_evidence':{'validation_status':'EXPERIMENTAL_UNVALIDATED','uncertainty':'Cause and clinical significance unknown',
                'units':'affected display seconds','scope':scope,'region_status':status,'rule_id':RULE_ID,
                'decoder_profile':report.get('metadata',{}).get('decoder_profile'),
                'intensity_processing':report.get('metadata',{}).get('intensity_processing'),
                'rules':result['rules'],'pixel_cutoffs':result['pixel_cutoffs'],'reference':result['reference'],
                'events':es,'fraction_of_recording_time':sum(e['fraction_of_recording_time'] for e in es)}})
        if code=='IMAGE_VERY_DARK_REVIEW' and cfg.appearance_darkness_method=='intensity_persistence_v1':
            flags[-1]['technical_evidence'].update(darkness_method=cfg.appearance_darkness_method,
                darkness_rule_id='dark-intensity-persistence-v1',
                persistent_coverage_role='Descriptive only; dark_coverage_min is not used in this mode. Short-change coverage gate remains active.')
            flags[-1]['limitations'].append('Experimental intensity-persistence option; sustained dark anatomy can satisfy mean/P95 gates. Near-black coverage is evidence, not a persistent-event requirement.')
        if code=='IMAGE_VERY_BRIGHT_REVIEW' and cfg.appearance_brightness_method=='intensity_hybrid_v1':
            flags[-1]['technical_evidence'].update(brightness_method=cfg.appearance_brightness_method,
                brightness_rule_id='bright-intensity-hybrid-v1',
                coverage_role='Descriptive only; bright_coverage_min and rise_coverage_min are not used in this mode.')
            flags[-1]['limitations'].append('Experimental intensity hybrid: bright tissue can meet these gates. Black borders can prevent mean/P5 gates; sustained brightness below persistent gates can be missed. No verified ultrasound field is inferred.')
    return flags,result
