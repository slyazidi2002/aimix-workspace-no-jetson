"""Experimental candidates; measurements never establish clinical adequacy.

The existing dev4 evaluator is called for appearance baselines. Region approval
and nurse-facing opt-in belong to the outer adapter, not this research evaluator.
"""
import math
import numpy as np
from scipy.stats import rankdata
from genaimix_qc import QCConfig
from genaimix_qc.appearance import evaluate as dev4_evaluate, DEFAULT_RULES, KEYS
from genaimix_qc.temporal import relative as dev4_relative

ISSUES = ('darkness', 'brightness', 'contrast', 'texture', 'detail',
          'low_change', 'rapid_change', 'irregular_change')
DEFAULT_SETTINGS = {'relative_z': 3., 'minimum_seconds': .2,
                    'brightness_scale_floor': 5., 'timing_gap_factor': 3.}
LIMITATIONS = [
    'Experimental measurement comparison, not a confirmed defect or calibrated probability.',
    'Within-recording scores cannot establish adequacy of an abnormal whole recording.',
    'Region status is unverified unless supplied and verified by the caller; no automatic mask approval.',
    'Correlated intensity, contrast and detail measurements are not independent confirmation.',
]


def groups(flags):
    f = np.asarray(flags, dtype=bool)
    edges = np.diff(np.r_[False, f, False].astype(np.int8))
    return [np.arange(a, b) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def event_list(flags, rows):
    return [{'start_frame': int(g[0]), 'end_frame_inclusive': int(g[-1]),
             'start_s': float(rows[g[0]]['start_s']),
             'end_s_exclusive': float(rows[g[-1]]['end_s_exclusive']),
             'duration_s': float(rows[g[-1]]['end_s_exclusive'] - rows[g[0]]['start_s'])}
            for g in groups(flags)]


def event_mask(events, n):
    out = np.zeros(n, bool)
    for e in events:
        out[e['start_frame']:e['end_frame_inclusive'] + 1] = True
    return out


def persist(flags, rows, minimum, final_estimated):
    out = np.zeros(len(rows), bool)
    for g in groups(flags):
        a, b = int(g[0]), int(g[-1])
        duration = rows[b]['end_s_exclusive'] - rows[a]['start_s']
        if final_estimated and b == len(rows) - 1:
            duration -= rows[b]['end_s_exclusive'] - rows[b]['start_s']
        if duration + 1e-9 >= minimum:
            out[g] = True
    return out


def zscores(values):
    x = np.asarray(values, dtype=float)
    valid = np.isfinite(x)
    out = np.full(len(x), np.nan)
    if valid.sum() < 3:
        return out, {'status': 'UNAVAILABLE', 'reason': 'At least three measured values required'}
    center = float(np.median(x[valid]))
    mad = float(np.median(np.abs(x[valid] - center)))
    scale = 1.4826 * mad
    if scale <= 0:
        return out, {'status': 'UNAVAILABLE', 'reason': 'Zero reference MAD', 'median': center, 'mad': mad}
    out[valid] = (x[valid] - center) / scale
    return out, {'status': 'EXPERIMENTAL', 'median': center, 'mad': mad, 'scale': scale,
                 'measured_frames': int(valid.sum()), 'missing_frames': int((~valid).sum())}


def ranks(values, high=False):
    x = np.asarray(values, dtype=float)
    valid = np.isfinite(x)
    out = np.full(len(x), np.nan)
    if valid.any():
        r = (rankdata(x[valid], method='average') - 1) / max(int(valid.sum()) - 1, 1)
        out[valid] = r if high else 1 - r
    return {'status': 'DESCRIPTIVE_NO_BINARY_DECISION' if valid.any() else 'UNAVAILABLE',
            'scores': [float(v) if np.isfinite(v) else None for v in out],
            'meaning': 'Relative within-recording rank; no threshold-free binary quality judgment'}


def unavailable(reason):
    return {'status': 'UNAVAILABLE', 'events': [], 'rule': None, 'reason': reason}


def method(flags, rows, rule, *, reference=None):
    out = {'status': 'EXPERIMENTAL', 'events': event_list(flags, rows), 'rule': rule,
           'clinical_validation': 'NONE'}
    if reference is not None:
        out['reference'] = reference
    return out


def _unavailable_result(region_status, cfg, reason):
    return {'schema_version': '1.0', 'status': 'UNAVAILABLE', 'reason': reason,
            'region_status': region_status, 'settings': cfg,
            'issues': {k: {'methods': {m: unavailable(reason) for m in ('baseline','fixed','adaptive','fusion')},
                           'threshold_free': {'status': 'UNAVAILABLE', 'scores': []},
                           'limitations': list(LIMITATIONS)} for k in ISSUES}}


def _validate(rows, timing_reliable, cfg):
    if timing_reliable is not True:
        return 'Reliable timestamps unavailable'
    if not isinstance(rows, (list, tuple)) or len(rows) < 2:
        return 'At least two ordered frame rows required'
    try:
        if any(type(r.get('frame_index')) is not int or r['frame_index'] != i for i, r in enumerate(rows)):
            return 'Frame indices must match their ordered rows'
        starts = np.array([r['start_s'] for r in rows], dtype=float)
        ends = np.array([r['end_s_exclusive'] for r in rows], dtype=float)
        if not (np.isfinite(starts).all() and np.isfinite(ends).all()):
            return 'Nonfinite or missing timestamps'
        if np.any(np.diff(starts) <= 0) or np.any(ends <= starts):
            return 'Non-increasing timestamps or nonpositive display interval'
        if starts[0] < 0 or np.any(abs(ends[:-1] - starts[1:]) > 1e-8):
            return 'Timestamp intervals must be contiguous and nonnegative'
        if np.any(np.diff(starts) > cfg['timing_gap_factor'] * np.median(np.diff(starts))):
            return 'Large timestamp gap; duration evidence withheld'
        for row in rows:
            for key in KEYS[3:]:
                v = row[key]
                if isinstance(v, (bool, np.bool_)) or not isinstance(v, (float, int, np.floating, np.integer)) or not math.isfinite(v):
                    return 'Missing or invalid brightness measurement: ' + key
                if not 0 <= v <= (1 if 'fraction' in key else 255):
                    return 'Out-of-range brightness measurement: ' + key
            if not row['p5'] <= row['median'] <= row['p95']:
                return 'Inconsistent intensity quantiles'
    except (KeyError, TypeError, ValueError):
        return 'Missing or invalid frame measurements'
    return None


def evaluate(rows, *, timing_reliable=True, final_frame_estimated=True,
             region_status='UNSUPPORTED', settings=None):
    """Compare methods from fixed-scope, all-frame, decoded 0..255 measurements.

    Optional row keys: contrast, variance, gradient_detail_proxy, matched_lag_mae.
    exact_duplicate_eligible explicitly records native/full-frame equality to
    the preceding frame; omission means evidence unavailable.
    exact_black_eligible must explicitly establish a native/supported grayscale
    full-frame exact-black observation; all_black on a region is insufficient.
    matched_lag_mae is attached to pair end frames, not presumed probe speed;
    missing pairs must be None. A temporal event indexes candidate pair endpoints.
    No nurse action is produced by this function.
    """
    cfg = dict(DEFAULT_SETTINGS)
    if settings is not None:
        if not isinstance(settings, dict) or not settings.keys() <= cfg.keys():
            raise ValueError('Unknown experimental engine setting')
        cfg.update(settings)
    if any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for v in cfg.values()):
        raise ValueError('Experimental settings must be finite positive numbers')
    if cfg['timing_gap_factor'] <= 1:
        raise ValueError('timing_gap_factor must exceed 1')
    if type(final_frame_estimated) is not bool:
        raise ValueError('final_frame_estimated must be an explicit boolean')
    invalid = _validate(rows, timing_reliable, cfg)
    if invalid:
        return _unavailable_result(region_status, cfg, invalid)
    # Baseline evaluator expects zero-origin display times. Keep caller's original
    # clock in every returned event after baseline evaluation.
    origin = float(rows[0]['start_s'])
    obs = [{k: (int(r[k]) if k == 'frame_index' else float(r[k]) - origin if k in ('start_s','end_s_exclusive') else float(r[k])) for k in KEYS} for r in rows]
    n = len(rows)
    blank = np.array([r.get('exact_black_eligible') is True for r in rows], bool)
    blank_intervals = event_list(blank, obs)
    basecfg = QCConfig(appearance_review_enabled=True, appearance_allow_full_frame=True,
                       appearance_darkness_method='intensity_persistence_v1',
                       appearance_brightness_method='intensity_hybrid_v1')
    payload = {'enabled': True, 'scope': 'full_frame', 'status': 'EXPERIMENTAL',
               'region': {'status': 'FULL_FRAME_FALLBACK'},
               'darkness_method': 'intensity_persistence_v1',
               'brightness_method': 'intensity_hybrid_v1',
               'rules': dict(DEFAULT_RULES), 'pixel_cutoffs': {'near_black_le':5.,'near_white_ge':250.},
               'observations': obs, 'exact_blank_intervals': blank_intervals}
    base = dev4_evaluate(payload, {'status': 'MEASURED', 'recording_integrity': {
        'timestamp_status':'ORDERED', 'issues':[], 'decoded_frames':n,
        'duration_s':obs[-1]['end_s_exclusive'], 'final_frame_duration_estimated':final_frame_estimated}}, basecfg)
    mean = np.array([r['mean'] for r in rows]); p95 = np.array([r['p95'] for r in rows])
    p5 = np.array([r['p5'] for r in rows]); nb = np.array([r['near_black_fraction'] for r in rows])
    zmean, rmean = zscores(mean); zp95, rp95 = zscores(p95)
    z = cfg['relative_z']; duration = cfg['minimum_seconds']
    P = lambda flags, seconds=duration: persist(flags, rows, seconds, final_frame_estimated)
    result = {'schema_version':'1.0', 'status':'EXPERIMENTAL', 'region_status':region_status,
              'settings':cfg, 'issues':{}, 'clinical_status':'UNKNOWN',
              'absolute_parameters':dict(DEFAULT_RULES),
              'common_exact_black_observations':event_list(blank, rows),
              'limitations':list(LIMITATIONS)}
    for issue, code, sign in [('darkness','IMAGE_VERY_DARK_REVIEW',-1), ('brightness','IMAGE_VERY_BRIGHT_REVIEW',1)]:
        baseline_events = [e['interval'] for e in base['events'] if e['reason_code'] == code]
        bflags = event_mask(baseline_events, n)
        if issue == 'darkness':
            free = ~blank
            fixed = P((mean <= 20) & (p95 <= 80) & free, 1.)
            aflags = P((zmean <= -z) & free)
            selective = P((zmean <= -z) & (zp95 <= -z) & (mean <= 35) & (p95 <= 120) & (nb >= .5) & free)
            frule = 'dev4 persistent mean<=20 and P95<=80 for >=1s'
            hrule = 'dev4 OR adaptive mean/P95 agreement inside mean<=35,P95<=120,near-black>=0.5 envelope'
        else:
            fixed = P((mean >= 200) & (p5 >= 80), 1.)
            aflags = P(zmean >= z)
            selective = P((zmean >= z) & (zp95 >= z) & (mean >= 160) & (p5 >= 40))
            frule = 'dev4 persistent mean>=200 and P5>=80 for >=1s'
            hrule = 'dev4 OR adaptive mean/P95 agreement inside mean>=160,P5>=40 envelope'
        adaptive = method(aflags, rows, 'whole-recording mean robust z with minimum persistence', reference=rmean) if rmean['status'] != 'UNAVAILABLE' else unavailable(rmean['reason'])
        result['issues'][issue] = {'methods': {
            'baseline':method(bflags, rows, 'Actual frozen dev4 intensity appearance evaluator'),
            'fixed':method(fixed, rows, frule), 'adaptive':adaptive,
            'fusion':method(bflags | selective, rows, hrule, reference={'mean':rmean,'p95':rp95})},
            'threshold_free':ranks(mean, high=sign>0), 'limitations':list(LIMITATIONS)}
    def values(key):
        return np.array([float(r[key]) if r.get(key) is not None else np.nan for r in rows])
    contrast = values('contrast'); texture = values('variance'); detail = values('gradient_detail_proxy'); lag = values('matched_lag_mae')
    ratio = np.divide(detail, contrast, out=np.full(n, np.nan), where=np.isfinite(contrast) & (contrast > 0))
    zr, rr = zscores(ratio)
    # Temporal discontinuity score is a difference between measured matched-lag
    # pair values, never between a value and an invented zero/missing endpoint.
    acceleration = np.r_[np.nan, np.abs(np.diff(lag))]
    zlag, rlag = zscores(lag)
    features = {'contrast':contrast, 'texture':texture, 'detail':detail,
                'low_change':lag, 'rapid_change':lag, 'irregular_change':acceleration}
    center = np.median(mean); mean_scale = max(1.4826*np.median(abs(mean-center)), cfg['brightness_scale_floor'])
    stable_mean = abs((mean-center)/mean_scale) < z
    for issue, x in features.items():
        high = issue in ('rapid_change','irregular_change')
        zx, rx = zscores(x)
        flags = zx >= z if high else zx <= -z
        adaptive = method(P(flags), rows, 'Robust whole-recording score and experimental minimum persistence', reference=rx) if rx['status'] != 'UNAVAILABLE' else unavailable(rx['reason'])
        fusion = unavailable('No justified nonredundant fusion candidate; retain supporting measurement')
        if issue == 'contrast' and rx['status'] != 'UNAVAILABLE':
            fusion = method(P(flags & stable_mean), rows, 'Low relative contrast with stable relative mean; contextual redundancy filter', reference=rx)
        elif issue == 'detail' and rx['status'] != 'UNAVAILABLE' and rr['status'] != 'UNAVAILABLE':
            fusion = method(P(flags & (zr <= -z)), rows, 'Low relative gradient AND low relative gradient/contrast', reference={'gradient':rx,'gradient_to_contrast':rr})
        elif issue == 'rapid_change' and rx['status'] != 'UNAVAILABLE' and rr['status'] != 'UNAVAILABLE':
            fusion = method(P(flags & (zr <= -z)), rows, 'High matched-lag change AND relative detail loss; not measured probe speed', reference={'change':rx,'gradient_to_contrast':rr})
        elif issue == 'irregular_change' and rx['status'] != 'UNAVAILABLE' and rlag['status'] != 'UNAVAILABLE':
            fusion = method(P(flags & (zlag >= z)), rows, 'High change-of-change AND high matched-lag change; contextual agreement', reference={'change_of_change':rx,'change':rlag})
        limitations = list(LIMITATIONS)
        if issue in ('low_change','rapid_change','irregular_change'):
            limitations.append('Events index candidate pair-end display intervals, not proven continuous motion. Pair endpoints and achieved lags are retained when provided. Fetal motion and anatomical changes are confounders.')
        if issue == 'detail':limitations.append('Gradient/contrast is undefined for zero contrast and remains resolution/compression sensitive; no proof of blur.')
        baseline_method = unavailable('dev4 retains descriptive measurements; no corresponding appearance decision rule')
        if issue in ('contrast','detail'):
            bscores, bref = dev4_relative(x, 4., 0)
            baseline_method = method(bscores < -4., rows, 'Actual dev4 temporal.relative: strict z < -4, no persistence', reference=bref) if bscores is not None else unavailable(bref.get('reason','Reference unavailable'))
        if issue == 'low_change':
            # The caller establishes full native/supported-grayscale equality.
            # Scoped MAE==0 or a color-derived all-equal proxy is insufficient.
            known = all(type(r.get('exact_duplicate_eligible')) is bool for r in rows)
            repeat_events = []
            if known:
                duplicate_flags = np.array([r['exact_duplicate_eligible'] for r in rows], bool)
                duplicate_flags[0] = False  # No preceding decoded frame exists.
                for g in groups(duplicate_flags):
                    a, b = max(0, int(g[0])-1), int(g[-1])
                    repeat_events.append({'start_frame':a,'end_frame_inclusive':b,
                        'start_s':float(rows[a]['start_s']),
                        'end_s_exclusive':float(rows[b]['end_s_exclusive']),
                        'duration_s':float(rows[b]['end_s_exclusive']-rows[a]['start_s']),
                        'evidence_type':'OBSERVED_EXACT_PIXEL_REPEAT',
                        'interpretation':'Exact decoded repetition; freeze cause and clinical significance unknown'})
                baseline_method = {'status':'EXPERIMENTAL','events':repeat_events,
                    'rule':'Explicit native/supported grayscale exact consecutive equality; predecessor included',
                    'measurement_category':'OBSERVED','clinical_validation':'NONE'}
            else:
                baseline_method = unavailable('Complete explicit exact-duplicate eligibility not supplied; absence is not proof of no repeats')
            adaptive_events = adaptive['events']
            if known or adaptive['status'] != 'UNAVAILABLE':
                union = event_mask(repeat_events,n) | event_mask(adaptive_events,n)
                fusion = method(union,rows,'Observed exact repeats OR adaptive matched-lag low-change candidates; evidence types preserved')
                for e in fusion['events']:
                    e['supporting_intervals'] = [dict(v) for v in repeat_events if v['start_frame'] <= e['end_frame_inclusive'] and v['end_frame_inclusive'] >= e['start_frame']]
                    e['supporting_intervals'] += [{**v,'evidence_type':'CANDIDATE_RELATIVE_LOW_CHANGE'} for v in adaptive_events if v['start_frame'] <= e['end_frame_inclusive'] and v['end_frame_inclusive'] >= e['start_frame']]
                    e['evidence_type'] = 'MIXED_OBSERVATION_AND_CANDIDATE' if e['supporting_intervals'] and len({v['evidence_type'] for v in e['supporting_intervals']}) > 1 else (e['supporting_intervals'][0]['evidence_type'] if e['supporting_intervals'] else 'CANDIDATE_RELATIVE_LOW_CHANGE')
                fusion['objective_branch_status'] = baseline_method['status']
                fusion['adaptive_branch_status'] = adaptive['status']
        if issue in ('low_change','rapid_change','irregular_change'):
            for m in (adaptive, fusion):
                m['interval_semantics'] = 'Candidate matched-lag pair endpoints assigned display intervals; not proof of continuous motion throughout the interval'
                for e in m['events']:
                    selected = rows[e['start_frame']:e['end_frame_inclusive']+1]
                    pairs = [{'end_frame':r['frame_index'], 'end_s':float(r['start_s']), 'start_s':r.get('matched_lag_start_s'), 'achieved_lag_s':r.get('achieved_lag_s'), 'mae':r.get('matched_lag_mae')} for r in selected if r.get('matched_lag_mae') is not None]
                    e['pair_evidence'] = pairs
        result['issues'][issue] = {'methods':{
            'baseline':baseline_method,
            'fixed':baseline_method if issue == 'low_change' else unavailable('No validated frame-level fixed rule; historical video-summary cutoffs are not repurposed'),
            'adaptive':adaptive,'fusion':fusion}, 'threshold_free':ranks(x, high=high),
            'limitations':limitations}
    return result
