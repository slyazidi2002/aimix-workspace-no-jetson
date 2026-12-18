"""Experimental sampling companions. Never change frames used by native QC."""
import cv2
import numpy as np


def matched_lag_motion(frames, starts, integrity, config, mask=None):
    lag, tolerance = config.matched_lag_seconds, config.matched_lag_tolerance_seconds
    result = {'status': 'UNCERTAIN', 'validation_status': 'EXPERIMENTAL_UNVALIDATED',
              'requested_lag_s': lag, 'tolerance_s': tolerance, 'diff_mean': None,
              'achieved_lag_s': None, 'pairs': [], 'pair_count': 0,
              'note': 'Nearest observed future endpoint per start within tolerance; no interpolation or FPS substitution. Equal weight per pair; no clinical cutoff.'}
    if integrity.get('timestamp_status') != 'ORDERED' or integrity.get('status') == 'ERROR':
        result['reason'] = 'Reliable ordered timestamps and complete decoding required; native frame checks retained'
        return result
    t = np.asarray(starts, dtype=float)
    intervals = np.diff(t)
    result['timestamp_sampling'] = 'REGULAR' if np.allclose(intervals, np.median(intervals), rtol=1e-5, atol=1e-8) else 'IRREGULAR_ORDERED'
    gaps = intervals > config.timing_gap_factor*np.median(intervals)
    prefix = np.r_[0, np.cumsum(gaps)]
    result.update(skipped_outside_tolerance=0, skipped_across_timestamp_gap=0)
    for i in range(len(t)-1):
        target = t[i]+lag
        j = int(np.searchsorted(t, target))
        candidates = [k for k in (j-1, j) if i < k < len(t)]
        if not candidates:
            result['skipped_outside_tolerance'] += 1
            continue
        j = min(candidates, key=lambda k: (abs(t[k]-target), k))
        achieved = float(t[j]-t[i])
        if abs(achieved-lag) > tolerance+1e-9:
            result['skipped_outside_tolerance'] += 1
            continue
        if prefix[j] != prefix[i]:
            result['skipped_across_timestamp_gap'] += 1
            continue
        delta = np.abs(frames[j].astype(np.float32)-frames[i].astype(np.float32))
        value = float(delta.mean()) if mask is None else float(delta[mask].mean())
        result['pairs'].append({'start_frame': i, 'end_frame': j, 'start_s': float(t[i]),
                                'end_s': float(t[j]), 'achieved_lag_s': achieved, 'mae': value})
    pairs = result['pairs']
    result['pair_count'] = len(pairs)
    result['eligible_start_frames'] = len(t)-1
    if not pairs:
        result['reason'] = 'No observed frame pairs satisfy temporal matching and gap checks'
        return result
    achieved = np.array([p['achieved_lag_s'] for p in pairs])
    result.update(status='EXPERIMENTAL', diff_mean=float(np.array([p['mae'] for p in pairs],dtype=np.float32).mean()),
                  achieved_lag_s={'min': float(achieved.min()), 'median': float(np.median(achieved)),
                                  'mean': float(achieved.mean()), 'max': float(achieved.max())},
                  maximum_lag_error_s=float(np.max(np.abs(achieved-lag))))
    return result


def common_scale_gradient(frames, config, mask=None):
    size = config.common_gradient_size
    result = {'status': 'DISABLED' if size is None else 'UNCERTAIN',
              'validation_status': 'EXPERIMENTAL_UNVALIDATED', 'grad_p10': None,
              'source_size_wh': [frames.shape[2],frames.shape[1]], 'target_size_wh': size,
              'note': 'Pixel scale only, not physical calibration. Reduction can conceal fine detail; preserve native gradient. No historical thresholds.'}
    if size is None:
        return result
    w, h = frames.shape[2], frames.shape[1]
    tw, th = size
    if tw > w or th > h:
        result['reason'] = 'Upsampling is not supported; lost detail cannot be restored'
        return result
    if abs(tw-w*th/h) > 1 or abs(th-h*tw/w) > 1:
        result['reason'] = 'Aspect ratio changes beyond one target pixel are unsupported'
        return result
    support = None
    if mask is not None:
        support = cv2.resize(mask.astype(np.float32), (tw, th), interpolation=cv2.INTER_AREA) >= 1-1e-6
        xp, yp = support[:,1:] & support[:,:-1], support[1:] & support[:-1]
        if not xp.any() or not yp.any():
            result['reason'] = 'Insufficient valid interior neighbour pairs after mask reduction'
            return result
    indices = np.linspace(0,len(frames)-1,min(20,len(frames)),dtype=int)
    values = []
    for i in indices:
        # Preserve uint8 rounding used in the controlled experiment. Float inputs remain float.
        original = frames[i]
        if original.dtype not in (np.uint8, np.float32, np.float64):
            original = original.astype(np.float32)
        f = cv2.resize(original,(tw,th),interpolation=cv2.INTER_AREA).astype(np.float32)
        x, y = np.abs(np.diff(f,axis=1)), np.abs(np.diff(f,axis=0))
        values.append(float(x.mean()+y.mean()) if support is None else float(x[xp].mean()+y[yp].mean()))
    result.update(status='EXPERIMENTAL',grad_p10=float(np.percentile(np.array(values,dtype=np.float32),10)),
                  sampled_frame_indices=indices.tolist(), sampled_gradients=values,
                  scale_xy=[tw/w,th/h], interpolation='OpenCV INTER_AREA',
                  intensity_processing='Area averaging; input dtype retained where supported; no intensity normalization',
                  region_support='Full frame' if mask is None else 'Only complete mask footprints; both neighbours inside reduced fixed mask')
    return result
