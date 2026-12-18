"""Descriptive pixel measurements and the existing mask algorithm."""
import numpy as np
from scipy.ndimage import binary_fill_holes
from skimage import measure, morphology
from .io import digest


def historical_mask(frame):
    f = np.asarray(frame,dtype=np.float32)
    labelled = measure.label(f > max(float(np.percentile(f,5)),1.0))
    labels, counts = np.unique(labelled,return_counts=True)
    if len(labels)<=1: return np.zeros_like(f,dtype=bool)
    order = labels[np.argsort(counts)[::-1]]
    largest = order[1] if order[0]==0 else order[0]
    return binary_fill_holes(morphology.dilation((labelled==largest).astype(np.uint8)))


def choose_region(frames, metadata, config):
    entry = config.reviewed_mask
    if entry:
        try:
            if entry.get('status')!='REVIEWED' or not entry.get('reviewer') or not entry.get('reviewed_at') or entry.get('reviewed_entire_recording') is not True or entry.get('fixed_region_valid') is not True:
                raise ValueError('Incomplete whole-recording mask review')
            if not metadata.get('source_sha256') or entry.get('recording_sha256')!=metadata['source_sha256']:
                raise ValueError('Reviewed mask source identity does not match')
            if digest(entry['mask_path'])!=entry['mask_sha256']:
                raise ValueError('Reviewed mask hash mismatch')
            mask = np.load(entry['mask_path'],allow_pickle=False)
            if mask.shape!=frames.shape[1:] or not np.isin(mask,[0,1]).all() or not mask.any():
                raise ValueError('Invalid mask geometry or values')
            return mask.astype(bool), {'status':'REVIEWED','method':'user_supplied_fixed_mask',
                                      'provenance':entry,'note':'Review is not clinical validation'}
        except (KeyError, OSError, ValueError) as exc:
            return None, {'status':'UNCERTAIN','reason':str(exc),'region_measurements':'UNAVAILABLE'}
    device = metadata.get('device') or metadata.get('reported_acquisition',{}).get('device')
    # Restrict candidate use to the three layouts actually investigated. No layout inference.
    supported = frames.shape[1:] in ((1136,824),(768,952),(776,1000)) and device=='Vscan Air'
    if config.candidate_mask and supported:
        mask = historical_mask(frames[len(frames)//2])
        if mask.any():
            import hashlib
            return mask, {'status':'UNCERTAIN','method':'historical_middle_frame_brightness_component_dilation_fill',
                          'middle_frame':len(frames)//2,'area_fraction':float(mask.mean()),
                          'mask_array_sha256':hashlib.sha256(mask.tobytes()).hexdigest(),
                          'note':'Existing experimental baseline; fixed across time; never automatically approved'}
    return None, {'status':'UNSUPPORTED','reason':'No reviewed region or supported pilot layout; full-frame measurements retained'}


def frame_rows(frames, config, mask=None):
    rows, previous = [], None
    xp = mask[:,1:] & mask[:,:-1] if mask is not None else None
    yp = mask[1:] & mask[:-1] if mask is not None else None
    for i, frame in enumerate(frames):
        f = np.asarray(frame,dtype=np.float32)
        pixels = f[mask] if mask is not None else f.ravel()
        p1,p5,median,p95,p99 = np.percentile(pixels,[1,5,50,95,99])
        gx, gy = np.abs(f[:,1:]-f[:,:-1]), np.abs(f[1:]-f[:-1])
        gradient = float(gx.mean()+gy.mean()) if mask is None else (float(gx[xp].mean()+gy[yp].mean()) if xp.any() and yp.any() else None)
        diff = None if previous is None else float(np.abs(pixels-previous).mean())
        rows.append({'frame_index':i,'mean':float(pixels.mean(dtype=np.float64)), 'median':float(median),
                     'p1':float(p1),'p5':float(p5),'p95':float(p95),'p99':float(p99),
                     'near_black_fraction':float(np.mean(pixels<=config.near_black_le)),
                     'near_white_fraction':float(np.mean(pixels>=config.near_white_ge)),
                     'contrast':float(p99-p1),'variance':float(pixels.var()),'gradient_detail_proxy':gradient,
                     'adjacent_frame_mae':diff, 'all_black':bool(np.all(pixels==0)),
                     'all_white':bool(np.all(pixels==255))})
        previous = pixels.copy()
    return rows


def summarize(rows):
    result = {}
    for key in ['mean','median','p1','p5','p95','p99','near_black_fraction','near_white_fraction','contrast','variance','gradient_detail_proxy','adjacent_frame_mae']:
        values = [r[key] for r in rows if r[key] is not None]
        result[key] = dict(zip(['min','p10','median','p90','max'],map(float,np.percentile(values,[0,10,50,90,100])))) if values else None
    return result
