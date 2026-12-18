"""Fixed multiframe field proposal. Geometry checks are not anatomical approval.

Spatial operations only estimate support. Native intensities/frames are never
resampled for QC. Detached static labels do not seed the moving image field;
dark interior holes are filled, not thresholded out of subsequent measurements.
An overlay inside or touching the field cannot be reliably removed from pixels.
"""
import hashlib
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

PARAMETERS = {
    'sample_frames': 15, 'maximum_estimation_side': 384,
    'temporal_range_cutoffs': [2.0, 4.0],
    'closing_radius_fraction': 0.015,
    'minimum_area_fraction': 0.03, 'maximum_area_fraction': 0.995,
    'minimum_threshold_iou': 0.90, 'minimum_temporal_iou': 0.85,
    'maximum_completion_fraction': 0.30,
}
LIMITS = [
    'Automatic mask is an experimental proposal, never a reviewed mask.',
    'Stable geometry does not establish correct anatomical segmentation.',
    'Dark interior pixels are retained; persistently dark outer tissue may still be excluded.',
    'Static/frozen fields may lack temporal evidence; changing text or in-field overlays can contaminate support.',
    'No device/app-version invariance is established by these geometry checks.',
]


def largest(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'), 8)
    if n < 2:
        return np.zeros(mask.shape, bool)
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == index


def envelope(spread, cutoff):
    seed = spread >= cutoff
    radius = max(1, round(min(seed.shape) * PARAMETERS['closing_radius_fraction']))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    closed = cv2.morphologyEx(seed.astype('uint8'), cv2.MORPH_CLOSE, kernel,
                            borderType=cv2.BORDER_REPLICATE)
    connected = largest(closed)
    mask = binary_fill_holes(connected)
    return mask, seed


def iou(a, b):
    union = int((a | b).sum())
    return float((a & b).sum()/union) if union else 0.0


def encode_mask(mask):
    flat = mask.astype(bool).ravel()
    edges = np.diff(np.r_[False, flat, False].astype('int8'))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return {'encoding':'C_order_true_runs_start_length', 'shape_hw':list(mask.shape),
            'runs':[[int(a),int(b-a)] for a,b in zip(starts,stops)],
            'sha256':hashlib.sha256(mask.astype('uint8').tobytes()).hexdigest()}


def decode_mask(encoded):
    if encoded.get('encoding') != 'C_order_true_runs_start_length':
        raise ValueError('Unknown mask encoding')
    shape = encoded['shape_hw']
    if len(shape)!=2 or any(type(v) is not int or v<2 for v in shape):
        raise ValueError('Invalid mask shape')
    flat = np.zeros(int(np.prod(shape)),dtype='uint8'); previous=0
    for start,length in encoded['runs']:
        if type(start) is not int or type(length) is not int or start<previous or length<1 or start+length>len(flat):
            raise ValueError('Invalid mask run')
        flat[start:start+length]=1;previous=start+length
    if hashlib.sha256(flat.tobytes()).hexdigest()!=encoded['sha256']:
        raise ValueError('Mask checksum mismatch')
    return flat.reshape(shape).astype(bool)


def detect(frames, source_sha256=None):
    report = {'status':'UNAVAILABLE', 'reliability':'INSUFFICIENT_EVIDENCE',
              'method':'multiframe_temporal_support_fixed_field_v1',
              'parameters':dict(PARAMETERS), 'review_status':'UNREVIEWED',
              'eligible_for_authorized_nurse_review':False,
              'source_sha256':source_sha256, 'mask':None, 'reasons':[],
              'limitations':list(LIMITS)}
    if frames.ndim!=3 or len(frames)<5 or min(frames.shape[1:])<32:
        report['reasons']=['Need at least five frames and dimensions >=32 pixels'];return None,report
    n,h,w=frames.shape
    indices=np.unique(np.linspace(0,n-1,min(PARAMETERS['sample_frames'],n),dtype=int))
    scale=min(1.,PARAMETERS['maximum_estimation_side']/max(h,w))
    size=(max(2,round(w*scale)),max(2,round(h*scale)))
    samples=np.stack([cv2.resize(np.asarray(frames[i],dtype='float32'),size,
                                 interpolation=cv2.INTER_AREA) for i in indices])
    if not np.isfinite(samples).all():
        report['reasons']=['Nonfinite samples'];return None,report
    spread=samples.max(0)-samples.min(0)
    masks=[];seeds=[]
    for cutoff in PARAMETERS['temporal_range_cutoffs']:
        mask,seed=envelope(spread,cutoff);masks.append(mask);seeds.append(seed)
    groups=[samples[::2],samples[1::2]]
    subset_masks=[envelope(g.max(0)-g.min(0),PARAMETERS['temporal_range_cutoffs'][0])[0] for g in groups]
    candidate=masks[0]
    area=float(candidate.mean());count=int(candidate.sum())
    completion=float((candidate & ~seeds[0]).sum()/max(count,1))
    th_iou=iou(*masks);time_iou=iou(*subset_masks)
    report.update(sample_indices=indices.tolist(), estimation_size_wh=list(size),
                  original_shape_hw=[h,w], candidate_area_fraction=area,
                  threshold_iou=th_iou, interleaved_temporal_iou=time_iou,
                  completed_interior_fraction=completion,
                  estimation_intensity_processing='AREA reduction for geometry only; no intensity normalization')
    if not PARAMETERS['minimum_area_fraction']<=area<=PARAMETERS['maximum_area_fraction']:
        report['reasons'].append('Empty, tiny or almost-full-canvas temporal support')
    if th_iou<PARAMETERS['minimum_threshold_iou']:
        report['reasons'].append('Boundary changes with geometry cutoff')
    if time_iou<PARAMETERS['minimum_temporal_iou']:
        report['reasons'].append('Conflicting distributed-frame boundary evidence')
    if completion>PARAMETERS['maximum_completion_fraction']:
        report['reasons'].append('Too much unsupported boundary/interior completion')
    if report['reasons']:
        report['candidate_mask_for_visual_review_only']=encode_mask(cv2.resize(candidate.astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST).astype(bool))
        return None,report
    mask=cv2.resize(candidate.astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST).astype(bool)
    report.update(status='EXPERIMENTAL',reliability='GEOMETRICALLY_CONSISTENT_UNREVIEWED',
                  mask=encode_mask(mask),area_fraction=float(mask.mean()),
                  reasons=['Fixed proposal passed exploratory geometry consistency checks; expert mask review still required'],
                  sampled_dark_pixels_retained_le5=[int((mask & (frames[i]<=5)).sum()) for i in indices])
    return mask,report
