"""Research-only detail profiles. No image-quality cutoffs or nurse decisions."""
import cv2
import numpy as np


def common_scale_frames(frames, target_width=80):
    """Reduce to a common pixel width; never upsample or claim physical scale."""
    x=np.asarray(frames)
    if x.ndim!=3 or min(x.shape)<1 or min(x.shape[1:])<2:
        raise ValueError('Expected nonempty [T,H,W] frames >=2x2')
    if type(target_width) is not int or target_width<2:
        raise ValueError('target_width must be an integer >=2')
    if target_width>x.shape[2]:
        return None,{'status':'UNAVAILABLE','reason':'Upsampling is prohibited; detail cannot be restored'}
    if not np.issubdtype(x.dtype,np.number) or not np.isfinite(x).all() or x.min()<0 or x.max()>255:
        raise ValueError('Expected finite decoded 0..255 intensity; no normalization')
    height=max(2,round(x.shape[1]*target_width/x.shape[2]))
    if target_width==x.shape[2]:y=x
    else:y=np.stack([cv2.resize(f,(target_width,height),interpolation=cv2.INTER_AREA) for f in x])
    return y,{'status':'DESCRIPTIVE_RESEARCH_ONLY','input_wh':[x.shape[2],x.shape[1]],
       'output_wh':[target_width,height],'interpolation':'NONE' if target_width==x.shape[2] else 'INTER_AREA',
       'intensity_processing':'Input intensity range and dtype retained; no brightness normalization',
       'limitation':'Common pixel scale only; reduction removes detail; no physical calibration'}


def frame_detail(frame):
    f=np.asarray(frame,dtype=np.float32)
    gradient=float(np.abs(np.diff(f,axis=1)).mean()+np.abs(np.diff(f,axis=0)).mean())
    p1,p99=np.percentile(f,[1,99]);contrast=float(p99-p1)
    return {'gradient':gradient,'contrast':contrast,
            'gradient_to_contrast':gradient/contrast if contrast>0 else None}


def detail_profiles(frames,target_width=80):
    """Native and common-scale descriptive profiles; fixed full-frame scope.

    Ratio cancellation under contrast multiplication is mathematical, not proof
    that the ratio distinguishes blur from anatomy. Zero contrast is unavailable.
    This module is not called by the default API or any nurse decision.
    """
    reduced,metadata=common_scale_frames(frames,target_width)
    native=[frame_detail(f) for f in frames]
    common=[frame_detail(f) for f in reduced] if reduced is not None else None
    indices=np.linspace(0,len(native)-1,min(20,len(native)),dtype=int)
    return {'status':'DESCRIPTIVE_RESEARCH_ONLY','scope':'FULL_FRAME_UNVALIDATED',
            'native':native,'common':common,'common_scale':metadata,
            'historical_sampled_grad_p10':float(np.percentile([native[i]['gradient'] for i in indices],10)),
            'common_sampled_grad_p10':float(np.percentile([common[i]['gradient'] for i in indices],10)) if common else None,
            'sampled_indices':indices.tolist(),'clinical_cutoffs':None,
            'limitations':['Low gradient is not confirmed blur.','Entire-video degradation may be visible in absolute measurements while relative outlier rules remain unchanged.']}
