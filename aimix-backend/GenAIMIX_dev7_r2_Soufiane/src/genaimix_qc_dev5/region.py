"""Check recorded region provenance without reopening media or approving a mask.

This catches stale/mixed cached report components. It cannot authenticate a
maliciously edited report or establish that a reviewed field is anatomically
correct. File analysis must obtain the report from the frozen local decoder.
"""
import re


def reviewed_region_binding(report):
    region=report.get('measurement_region',{})
    out={'status':'UNAVAILABLE','verified':False,'method':'recorded_source_and_frame_binding_v1',
         'reason':'No whole-recording reviewed region in the baseline report.',
         'limitations':['Recorded consistency check only; not cryptographic authentication of caller-edited JSON.',
                        'Does not establish anatomical correctness or clinical validity of a reviewed mask.']}
    if region.get('status')!='REVIEWED':return out
    def fail(reason):
        out.update(status='INVALID_BINDING',reason=reason);return out
    entry=region.get('provenance')
    if not isinstance(entry,dict):return fail('Reviewed region provenance is missing.')
    if region.get('method')!='user_supplied_fixed_mask':return fail('Unsupported reviewed-region provenance method.')
    if (entry.get('status')!='REVIEWED' or entry.get('reviewed_entire_recording') is not True
            or entry.get('fixed_region_valid') is not True
            or any(not isinstance(entry.get(k),str) or not entry[k].strip() for k in ('reviewer','reviewed_at'))):
        return fail('Whole-recording fixed-region review declarations are incomplete.')
    sha=lambda value:isinstance(value,str) and re.fullmatch(r'[0-9a-fA-F]{64}',value) is not None
    source=report.get('metadata',{}).get('source_sha256')
    if not sha(source) or not sha(entry.get('recording_sha256')) or entry['recording_sha256']!=source:
        return fail('Reviewed region is not bound to the recorded source SHA-256.')
    if not sha(entry.get('mask_sha256')):return fail('Recorded mask SHA-256 is missing or malformed.')
    metadata=report.get('metadata',{})
    if any(type(metadata.get(k)) is not int or metadata[k]<2 for k in ('width','height')):
        return fail('Recorded imaging dimensions are unavailable or invalid.')
    count=report.get('recording_integrity',{}).get('decoded_frames')
    rows=report.get('frame_measurements',{}).get('reviewed_region')
    full=report.get('frame_measurements',{}).get('full_frame')
    if type(count) is not int or count<1 or not isinstance(rows,list) or not isinstance(full,list) or len(rows)!=count or len(full)!=count:
        return fail('Reviewed-region and full-frame counts disagree with the decoded recording.')
    for i,(a,b) in enumerate(zip(rows,full)):
        if type(a.get('frame_index')) is not int or type(b.get('frame_index')) is not int or a['frame_index']!=i or b['frame_index']!=i:
            return fail('Reviewed-region and full-frame rows do not preserve the same frame order.')
        if any(a.get(k)!=b.get(k) for k in ('start_s','end_s_exclusive')):
            return fail('Reviewed-region and full-frame playback intervals disagree.')
    out.update(status='BOUND_REVIEWED_REPORT',verified=True,reason='Recorded source, review declarations and all frame intervals agree.',
               source_sha256=source,mask_sha256=entry['mask_sha256'],shape_hw=[metadata['height'],metadata['width']],frame_count=count)
    return out
