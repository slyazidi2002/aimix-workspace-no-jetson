"""Native-size decoding. No intensity normalization or inferred device identity."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
import pydicom

from ._historical import vscan_mp4_qc as legacy
from .mp4_timing import mp4_duration_metadata


class DecodingFailure(OSError):
    """Decoder explicitly raised during frame read; cause remains unknown."""
    pass


class Unsupported(ValueError):
    pass


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dicom_timestamps(ds):
    n = int(ds.get('NumberOfFrames', 1))
    if 'FrameTimeVector' in ds:
        v = np.atleast_1d(np.asarray(ds.FrameTimeVector, dtype=float)) / 1000
        return (np.cumsum(v).tolist() if len(v)==n else []), 'DICOM FrameTimeVector (declared)', None
    dt = float(ds.get('FrameTime', 0)) / 1000
    if np.isfinite(dt) and dt > 0:
        return (np.arange(n)*dt).tolist(), 'DICOM FrameTime (declared)', dt
    return [], 'UNKNOWN: no usable FrameTime/FrameTimeVector', None


def probe_metadata(path):
    exe = shutil.which('ffprobe')
    if not exe:
        return {'status': 'UNAVAILABLE', 'reason': 'Optional ffprobe not installed; color-range/container tags unknown'}
    try:
        p = subprocess.run([exe, '-v', 'error', '-select_streams', 'v:0', '-show_streams', '-show_format', '-of', 'json', str(path)], capture_output=True, text=True, timeout=20)
        if p.returncode:
            return {'status':'UNAVAILABLE', 'reason':'ffprobe failed'}
        data = json.loads(p.stdout)
        s = data.get('streams',[{}])[0]
        fields = ['codec_name','pix_fmt','color_range','color_space','color_transfer','color_primaries','avg_frame_rate','r_frame_rate','duration','nb_frames','time_base']
        return {'status':'AVAILABLE','stream':{k:s.get(k) for k in fields},
                'container_duration':data.get('format',{}).get('duration'),
                'android_os_version':data.get('format',{}).get('tags',{}).get('com.android.version')}
    except (OSError, ValueError, subprocess.TimeoutExpired, IndexError):
        return {'status':'UNAVAILABLE','reason':'ffprobe metadata unreadable'}


@contextmanager
def decoded(path, config):
    """Decode once to temporary disk-backed frames; preserve partial-prefix errors."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    metadata = {'source_name':path.name, 'source_sha256':digest(path), 'app_version':None,
                'native_or_converted':'UNKNOWN', 'preset':None, 'gain':None}
    times, error, declared_tail = [], None, None
    cap = None
    if path.suffix.lower() in ('.dcm', '.dicom'):
        try:
            ds = pydicom.dcmread(path)
        except Exception as exc:
            raise OSError(f'DICOM header unreadable: {exc}') from exc
        photo = str(ds.get('PhotometricInterpretation',''))
        if int(ds.get('BitsAllocated',0))!=8 or int(ds.get('BitsStored',0))!=8 or int(ds.get('PixelRepresentation',0))!=0:
            raise Unsupported('Only 8-bit unsigned DICOM profiles supported; no implicit rescaling')
        manufacturer, model = str(ds.get('Manufacturer','')), str(ds.get('ManufacturerModelName',''))
        times, time_source, declared_tail = dicom_timestamps(ds)
        metadata.update(format='DICOM', manufacturer=manufacturer, device=model,
                        software_versions=str(ds.get('SoftwareVersions','')) or None,
                        declared_frames=int(ds.get('NumberOfFrames',1)), width=int(ds.Columns), height=int(ds.Rows),
                        nominal_fps=1/declared_tail if declared_tail else None,
                        timestamps_source=time_source, frame_time_ms=str(ds.get('FrameTime','')) or None,
                        photometric_interpretation=photo, transfer_syntax=str(ds.file_meta.TransferSyntaxUID),
                        preset=str(ds.get('ProtocolName','')) or None,
                        acquisition={k:str(ds.get(k)) if k in ds else None for k in ['ProcessingFunction','TransducerData','DepthOfScanField','FocusDepth','TransducerFrequency','FrameIncrementPointer']})
        if manufacturer.strip()=='GE HealthCare' and model.strip()=='Vscan Air':
            try:
                checked = legacy.read_vscan_dicom(path)
            except ValueError as exc:
                raise Unsupported(str(exc)) from exc
            iterator = legacy.dicom_frames(checked)
            metadata.update(decoder_profile='vscan_raw_Y_pillow', intensity_processing='raw=True; channel 0 of decoded YBR, no resizing')
        elif manufacturer.strip().lower()=='philips' and model.strip().lower()=='lumify':
            if photo not in ('RGB','YBR_FULL','YBR_FULL_422','MONOCHROME2'):
                raise Unsupported('Lumify photometric interpretation unsupported')
            def lumify():
                # Same default pydicom color conversion as ds.pixel_array, but
                # one frame at a time to avoid whole-cine RGB conversion buffers.
                # Preserve historical YBR channel-0 (often RED) semantics exactly.
                for pixels in pydicom.pixels.iter_pixels(ds, raw=False):
                    if pixels.ndim==2 and int(ds.get('SamplesPerPixel',1))==1:
                        yield pixels.astype(np.float32)
                    elif pixels.ndim==3 and pixels.shape[-1]>=3:
                        if 'YBR' in photo:
                            yield pixels[...,0].astype(np.float32)
                        elif photo=='RGB':
                            yield (.2989*pixels[...,0].astype(np.float32)+.5870*pixels[...,1].astype(np.float32)+.1140*pixels[...,2].astype(np.float32))
                        else:
                            raise ValueError('Unexpected Lumify color frame')
                    else:
                        raise ValueError('Unexpected Lumify pixel frame shape')
            iterator = lumify()
            metadata.update(decoder_profile='lumify_historical_channel_selection', intensity_processing='Historical ds.pixel_array; YBR channel 0 may already be RED after RGB conversion. RGB uses .2989/.5870/.1140. No normalization.')
        elif photo=='MONOCHROME2' and int(ds.get('SamplesPerPixel',1))==1:
            # Only supported native uncompressed grayscale has an unambiguous
            # stored-byte expectation. A mismatch can be data OR header failure;
            # it is not a diagnosis of corruption or an acquisition cause.
            if not ds.file_meta.TransferSyntaxUID.is_compressed and 'PixelData' in ds:
                expected=int(ds.Rows)*int(ds.Columns)*int(ds.get('NumberOfFrames',1))
                actual=len(ds.PixelData)
                if actual < expected:
                    raise DecodingFailure(f'Supported uncompressed grayscale payload has {actual} bytes; declared frames require {expected}. Pixel/header inconsistency prevents decoding.')
            iterator = pydicom.pixels.iter_pixels(ds)
            metadata.update(decoder_profile='generic_8bit_MONOCHROME2', intensity_processing='Stored pixels; no windowing, LUT, normalization or rescaling; display equivalence UNKNOWN')
        else:
            raise Unsupported('DICOM device/photometric profile not supported')
    elif path.suffix.lower()=='.mp4':
        params = [] if config.decoder_threads is None else [cv2.CAP_PROP_N_THREADS,config.decoder_threads]
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, params)
        if not cap.isOpened():
            cap.release(); raise OSError('MP4 could not be opened by OpenCV/FFmpeg')
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        metadata.update(format='MP4', manufacturer=None, device=None, software_versions=None,
                        declared_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None,
                        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                        nominal_fps=fps if np.isfinite(fps) and fps>0 else None,
                        codec=''.join(chr((fourcc >> 8*i)&255) for i in range(4)).strip('\x00'),
                        decoder_profile='opencv_ffmpeg_BGR2GRAY', intensity_processing='FFmpeg color/range conversion then OpenCV BGR2GRAY; no resizing or normalization',
                        decoder_threads=config.decoder_threads, timestamps_source='OpenCV CAP_PROP_POS_MSEC',
                        container=probe_metadata(path), playback_duration_evidence=mp4_duration_metadata(path))
        native = {'status':'MEASURED', 'all_black':[], 'all_white':[], 'exact_duplicate':[],
                  'pixel_definition':'All decoded OpenCV BGR channels; full frame, before grayscale conversion'}
        metadata['native_pixel_observations']=native
        def mp4():
            previous_bgr = None
            while True:
                try:
                    ok, bgr = cap.read()
                except cv2.error as exc:
                    # A generic cv2 exception may be allocation, configuration or
                    # other software failure. Only an explicit backend frame-read
                    # rejection is labelled a decoding failure; cause stays unknown.
                    if exc.code == cv2.Error.StsError and exc.func in (
                            'CvCapture_FFMPEG::grabFrame', 'CvCapture_FFMPEG::retrieveFrame'):
                        raise DecodingFailure(f"OpenCV FFmpeg backend rejected frame read: {exc}") from exc
                    raise
                if not ok: break
                native['all_black'].append(bool(np.all(bgr==0)))
                native['all_white'].append(bool(np.all(bgr==255)))
                native['exact_duplicate'].append(previous_bgr is not None and bool(np.array_equal(bgr,previous_bgr)))
                previous_bgr=bgr.copy()
                times.append(float(cap.get(cv2.CAP_PROP_POS_MSEC))/1000)
                yield cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        iterator = mp4()
    else:
        raise Unsupported('Supported file suffixes: .mp4, .dcm, .dicom')
    with tempfile.TemporaryDirectory(prefix='genaimix_qc_') as temp:
        raw = Path(temp)/'frames.raw'
        count, written, shape, dtype = 0, 0, None, None
        try:
            with raw.open('wb') as f:
                try:
                    for frame in iterator:
                        frame = np.asarray(frame)
                        if frame.ndim!=2 or min(frame.shape)<2 or not np.isfinite(frame).all() or frame.min()<0 or frame.max()>255:
                            raise Unsupported('Expected finite grayscale pixels on decoded 0–255 scale')
                        if shape is None: shape, dtype = frame.shape, frame.dtype
                        if frame.shape!=shape or frame.dtype!=dtype:
                            raise ValueError('Decoded geometry/dtype changed within recording')
                        if written+frame.nbytes > config.max_decoded_bytes:
                            raise ValueError('Configured decoded-byte resource limit exceeded')
                        f.write(np.ascontiguousarray(frame).tobytes());written += frame.nbytes;count += 1
                except Exception as exc:
                    error = {'type':type(exc).__name__,'message':str(exc)}
            if not count:
                if error and error['type']=='DecodingFailure':
                    raise DecodingFailure(error['message'])
                raise OSError('No frames decoded'+(': '+str(error) if error else ''))
            frames = np.memmap(raw, dtype=dtype, mode='r', shape=(count,*shape))
            metadata['decoded_frames'] = count
            if 'native_pixel_observations' in metadata:
                for key in ('all_black','all_white','exact_duplicate'):
                    metadata['native_pixel_observations'][key]=metadata['native_pixel_observations'][key][:count]
            try:
                yield frames, times[:count], metadata, error, declared_tail
            finally:
                del frames
        finally:
            if cap is not None: cap.release()
