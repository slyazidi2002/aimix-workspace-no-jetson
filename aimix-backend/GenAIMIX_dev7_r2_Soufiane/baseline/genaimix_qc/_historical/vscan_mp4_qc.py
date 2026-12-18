"""Vscan DICOM/MP4 metric comparison. Experimental QC, not validated field alerts."""
import argparse
import csv
import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pydicom
from scipy.ndimage import binary_fill_holes
from skimage import measure, morphology

ROOT = Path(__file__).resolve().parent
PROFILE = 'vscan_raw_Y_h264_crf18_yuv420p_tv_opencv_gray_v1'
METRICS = ('dyn_median', 'var_p10', 'grad_p10', 'diff_mean', 'fan_area_frac')
MESSAGES = {
    'dyn_median': 'Low contrast. Please check image brightness and the required view.',
    'var_p10': 'Little image variation. Please check probe contact and the required view.',
    'grad_p10': 'Low image detail. Please check probe contact, position and imaging depth.',
    'diff_mean': 'Little change between frames. Please check that recording is live and the sweep is complete.',
    'fan_area_frac': 'Unusual detected image area. Please review the saved video; request technical support if the view looks normal.',
}


def compute_metrics(frames, count):
    """Original full-frame metric definitions, computed with bounded memory."""
    if count < 2:
        raise ValueError('At least two frames are required')
    indices = set(np.linspace(0, count - 1, min(20, count), dtype=int))
    variances, gradients, spans, differences = [], [], [], []
    previous, area, decoded = None, None, 0
    for i, frame in enumerate(frames):
        f = np.asarray(frame, dtype=np.float32)
        if f.ndim != 2 or min(f.shape) < 2 or not np.isfinite(f).all():
            raise ValueError('Expected finite grayscale frames')
        if previous is not None and f.shape != previous.shape:
            raise ValueError('Frame dimensions changed')
        if i in indices:
            variances.append(float(f.var()))
            gradients.append(float(np.abs(f[:, 1:] - f[:, :-1]).mean()
                                   + np.abs(f[1:] - f[:-1]).mean()))
            spans.append(float(np.percentile(f, 99) - np.percentile(f, 1)))
        if previous is not None:
            differences.append(float(np.abs(f - previous).mean()))
        if i == count // 2:
            labels_image = measure.label(f > max(float(np.percentile(f, 5)), 1.0))
            labels, counts = np.unique(labels_image, return_counts=True)
            if len(labels) <= 1:
                mask = np.zeros_like(f, dtype=bool)
            else:
                ordered = labels[np.argsort(counts)[::-1]]
                largest = ordered[1] if ordered[0] == 0 else ordered[0]
                mask = binary_fill_holes(morphology.dilation((labels_image == largest).astype(np.uint8)))
            area = float(mask.mean())
        previous = f
        decoded += 1
    if decoded != count:
        raise ValueError(f'Frame-count mismatch: expected {count}, decoded {decoded}')
    return {'var_p10': float(np.percentile(np.array(variances, dtype=np.float32), 10)),
            'grad_p10': float(np.percentile(np.array(gradients, dtype=np.float32), 10)),
            'dyn_median': float(np.median(np.array(spans, dtype=np.float32))),
            'diff_mean': float(np.array(differences, dtype=np.float32).mean()),
            'fan_area_frac': area}


def read_vscan_dicom(path):
    ds = pydicom.dcmread(path)
    if (str(ds.get('Manufacturer', '')).strip() != 'GE HealthCare'
            or str(ds.get('ManufacturerModelName', '')).strip() != 'Vscan Air'):
        raise ValueError('Expected GE HealthCare Vscan Air')
    if (int(ds.get('NumberOfFrames', 1)) < 2 or str(ds.PhotometricInterpretation) != 'YBR_FULL_422'
            or int(ds.BitsStored) != 8 or int(ds.BitsAllocated) != 8
            or int(ds.PixelRepresentation) != 0 or int(ds.SamplesPerPixel) != 3
            or str(ds.file_meta.TransferSyntaxUID) != '1.2.840.10008.1.2.4.50'):
        raise ValueError('DICOM encoding is outside the reference profile')
    return ds


def dicom_frames(ds):
    for pixels in pydicom.pixels.iter_pixels(ds, raw=True, decoding_plugin='pillow'):
        if pixels.shape != (int(ds.Rows), int(ds.Columns), 3):
            raise ValueError('Unexpected DICOM frame shape')
        yield np.ascontiguousarray(pixels[..., 0])


def dicom_metrics(path):
    ds = read_vscan_dicom(path)
    return compute_metrics(dicom_frames(ds), int(ds.NumberOfFrames))


def mp4_metrics(path):
    """Decode with OpenCV/FFmpeg to BGR, then COLOR_BGR2GRAY, without resizing."""
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not cap.isOpened():
            raise ValueError('Cannot open video')
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        info = {'frames': count, 'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                'fps': float(cap.get(cv2.CAP_PROP_FPS)), 'backend': cap.getBackendName(),
                'opencv_version': cv2.__version__}
        def frames():
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                yield cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return compute_metrics(frames(), count), info
    finally:
        cap.release()


def convert_dicom_to_mp4(dicom_path, mp4_path):
    """Export original decoded Y frames: H.264 CRF18, full->limited range, no PNGs."""
    import imageio_ffmpeg
    ds = read_vscan_dicom(dicom_path)
    if 'FrameTimeVector' in ds:
        raise ValueError('Variable frame timing needs a separate export procedure')
    interval = float(ds.get('FrameTime', 0))
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError('A positive FrameTime is required; no guessed playback rate')
    fps = 1000.0 / interval
    output = Path(mp4_path)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-n',
               '-f', 'rawvideo', '-pixel_format', 'gray', '-video_size', f'{ds.Columns}x{ds.Rows}',
               '-framerate', f'{fps:.12g}', '-i', 'pipe:0', '-an',
               '-vf', 'scale=in_range=full:out_range=limited', '-c:v', 'libx264',
               '-crf', '18', '-preset', 'fast', '-pix_fmt', 'yuv420p', '-color_range', 'tv',
               '-threads', '1', '-filter_threads', '1', '-movflags', '+faststart', str(output)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    written = 0
    try:
        for frame in dicom_frames(ds):
            process.stdin.write(frame.tobytes())
            written += 1
        process.stdin.close()
        error = process.stderr.read().decode(errors='replace')
        code = process.wait(timeout=120)
        if code or written != int(ds.NumberOfFrames):
            raise RuntimeError(f'Incomplete MP4 export: {error}')
    except BaseException:
        if process.poll() is None:
            process.kill(); process.wait()
        output.unlink(missing_ok=True)
        raise
    finally:
        process.stdin.close(); process.stderr.close()
    return {'conversion_profile': PROFILE, 'frames': written, 'fps': fps,
            'width': int(ds.Columns), 'height': int(ds.Rows),
            'frame_time_ms': interval, 'command': command}


def load_thresholds(path):
    with Path(path).open() as f:
        row = next(csv.DictReader(f))
    return {k: float(v) for k, v in row.items() if k != 'device'}


def evaluate(metrics, thresholds):
    """Strict historical comparisons. These outputs are technical review flags."""
    checks = []
    for name in METRICS:
        value = metrics.get(name)
        valid = isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_))
        valid = valid and math.isfinite(float(value)) and value >= 0
        if name == 'fan_area_frac':
            valid = valid and value <= 1
        if not valid:
            status, value = 'QC_UNAVAILABLE', None
        elif name == 'fan_area_frac':
            status = 'FAIL' if value < thresholds['fan_area_fail_low_p1'] or value > thresholds['fan_area_fail_high_p99'] else 'PASS'
        else:
            status = ('FAIL' if value < thresholds[name + '_fail_p1'] else
                      'WARN' if value < thresholds[name + '_warn_p5'] else 'PASS')
        message = ('No issue flagged by this check.' if status == 'PASS' else
                   'Check unavailable. Please review the recording.' if status == 'QC_UNAVAILABLE' else MESSAGES[name])
        checks.append({'metric': name, 'value': value, 'status': status, 'message': message})
    overall = next(s for s in ('QC_UNAVAILABLE', 'FAIL', 'WARN', 'PASS') if any(c['status'] == s for c in checks))
    return {'overall_status': overall, 'checks': checks}


def analyze_mp4(path, experimental=False):
    """Field integration defaults to measurements only. No automatic nurse alerts."""
    result = {'automatic_nurse_alerts': False, 'direct_device_mp4_validated': False}
    try:
        metrics, info = mp4_metrics(path)
        result.update(status='METRICS_ONLY', metrics=metrics, video=info)
        if experimental:
            thresholds = load_thresholds(ROOT / 'vscan_converted_mp4_thresholds.csv')
            result.update(status='EXPERIMENTAL_REVIEW', reference_profile=PROFILE,
                          experimental_qc=evaluate(metrics, thresholds))
    except Exception as exc:
        result.update(status='QC_UNAVAILABLE', error=str(exc))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mp4_path')
    parser.add_argument('--experimental', action='store_true', help='Show reference flags; direct device exports remain unvalidated')
    args = parser.parse_args()
    print(json.dumps(analyze_mp4(args.mp4_path, args.experimental), indent=2, allow_nan=False))
