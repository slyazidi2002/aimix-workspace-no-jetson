"""
bench_components_real.py
Measures per-component latency and memory using REAL ultrasound frames from an MP4,
maintaining the strict PyTorch-free environment for pure ONNX benchmarking.
"""
import warnings
warnings.filterwarnings("ignore")

import os
import sys
import time
import json
import glob
import platform
import resource
import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
except ImportError:
    print("Error: onnxruntime not found.", file=sys.stderr)
    sys.exit(1)

try:
    import cv2
except ImportError:
    print("Error: cv2 (OpenCV) is required to read MP4s. Run: pip install opencv-python-headless", file=sys.stderr)
    sys.exit(1)


def get_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def preprocess_detector_pil(img: Image.Image, target_size: int = 512) -> np.ndarray:
    w, h = img.size
    scale = target_size / max(w, h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = img.resize((nw, nh), resample=Image.BILINEAR)

    canvas = Image.new("L", (target_size, target_size), color=0)
    pad_x = (target_size - nw) // 2
    pad_y = (target_size - nh) // 2
    canvas.paste(resized, (pad_x, pad_y))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = np.repeat(arr[None, ...], 3, axis=0)  # [3, 512, 512]
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    return (arr - mean) / std


def preprocess_estimation_pil(img: Image.Image, target_h: int = 384, target_w: int = 576) -> np.ndarray:
    w, h = img.size
    scale = min(target_w / w, target_h / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = img.resize((nw, nh), resample=Image.BILINEAR)

    canvas = Image.new("L", (target_w, target_h), color=0)
    pad_x = (target_w - nw) // 2
    pad_y = (target_h - nh) // 2
    canvas.paste(resized, (pad_x, pad_y))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    return np.repeat(arr[None, ...], 3, axis=0)  # [3, 384, 576]


def run_benchmark():
    detector_path = "detector_slim.onnx"
    estimation_path = "ga_efw_sweep_head_v2.0.onnx"
    video_dir = "KE-0050607_2024-01-02"

    videos = sorted(glob.glob(os.path.join(video_dir, "*.mp4")))
    if not videos:
        print(f"[ERROR] No .mp4 files found in {video_dir}")
        sys.exit(1)
    vid_path = videos[0]

    print("================================================================")
    print("   AIMIX COMPONENT LATENCY (REAL SWEEPS, CPU 4T, NO TORCH)")
    print("================================================================")

    # -------------------------------------------------------------
    # 0. EXTRACT REAL FRAMES FROM MP4
    # -------------------------------------------------------------
    print(f"[*] Extracting frames from {os.path.basename(vid_path)}...")
    cap = cv2.VideoCapture(vid_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()

    T = len(frames)
    print(f"  -> Extracted {T} raw frames. Native resolution: {frames[0].shape}")

    # Prepare inputs using real pixels
    raw_pil = Image.fromarray(frames[T // 2])  # Use middle frame for detector
    
    indices = np.linspace(0, T - 1, 24, dtype=int)
    chosen_frames = [frames[i] for i in indices]

    # Pre-compute real tensors for inference
    x_det = np.expand_dims(preprocess_detector_pil(raw_pil, 512), axis=0)
    
    est_prepped = [preprocess_estimation_pil(Image.fromarray(f), 384, 576) for f in chosen_frames]
    x_est = np.expand_dims(np.stack(est_prepped, axis=0), axis=0)

    # -------------------------------------------------------------
    # 1. MEMORY PROFILING
    # -------------------------------------------------------------
    baseline_rss = get_rss_mb()
    
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1

    det_sess = ort.InferenceSession(detector_path, so, providers=["CPUExecutionProvider"])
    after_det_rss = get_rss_mb()
    
    est_sess = ort.InferenceSession(estimation_path, so, providers=["CPUExecutionProvider"])
    both_models_rss = get_rss_mb()

    print(f"[*] Baseline RSS: {baseline_rss:.2f} MB")
    print(f"[*] Both Models Loaded RSS: {both_models_rss:.2f} MB")

    # -------------------------------------------------------------
    # 2. DETECTOR LATENCY BENCHMARK (Real Pixels)
    # -------------------------------------------------------------
    print("\n[*] Benchmarking Detector (input 1x3x512x512, 5 warmup, 50 iters)...")
    inp_name = det_sess.get_inputs()[0].name
    det_peak_run_rss = both_models_rss

    for _ in range(5):
        det_sess.run(None, {inp_name: x_det})

    det_timings = []
    for _ in range(50):
        t0 = time.perf_counter()
        det_sess.run(None, {inp_name: x_det})
        det_timings.append((time.perf_counter() - t0) * 1000.0)
        cur_rss = get_rss_mb()
        if cur_rss > det_peak_run_rss: det_peak_run_rss = cur_rss

    det_median_ms = float(np.median(det_timings))
    print(f"  -> Detector per-frame median : {det_median_ms:.2f} ms")

    # -------------------------------------------------------------
    # 3. PREPROCESSING BENCHMARK (Real Pixels)
    # -------------------------------------------------------------
    print("\n[*] Benchmarking Preprocessing (Pillow Bilinear + Letterbox)...")
    
    for _ in range(5): _ = preprocess_detector_pil(raw_pil, 512)
    t_det_prep = []
    for _ in range(50):
        t0 = time.perf_counter()
        _ = preprocess_detector_pil(raw_pil, 512)
        t_det_prep.append((time.perf_counter() - t0) * 1000.0)
    prep_512_median_ms = float(np.median(t_det_prep))
    print(f"  -> Preprocess to 512x512 (Detector)   : {prep_512_median_ms:.2f} ms")

    for _ in range(5): _ = preprocess_estimation_pil(raw_pil, 384, 576)
    t_est_prep = []
    for _ in range(50):
        t0 = time.perf_counter()
        _ = preprocess_estimation_pil(raw_pil, 384, 576)
        t_est_prep.append((time.perf_counter() - t0) * 1000.0)
    prep_384_median_ms = float(np.median(t_est_prep))
    print(f"  -> Preprocess to 384x576 (Estimation) : {prep_384_median_ms:.2f} ms")

    # -------------------------------------------------------------
    # 4. ESTIMATOR BENCHMARK (Real Pixels)
    # -------------------------------------------------------------
    print("\n[*] Benchmarking Estimator (input 1x24x3x384x576, 3 warmup, 20 iters)...")
    inp_est_name = est_sess.get_inputs()[0].name
    
    for _ in range(3):
        est_sess.run(None, {inp_est_name: x_est})
    
    t_est = []
    for _ in range(20):
        t0 = time.perf_counter()
        est_sess.run(None, {inp_est_name: x_est})
        t_est.append((time.perf_counter() - t0) * 1000.0)
    est_median_ms = float(np.median(t_est))
    print(f"  -> Estimator per-sweep median : {est_median_ms:.2f} ms")

    # -------------------------------------------------------------
    # 5. END-TO-END CALCULATION
    # -------------------------------------------------------------
    total_detector_ms = 1200 * det_median_ms
    total_prep_detector_ms = 1200 * prep_512_median_ms
    total_prep_estimation_ms = 144 * prep_384_median_ms
    total_estimation_ms = 6 * est_median_ms

    e2e_total_ms = total_detector_ms + total_prep_detector_ms + total_prep_estimation_ms + total_estimation_ms

    report = {
        "device": platform.machine(),
        "memory_peak_mb": round(det_peak_run_rss, 2),
        "detector_median_ms": round(det_median_ms, 2),
        "prep_512_median_ms": round(prep_512_median_ms, 2),
        "prep_384_median_ms": round(prep_384_median_ms, 2),
        "estimator_median_ms": round(est_median_ms, 2),
        "projected_exam_seconds": round(e2e_total_ms / 1000.0, 2)
    }

    print("\n================================================================")
    print(json.dumps(report, indent=2))
    print("================================================================")


if __name__ == "__main__":
    run_benchmark()
