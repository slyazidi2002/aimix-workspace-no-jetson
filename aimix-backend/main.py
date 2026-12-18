import warnings
# Mute annoying third-party library warnings to keep the console clean
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import time
import os
import sys
import glob
import shutil
import cv2
import numpy as np
# resource (peak RSS) is read through android_compat.peak_rss_mb(), which also works where it is missing
import gc
import traceback
import pydicom
import onnxruntime as ort
from pathlib import Path
import threading
import uuid
import subprocess

# ollama and chromadb are imported only when the LLM/RAG is on (MOCK_RAG=0): neither can be installed in the
# Android build, where the LLM is mocked (see ANDROID_MIGRATION.md).
from typing import List
import android_compat
import random

#to avoid torch
import hashlib
# onnx_minilm (needs the `tokenizers` package) is imported in load_llm(): only the RAG uses it

# --- v0.5 GA/EFW export: pull in the research repo's on-device pipeline ---
RESEARCH_REPO_PATH = os.environ.get("RESEARCH_REPO_PATH", "/app/ga_efw_model_cdss")
if RESEARCH_REPO_PATH not in sys.path:
    sys.path.insert(0, RESEARCH_REPO_PATH)

# GE/EFW imports
from src.deploy.ondevice_runner_sv3 import preprocess_sweep, run_sweep, aggregate_exam, uniform_indices
# Fetal presentation is assessed (model run and shown) from this gestational age: 0 = always.
FETAL_POSITION_MIN_GA_WEEKS = float(os.environ.get("FETAL_POSITION_MIN_GA_WEEKS", "0"))
# ...but a non-cephalic presentation only sets REFER from this gestational age (referral rule 3). Before it the
# baby is expected to turn, so a non-cephalic result is shown as information only.
FETAL_POSITION_REFER_MIN_GA_WEEKS = float(os.environ.get("FETAL_POSITION_REFER_MIN_GA_WEEKS", "34"))
# Last-resort pixel size, only when neither the DICOM tags nor depth / height give one (logged as a warning, and
# reported per sweep in result.json "ga_efw_geometry"). It is right only for the A21 recording it was measured on
# (16 cm depth over 1375 px); the sv3.1 README says never to rely on a default.
VSCAN_MM_PER_PX = 0.12


def _env_float(name):
    value = os.environ.get(name, "").strip()
    return float(value) if value else None


# GA/EFW input geometry (sv3.1 README, preprocessing step 0 + native_mm_per_px).
# Imaging depth of each scanning protocol, in cm: the 10-sweep protocol is scanned at one depth, the 6-sweep
# protocol at another. Used for mm/px = depth / height in pixels of the crop box when a sweep has no pixel-size tag
# (always for MP4). FILL IN the real depths here, or set SWEEP_DEPTH_CM_10 / SWEEP_DEPTH_CM_6.
PROTOCOL_DEPTH_CM = {
    10: _env_float("SWEEP_DEPTH_CM_10"),     # e.g. 16.0
    6: _env_float("SWEEP_DEPTH_CM_6"),       # e.g. 12.0
}

# Crop box of the ultrasound image in MP4 recordings, and in DICOMs without ultrasound regions (e.g. Sante's
# screen videos wrapped as DICOM, which have no region or spacing tags), per decoded frame size (height, width) ->
# (y0, y1, x0, x1): rows y0..y1-1 and columns x0..x1-1 (y1 and x1 exclusive, like a Python slice).
# The box must span the full imaging depth vertically (top of the fan = skin line, bottom = deepest row), because
# its height is the "height in pixels" of mm/px = depth / height. FILL IN the box measured for each recording size.
MP4_CROP_BOXES = {
    # (1280, 720): (180, 1040, 0, 720),
    (768, 1024): (214, 573, 241, 776), #ruler_bb
    (720, 1280): (205, 550, 390, 885), #fan_bb
}

# fetal position v0.2.4 (folder "v0.2.4" at the same level as main.py). Same model as v0.2; takes NumPy
# arrays: gray uint8 [T, H, W] per sweep, the same decode as GA/EFW (load_video_frames). No torch.
# v0.2.4 encodes 24 evenly spaced frames per sweep (model/config.json "frames_per_sweep"); main.py decodes only
# those frames and passes them with the sweep's total frame count (see load_sweep_sampled).
POSITION_PKG_DIR = Path(os.environ.get("POSITION_PKG_DIR", Path(__file__).resolve().parent / "v0.2.4"))
if str(POSITION_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(POSITION_PKG_DIR))
from fetal_position import FetalPosition

import json
import re

from concurrent.futures import ProcessPoolExecutor
import pydicom.pixels
import math
import time

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Upload timing: FastAPI reads the whole uploaded file (tablet -> device over Wi-Fi) BEFORE upload_single starts,
# so that time can only be seen here, when the request begins. upload_single subtracts it (metrics.json).
@app.middleware("http")
async def _stamp_request_start(request, call_next):
    if request.url.path == "/api/upload_single":
        request.state.t_request_start = time.perf_counter()
    return await call_next(request)


# ==========================================
# 1. GLOBAL INITIALIZATION (STATIC DATA)
# ==========================================
HAS_CUDA = "CUDAExecutionProvider" in ort.get_available_providers()

# Placenta anterior/posterior model (placenta_ap_v1/, torch-free). Never assesses low-lying placenta or previa.
PLACENTA_AP_DIR = Path(os.environ.get("PLACENTA_AP_DIR", Path(__file__).resolve().parent / "placenta_position_ap_v1"))
PLACENTA_AP_ENABLED = os.environ.get("PLACENTA_AP_ENABLED", "1") == "1"
PLACENTA_AP_PROVIDER = os.environ.get("PLACENTA_AP_PROVIDER", "cuda" if HAS_CUDA else "cpu")   # "cpu" | "cuda"
PLACENTA_AP_MIN_GA_WEEKS = float(os.environ.get("PLACENTA_AP_MIN_GA_WEEKS", "14"))   # not assessed before this
PLACENTA_AP_FRAME_FILE = "placenta_ap_frame.jpg"   # frame shown in the report, served by /api/patients/.../files/
device = "cuda" if HAS_CUDA else "cpu"
print(f"Booting AIMIX Backend on: {device.upper()}")

# Timeout so a stuck Ollama can never keep an analysis (and COMPUTE_LOCK) running forever: the overview
# then fails with its usual fallback text and the result is still saved. A cold Llama load is ~35 s.
OLLAMA_TIMEOUT_S = float(os.environ.get("OLLAMA_TIMEOUT_S", "300"))
EXPORT_DIR = os.environ.get("EXPORT_DIR", "/app/ga_efw_model_cdss/results/deploy/export")
MOCK_RAG = os.environ.get("MOCK_RAG", "1") == "1"
# Which LLM answers the overview and the chat (only when MOCK_RAG=0):
#   "ollama"   - the Ollama server at OLLAMA_HOST (Jetson / Docker; the default)
#   "llamacpp" - llama.cpp's llama-server started by this process (on-device, Android; see llm_local.py)
LLM_BACKEND = os.environ.get("LLM_BACKEND", "ollama").strip().lower()
LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.2:latest")    # Ollama model name (llama-server ignores it)
if MOCK_RAG:
    ollama_client = None
elif LLM_BACKEND == "llamacpp":
    from llm_local import LlamaServerClient
    ollama_client = LlamaServerClient(timeout=OLLAMA_TIMEOUT_S)    # same chat() as ollama.Client
else:
    from ollama import Client
    ollama_client = Client(host=os.environ.get('OLLAMA_HOST', 'http://localhost:11434'), timeout=OLLAMA_TIMEOUT_S)

# Cosine distance ceiling for a retrieved passage to be considered relevant enough
# to show the LLM/nurse (0 = identical, 2 = opposite). 0.55 is a placeholder -
# calibrate it against ./local_minilm using a labeled set of good/bad query-passage
# pairs from the real KB before relying on it clinically (see Slack, Vien 4:52-4:54pm).
MAX_KB_DISTANCE = float(os.environ.get("MAX_KB_DISTANCE", "1.020"))
MAX_KB_RESULTS = int(os.environ.get("MAX_KB_RESULTS", "3"))
NO_RELEVANT_KB_REPLY = (
    "I could not find sufficiently relevant information in the approved guidelines. "
    "Please consult the local clinical protocol."
)

def _find_one(pattern):
    matches = sorted(glob.glob(os.path.join(EXPORT_DIR, pattern)))
    if not matches:
        raise FileNotFoundError(f"No file matching {pattern!r} in {EXPORT_DIR}")
    if len(matches) > 1:
        print(f"WARNING: multiple files match {pattern!r}, using {matches[0]}: {matches}")
    return matches[0]

# --- NEW V3 BLOCK ---
print("Loading static configuration files...")
_norm_stats_path = _find_one("sv3_normalization_stats.json")
with open(_norm_stats_path, "r") as f:
    normalization_stats = json.load(f)
print("  -> v3 normalization stats loaded successfully.")

# ==========================================
# 2. DYNAMIC MEMORY STATE HOLDERS
# ==========================================

ga_efw_runtime = None
embedder = None
chroma_client = None
kb_collection = None

def unload_llm():
    """Destroys the PyTorch embedder, ChromaDB context, and forces Ollama to drop the LLM to free RAM."""
    global embedder, chroma_client, kb_collection
    
    # 1. Force the external Ollama server to drop the model from UMA immediately
    if not MOCK_RAG and ollama_client is not None:
        try:
            print("-> Instructing Ollama server to drop LLaMA from memory...")
            # Sending an empty request with keep_alive=0 unloads it instantly
            ollama_client.chat(model=LLM_MODEL, messages=[], keep_alive=0)
        except Exception as e:
            print(f"   WARNING: Could not unload Ollama model: {e}")

    # 2. Clean up our internal Python RAG tools
    if embedder is not None or chroma_client is not None:
        print("-> Unloading Python LLM/RAG instances from memory...")
        del embedder
        del chroma_client
        del kb_collection
        embedder = None
        chroma_client = None
        kb_collection = None
        
        # 3. Force garbage collection and empty the PyTorch cache
        gc.collect()

def load_vision():
    global ga_efw_runtime
    if ga_efw_runtime is None:
        print("-> Loading Vision Model (ONNX v3)...")
        _ga_efw_path = _find_one("sv3_sweep_sv3.1.onnx")
        
        _ga_efw_opts = {
            "cudnn_conv_algo_search": "HEURISTIC",
            "arena_extend_strategy": "kSameAsRequested",
            "gpu_mem_limit": str(int(3.5 * 1024 * 1024 * 1024)), 
        }
        
        providers = [("CUDAExecutionProvider", _ga_efw_opts), "CPUExecutionProvider"]
        ga_efw_runtime = ort.InferenceSession(_ga_efw_path, providers=providers)

def unload_vision():
    """Destroys the ONNX sessions and BFCArenas to free RAM."""
    global ga_efw_runtime
    if ga_efw_runtime is not None:
        print("-> Unloading Vision Models from memory...")
        del ga_efw_runtime
        ga_efw_runtime = None
        gc.collect()


KB_FILE = "knowledge_base_v4_qwen2.5_7b.json"
KB_FINGERPRINT_FILE = "./kb_fingerprint.txt"
EMBEDDER_TAG = "onnx-minilm-v1"   # bump if the embedding model or its pooling changes
# Where the KB passages are searched: "chroma" (ChromaDB in ./chroma_db, the default) or "numpy"
# (kb_store.NumpyKB in KB_NUMPY_DIR; Android, where chromadb cannot be installed). Same distances (squared L2).
KB_STORE = os.environ.get("KB_STORE", "chroma").strip().lower()
KB_NUMPY_DIR = os.environ.get("KB_NUMPY_DIR", "./kb_numpy")


def _load_kb_numpy():
    """kb_collection = the NumpyKB saved in KB_NUMPY_DIR, or one built (and saved) now if it is missing or
    was built from another KB file / embedder. The APK ships it pre-built (tools/build_kb_numpy.py)."""
    global kb_collection, chroma_client
    from kb_store import NumpyKB
    chroma_client = None
    try:
        with open(KB_FILE, "rb") as f:
            raw = f.read()
    except FileNotFoundError:
        print(f"WARNING: {KB_FILE} not found. The knowledge base is empty.")
        kb_collection = NumpyKB()
        return
    fingerprint = f"{EMBEDDER_TAG}:{hashlib.sha256(raw).hexdigest()}"
    kb_collection = NumpyKB.load(KB_NUMPY_DIR, fingerprint)
    if kb_collection is not None:
        print(f"KB loaded from {KB_NUMPY_DIR} ({kb_collection.count()} entries, no re-embedding).")
        return
    print("KB changed or missing: embedding it (numpy store)...")
    t0 = time.perf_counter()
    entries = json.loads(raw)
    docs = [e["text"] for e in entries]
    kb_collection = NumpyKB()
    kb_collection.add(
        documents=docs,
        embeddings=embedder.encode(docs),
        metadatas=[{
            "source_name": e.get("source_name", "Unknown Book"),
            "section": e.get("section", "General Section"),
            "page": str(e.get("page", "N/A")),
            "topic": e.get("topic", "General"),
        } for e in entries],
        ids=[e["id"] for e in entries],
    )
    try:
        kb_collection.save(KB_NUMPY_DIR, fingerprint)
    except OSError as e:
        print(f"WARNING: could not save the KB to {KB_NUMPY_DIR}: {e}")
    print(f"Knowledge base embedded: {len(docs)} entries in {time.perf_counter() - t0:.1f}s.")

def load_llm():
    """Boots the ONNX MiniLM + ChromaDB; re-embeds the KB only if it or the embedder changed."""
    global embedder, chroma_client, kb_collection
    if embedder is not None or MOCK_RAG:
        return
    print("-> Loading LLM/RAG Pipeline...")
    from onnx_minilm import OnnxMiniLM
    embedder = OnnxMiniLM("./local_minilm_onnx", providers=("CPUExecutionProvider",))
    if KB_STORE == "numpy":
        _load_kb_numpy()
        return
    import chromadb
    chroma_client = chromadb.PersistentClient(
        path="./chroma_db",
        settings=chromadb.Settings(anonymized_telemetry=False),
    )

    try:
        with open(KB_FILE, "rb") as f:
            raw = f.read()
    except FileNotFoundError:
        print(f"WARNING: {KB_FILE} not found. Skipping database population.")
        kb_collection = chroma_client.get_or_create_collection("ultrasound_guidelines")
        return

    fingerprint = f"{EMBEDDER_TAG}:{hashlib.sha256(raw).hexdigest()}"
    old = None
    if os.path.exists(KB_FINGERPRINT_FILE):
        with open(KB_FINGERPRINT_FILE) as f:
            old = f.read().strip()

    if old == fingerprint:
        try:
            kb_collection = chroma_client.get_collection("ultrasound_guidelines")
            if kb_collection.count() > 0:
                print(f"KB reused from disk ({kb_collection.count()} entries, no re-embedding).")
                return
        except Exception:
            pass

    print("KB changed or missing: re-embedding...")
    try:
        chroma_client.delete_collection("ultrasound_guidelines")
    except Exception:
        pass
    kb_collection = chroma_client.create_collection("ultrasound_guidelines")
    try:
        entries = json.loads(raw)
        docs = [e["text"] for e in entries]
        kb_collection.add(
            documents=docs,
            embeddings=embedder.encode(docs).tolist(),
            metadatas=[{
                "source_name": e.get("source_name", "Unknown Book"),
                "section": e.get("section", "General Section"),
                "page": str(e.get("page", "N/A")),
                "topic": e.get("topic", "General"),
            } for e in entries],
            ids=[e["id"] for e in entries],
        )
        with open(KB_FINGERPRINT_FILE, "w") as f:
            f.write(fingerprint)
        print(f"Knowledge base populated with {len(docs)} entries.")
    except Exception as e:
        print(f"ERROR populating database: {e}")


# Global variable for the position model (encoder ONNX session + NumPy scorer, in one object)
pos_model = None

def load_position():
    global pos_model
    if pos_model is None:
        print("Loading ONNX Fetal Position Model (v0.2.4) into RAM/GPU...")
        POSITION_MODEL_DIR = Path(os.environ.get("POSITION_MODEL_DIR", POSITION_PKG_DIR / "model"))
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if HAS_CUDA else ["CPUExecutionProvider"])          # GPU with CPU fallback
        # Loads mobilefetalclip.onnx (image encoder) + the v0.2 scorer weights; preprocessing is in the package
        pos_model = FetalPosition(POSITION_MODEL_DIR, providers=providers, batch_size=32)

def unload_position():
    global pos_model
    if pos_model is not None:
        print("Unloading Fetal Position Model from RAM...")
        pos_model = None          # last reference: frees the ONNX session and the scorer weights
        gc.collect()


# ==========================================
# PLACENTA ANTERIOR / POSTERIOR (placenta_ap_v1)
# ==========================================
placenta_ap_classifier = None


def _load_module(name, path):
    """Import a file under a unique module name (selector_core / position_core are generic names)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_placenta():
    global placenta_ap_classifier
    if placenta_ap_classifier is not None:
        return
    print("Loading Placenta A/P Model (selector + encoder, ONNX)...")
    selector_core = _load_module("placenta_ap_selector_core", PLACENTA_AP_DIR / "selector/selector_core.py")
    position_core = _load_module("placenta_ap_position_core", PLACENTA_AP_DIR / "position/position_core.py")
    selector = selector_core.PlacentaFrameSelector(
        PLACENTA_AP_DIR / "selector/selector_official_holdout_v1.onnx",
        provider=PLACENTA_AP_PROVIDER,
        resize_backend="pil",
    )
    providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                 if PLACENTA_AP_PROVIDER == "cuda" else ["CPUExecutionProvider"])
    # verify_hashes: refuses a selector / encoder ONNX that is not the one the classifier was built for
    placenta_ap_classifier = position_core.PlacentaPositionClassifier(
        selector, model_dir=PLACENTA_AP_DIR / "position", providers=providers, verify_hashes=True)


def unload_placenta():
    global placenta_ap_classifier
    if placenta_ap_classifier is not None:
        print("Unloading Placenta A/P Model from RAM...")
        placenta_ap_classifier = None
        gc.collect()


def predict_placenta_ap(sweeps) -> dict:
    """Placenta anterior/posterior for one exam. `sweeps` = list_exam_sweeps(): each sweep (MP4 or DICOM) is
    decoded with load_sweep_frames, the same input as GA/EFW, in slot order (= acquisition order), one at a
    time, so only one decoded sweep is in memory at once."""
    def frames():
        for _, path in sweeps:
            yield load_sweep_frames(path)
    return placenta_ap_classifier.predict_patient(frames())


def predict_position_v2(sweeps) -> dict:
    """Fetal position (v0.2.4 package, v0.2 model) with the model already loaded by load_position().
    `sweeps` = list_exam_sweeps(). For each sweep (MP4 or DICOM), one at a time, only the frames the package
    encodes (pos_model.sample_indices: 24 evenly spaced, first and last included) are read with
    load_sweep_sampled, gray uint8 at original size, and passed with the sweep's total frame count. The package
    does the rest on those frames: black-frame flags, fan cut-out for non-896x768 frames, resize/crop/normalize,
    encoder, scorer."""
    # Same rule as v0.2's discover_sweeps: 10 or 6 sweeps numbered 1..N without gaps (protocol order)
    numbers = [n for n, _ in sweeps]
    if len(numbers) not in (10, 6):
        return {"label": "not_available",
                "reason": f"expected 10 (5x5 protocol) or 6 (3x3 protocol) sweeps, found {len(numbers)}"}
    if numbers != list(range(1, len(numbers) + 1)):
        return {"label": "not_available",
                "reason": f"sweep numbers are not a contiguous 1..{len(numbers)} sequence: got {numbers}"}

    def frames():                                         # (sampled frames, fps, total frames) in scanning order
        for _, path in sweeps:
            sampled, n_total = load_sweep_sampled(path, pos_model.sample_indices)
            yield sampled, sweep_fps(path), n_total

    try:
        r = pos_model.predict_stream(frames(), timing=False)
    except ValueError as e:                               # a sweep could not be decoded (MP4 or DICOM)
        return {"label": "not_available", "reason": str(e)}

    pred = r["prediction"]
    if pred["predicted_label"] == "not_available":        # wrong sweep count, too few frames, no fan found, ...
        return {"label": "not_available", "reason": r.get("reason")}
    check = r.get("input_check") or {}
    for w in check.get("warnings") or []:
        print(f"Fetal position input warning: {w}")
    return {"label": pred["predicted_label"],             # cephalic | uncertain | non_cephalic
            "level": pred["level"],
            "p_non_cephalic": pred["non_cephalic_probability"],     # rounded to 4 decimals by the package
            "protocol": "5x5" if r["protocol"].startswith("10") else "3x3",   # same short form as before
            "adapted": bool(check.get("adapted")),
            "warnings": check.get("warnings") or [],
            "reason": None}
            

            
            
# RAM TRACKING FUNCTIONS

def get_system_used_mb() -> float:
    """Memory in use on the whole device (MemTotal - MemAvailable from /proc/meminfo), in MB. On the Jetson the
    CPU and GPU share this memory, so it also counts Ollama/Llama (another process) and the GPU buffers of ONNX
    Runtime, which the process RSS below does not see. In Docker /proc/meminfo shows the host's memory."""
    try:
        info = {}
        with open("/proc/meminfo", "r") as f:
            for line in f:
                key, value = line.split(":", 1)
                info[key] = int(value.split()[0])           # kB
        return (info["MemTotal"] - info["MemAvailable"]) / 1024
    except Exception:
        return 0.0


def get_system_total_mb() -> float:
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024
    except Exception:
        pass
    return 0.0


def get_current_ram_mb() -> float:
    """Returns current process Resident Set Size (RSS) in MB."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024 * 1024)
    except ImportError:
        # Standard fallback for Linux Docker containers
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024  # kB to MB
    return 0.0

class StageTracker:
    def __init__(self, name: str):
        self.name = name
        self.start_time = 0.0
        self.elapsed = 0.0
        self.ram_start = 0.0
        self.ram_active_peak = 0.0
        self.ram_end = 0.0
        self.vram_peak = 0.0
        self.sys_start = 0.0          # device memory in use (all processes) at the start / peak during the stage
        self.sys_peak = 0.0
        self._running = False
        self._monitor_thread = None

    def _monitor(self):
        """Background thread that constantly samples RAM to catch hidden spikes."""
        while self._running:
            current_ram = get_current_ram_mb()
            if current_ram > self.ram_active_peak:
                self.ram_active_peak = current_ram
            self.sys_peak = max(self.sys_peak, get_system_used_mb())
            time.sleep(0.05)  # Poll every 50ms

    def start(self):
        gc.collect()
        self.ram_start = get_current_ram_mb()
        self.ram_active_peak = self.ram_start
        self.sys_start = self.sys_peak = get_system_used_mb()
        self.start_time = time.perf_counter()
        self._running = True
        self._monitor_thread = threading.Thread(target=self._monitor, daemon=True)
        self._monitor_thread.start()

    def mark_active_peak(self):
        self._running = False
        if self._monitor_thread:
            self._monitor_thread.join()
        current_ram = get_current_ram_mb()
        if current_ram > self.ram_active_peak:
            self.ram_active_peak = current_ram
        # VRAM: the old number only counted torch allocations (never the ONNX sessions).
        # Use `tegrastats` / `jtop` for real memory numbers on the Jetson.

    def stop(self):
        # Ensure thread is stopped if mark_active_peak was skipped
        if self._running:
            self._running = False
            if self._monitor_thread:
                self._monitor_thread.join()
                
        self.elapsed = time.perf_counter() - self.start_time
        self.ram_end = get_current_ram_mb()

    def as_metrics(self) -> dict:
        """This stage for metrics.json (0 everywhere when the stage did not run, e.g. presentation before 34 w)."""
        ran = self.start_time > 0
        return {"stage": self.name, "ran": ran, "seconds": round(self.elapsed, 3),
                "process_ram_start_mb": round(self.ram_start, 1), "process_ram_peak_mb": round(self.ram_active_peak, 1),
                "process_ram_added_mb": round(self.ram_added_mb, 1) if ran else 0.0,
                "process_ram_end_mb": round(self.ram_end, 1),
                "system_used_start_mb": round(self.sys_start, 1), "system_used_peak_mb": round(self.sys_peak, 1)}

    @property
    def ram_added_mb(self) -> float:
        """Net RAM added during this stage."""
        return self.ram_active_peak - self.ram_start

    @property
    def ram_freed_mb(self) -> float:
        """RAM released back to OS after unloading."""
        return self.ram_active_peak - self.ram_end
            
# MP4 decoding:
#   "opencv" (default): OpenCV decodes each frame to BGR and converts it to gray: the frames every model was built
#            and checked on. Frames now go straight into one preallocated array (peak ~1 gray sweep instead of ~2).
#   "gray":  FFmpeg outputs the brightness only (pix_fmt gray, video range 16-235 stretched to 0-255, like OpenCV),
#            so no colour image is built. Measured: NOT faster than OpenCV (the colour step is cheap next to H.264
#            decoding) and frames differ by up to +-3 levels, so use it only after comparing model results.
MP4_DECODER = os.environ.get("MP4_DECODER", "opencv").strip().lower()
FFMPEG_BIN = None if android_compat.NO_FFMPEG else shutil.which("ffmpeg")   # None: no ffmpeg program (Android)


def _load_video_frames_opencv(filepath: str) -> np.ndarray:
    """OpenCV (FFmpeg backend): decode to BGR, convert to gray (same pixels as always). Each gray frame is written
    straight into one array sized from the container's frame count, instead of a list + np.stack copy, so the
    peak is about one gray sweep instead of two. The array grows if the count was too low."""
    cap = cv2.VideoCapture(filepath)
    n_est = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1), 1)
    out, t = None, 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)     # Convert BGR to Grayscale on the fly
        if out is None:
            out = np.empty((n_est,) + gray.shape, np.uint8)   # size from the first frame (handles rotated videos)
        elif t == len(out):
            out = np.concatenate([out, np.empty((max(16, len(out) // 4),) + gray.shape, np.uint8)])
        out[t] = gray
        t += 1
    cap.release()

    if t == 0:
        raise ValueError(f"No frames could be decoded from {filepath}")
    t = android_compat.drop_android_extra_frame(t, filepath)   # Android decoder's extra last frame (no-op elsewhere)

    return out[:t] if t == len(out) else out[:t].copy()   # [T, H, W] uint8 (copy only if the estimate was high)


def _load_video_frames_gray(filepath: str) -> np.ndarray:
    """FFmpeg decodes straight to 8-bit gray (rawvideo, pix_fmt gray): one byte per pixel, no colour conversion.
    The bytes are read into one growing buffer and viewed as [T, H, W] without copying (peak ~ one gray sweep)."""
    cap = cv2.VideoCapture(filepath)                       # only for the frame size (no decoding)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if w <= 0 or h <= 0:
        raise ValueError(f"Could not read the frame size of {filepath}")
    proc = subprocess.Popen([FFMPEG_BIN, "-v", "error", "-nostdin", "-i", filepath,
                             "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    buf = bytearray()
    while True:
        chunk = proc.stdout.read(w * h * 16)               # 16 frames at a time
        if not chunk:
            break
        buf += chunk
    err = proc.stderr.read().decode(errors="replace")
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg could not decode {filepath}: {err.strip()[:300]}")
    for fw, fh in ((w, h), (h, w)):                        # (h, w): video with a rotation flag, rotated by ffmpeg
        if buf and len(buf) % (fw * fh) == 0:
            return np.frombuffer(buf, np.uint8).reshape(-1, fh, fw)
    raise ValueError(f"No frames could be decoded from {filepath}" if not buf
                     else f"Unexpected decoded size for {filepath} ({len(buf)} bytes, {w}x{h} frames)")


def load_video_frames(filepath: str) -> np.ndarray:
    """MP4 -> [T, H, W] uint8 gray, every frame, original size (the input of every model)."""
    if MP4_DECODER == "gray" and FFMPEG_BIN:
        try:
            return _load_video_frames_gray(filepath)
        except Exception as e:
            print(f"WARNING: gray decode failed for {os.path.basename(filepath)} ({e}); using OpenCV.")
    return _load_video_frames_opencv(filepath)


# ==========================================
# SWEEP INPUT: one gray uint8 [T, H, W] array per sweep, from an MP4 or straight from a DICOM
# ==========================================
# Every model (GA/EFW, fetal position, placenta) takes the same input: all frames, original size, gray uint8.
# A DICOM sweep is read here directly (no MP4 re-encode, so no H.264 loss): its luminance is used, as the
# fetal-position package asks ("DICOM: the luminance Y, converted to 8 bit").
SWEEP_EXTS = (".dcm", ".mp4")          # what a stored sweep can be (sweep_NN.dcm or sweep_NN.mp4)


# The frame conversion and the error type live in dicom_decode.py (next to main.py), so the decode worker
# processes can import them without importing main.py (and its models).
from dicom_decode import SweepFormatError, dicom_to_8bit as _dicom_to_8bit, decode_frames as _decode_dicom_chunk

# DICOM decoding in parallel worker processes (JPEG 2000 is ~90-120 ms per frame on one core):
#   SWEEP_DECODE_WORKERS=N  processes per sweep (default: up to 4, leaving 2 cores free for the web server, the QC
#                           and the models). Separate processes also free Python's GIL, so the next upload's
#                           transfer no longer waits for the previous sweep's decode.
#   SWEEP_DECODE_WORKERS=0  the old way: one thread in the server process
# The pool is started per sweep and closed afterwards, so it holds no memory while the LLM runs.
_cpus = os.cpu_count() or 1
SWEEP_DECODE_WORKERS = int(os.environ.get("SWEEP_DECODE_WORKERS", str(max(1, min(4, _cpus - 2)))))
SWEEP_DECODE_MIN_CHUNK = 8            # frames per task; smaller chunks only add per-task overhead
# "process" (default) or "thread" (forced on Android, where worker processes cannot be started)
SWEEP_DECODE_POOL = "thread" if android_compat.IS_ANDROID else \
    os.environ.get("SWEEP_DECODE_POOL", "process").strip().lower()


def _decode_workers_allowed() -> bool:
    """Worker processes are started with 'spawn', which re-imports the parent's __main__. With
    `uvicorn main:app` (the Dockerfile) that is uvicorn's script, which is fine; with `python main.py` it would be
    main.py itself, loading every model again in each worker, so then the old in-process decode is used.
    Threads (SWEEP_DECODE_POOL=thread) re-import nothing, so they are always allowed."""
    if SWEEP_DECODE_POOL == "thread":
        return SWEEP_DECODE_WORKERS > 0
    main_file = getattr(sys.modules.get("__main__"), "__file__", "") or ""
    return SWEEP_DECODE_WORKERS > 0 and os.path.basename(main_file) != "main.py"


def load_dicom_frames(path: str) -> np.ndarray:
    """Multi-frame DICOM -> gray uint8 [T, H, W]. With SWEEP_DECODE_WORKERS > 0 the frames are split into chunks
    decoded by parallel processes (identical pixels to the sequential decode); otherwise one at a time here."""
    from pydicom.pixels import iter_pixels
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
    except Exception as e:
        raise SweepFormatError(f"not a readable DICOM file ({e})")
    n = int(getattr(ds, "NumberOfFrames", 1) or 1)
    rows, cols = int(getattr(ds, "Rows", 0) or 0), int(getattr(ds, "Columns", 0) or 0)
    if n < 2:
        raise SweepFormatError("the DICOM holds a single image, not a sweep")
    if not rows or not cols:
        raise SweepFormatError("the DICOM has no image size (Rows / Columns)")

    workers = min(SWEEP_DECODE_WORKERS, max(1, n // SWEEP_DECODE_MIN_CHUNK)) if _decode_workers_allowed() else 0
    if workers > 0:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
        bounds = np.linspace(0, n, min(n // SWEEP_DECODE_MIN_CHUNK, workers * 3) + 1).astype(int)
        out = np.empty((n, rows, cols), np.uint8)
        t = 0
        # Android has no python executable to spawn worker processes with: threads there (the JPEG decoders run in
        # C and release the GIL, so chunks still decode in parallel). Identical pixels either way.
        pool_factory = (lambda: ThreadPoolExecutor(max_workers=workers)) if SWEEP_DECODE_POOL == "thread" else \
            (lambda: ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")))
        try:
            with pool_factory() as pool:
                futures = [pool.submit(_decode_dicom_chunk, str(path), int(a), int(b))
                           for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
                for fut in futures:                      # in frame order
                    start, chunk = fut.result()
                    if start != t:                       # a chunk ended early: frames after it are missing
                        break
                    out[t:t + len(chunk)] = chunk
                    t += len(chunk)
        except SweepFormatError:
            raise
        except Exception as e:                           # the pool itself failed (e.g. a worker was killed)
            print(f"WARNING {os.path.basename(path)}: parallel decode failed ({type(e).__name__}: {e}); "
                  f"decoding in this process instead")
            workers = 0
        if workers > 0:
            if t < 2:
                raise SweepFormatError(f"only {t} frame(s) could be decoded from the DICOM")
            return out[:t]

    out = np.empty((n, rows, cols), np.uint8)
    t = 0
    try:
        for frame in iter_pixels(path, as_rgb=False):
            if t >= n:
                break
            out[t] = _dicom_to_8bit(frame, ds)
            t += 1
    except SweepFormatError:
        raise
    except Exception as e:      # e.g. compressed pixels and no decoder plugin installed
        raise SweepFormatError(f"the DICOM pixels could not be decoded ({type(e).__name__}: {e})")
    if t < 2:
        raise SweepFormatError(f"only {t} frame(s) could be decoded from the DICOM")
    return out[:t]


def decode_sweep(path: str) -> np.ndarray:
    """Decode a stored sweep (MP4 via OpenCV, DICOM directly) -> gray uint8 [T, H, W]."""
    if str(path).lower().endswith(".dcm"):
        return load_dicom_frames(str(path))
    return load_video_frames(str(path))


# ==========================================
# DECODE-ONCE CACHE: each sweep is decoded once and saved as .npy; every model then reads the .npy
# ==========================================
# Before, every model decoded every sweep again (3 decodes per sweep per analysis; a JPEG 2000 DICOM sweep takes
# ~17 s to decode on one CPU thread). Now the first reader decodes and saves <session>/decoded/<sweep>.npy (raw
# uint8 frames, ~0.7 MB per 896x768 frame); later readers load it from the SSD. The cache is temporary: it is
# deleted at the end of every analysis (success or error), when a slot is re-uploaded or deleted, and at startup.
# The DICOM / MP4 sweeps themselves are never touched.
#   SWEEP_CACHE=0           off: decode every time, as before
#   SWEEP_CACHE_PREFETCH=0  don't start decoding right after each upload (default: decode in the background
#                           while the nurse records the next sweep, so the analysis finds it ready)
#   SWEEP_CACHE_MIN_FREE_GB keep at least this much disk free; a sweep that would go below is not cached (default 5)
SWEEP_CACHE = os.environ.get("SWEEP_CACHE", "1") == "1"
SWEEP_CACHE_PREFETCH = os.environ.get("SWEEP_CACHE_PREFETCH", "1") == "1"
SWEEP_CACHE_MIN_FREE_GB = float(os.environ.get("SWEEP_CACHE_MIN_FREE_GB", "5"))
SWEEP_CACHE_DIRNAME = "decoded"

_cache_locks: dict = {}
_cache_locks_guard = threading.Lock()


def _cache_lock(src: str) -> threading.Lock:
    """One lock per sweep file: the background prefetch and the analysis never decode the same sweep twice
    at the same time (the second one waits and then reads the .npy)."""
    key = os.path.abspath(src)
    with _cache_locks_guard:
        return _cache_locks.setdefault(key, threading.Lock())


def _cache_name(src: str, st) -> str:
    """The cache file name carries the sweep's size and modification time, so a re-uploaded sweep (new file)
    can never be matched with the frames of the old one, even if an old decode finishes late."""
    return f"{os.path.basename(src)}.{st.st_size}.{st.st_mtime_ns}.npy"


def remove_sweep_cache(src: str) -> None:
    """Delete every cached .npy of one sweep file (all versions)."""
    folder = os.path.join(os.path.dirname(src), SWEEP_CACHE_DIRNAME)
    prefix = os.path.basename(src) + "."
    if os.path.isdir(folder):
        for name in os.listdir(folder):
            if name.startswith(prefix):
                try:
                    os.remove(os.path.join(folder, name))
                except OSError:
                    pass


def clear_sweep_cache(patient_path: str) -> None:
    shutil.rmtree(os.path.join(patient_path, SWEEP_CACHE_DIRNAME), ignore_errors=True)


# Per-sweep decode metrics for metrics.json, keyed by absolute path: decoded where (prefetch after the upload, or
# during the analysis), how long, size; and how often / how long the analysis read it back from the .npy cache.
_decode_metrics: dict = {}
_decode_metrics_lock = threading.Lock()


def _record_decode(src, **fields):
    with _decode_metrics_lock:
        entry = _decode_metrics.setdefault(os.path.abspath(src), {"cache_loads": 0, "cache_load_seconds": 0.0})
        if fields.pop("cache_load", None) is not None:
            entry["cache_loads"] += 1
            entry["cache_load_seconds"] = round(entry["cache_load_seconds"] + fields.pop("seconds"), 3)
        entry.update(fields)


def pop_decode_metrics(paths) -> list:
    """The decode metrics of these sweep files (and forget them)."""
    out = []
    with _decode_metrics_lock:
        for p in paths:
            entry = _decode_metrics.pop(os.path.abspath(p), {})
            out.append({"file": os.path.basename(p), **entry})
    return out


def cache_sweep(src: str, return_frames: bool = True):
    """Make sure `src` is cached; returns its frames (or None when return_frames is False).
    Cache hit: loads the .npy. Miss: decodes, saves the .npy (temp name + rename, so a crash never leaves a
    half-written cache), and returns the frames it just decoded (no read-back)."""
    with _cache_lock(src):
        st = os.stat(src)
        folder = os.path.join(os.path.dirname(src), SWEEP_CACHE_DIRNAME)
        cpath = os.path.join(folder, _cache_name(src, st))
        if os.path.exists(cpath):
            if not return_frames:
                return None
            t0 = time.perf_counter()
            frames = np.load(cpath)
            t_load = time.perf_counter() - t0
            print(f"   {os.path.basename(src)}: loaded from cache in {t_load:.2f}s")
            _record_decode(src, cache_load=True, seconds=t_load)
            return frames

        t0 = time.perf_counter()
        frames = decode_sweep(src)
        t_dec = time.perf_counter() - t0
        _record_decode(src, decode_seconds=round(t_dec, 3), decoded_during="analysis" if return_frames else "prefetch",
                       frames=int(frames.shape[0]), frame_shape=list(frames.shape[1:]),
                       decoded_mb=round(frames.nbytes / 1e6, 1), cached=False)
        try:
            os.makedirs(folder, exist_ok=True)
            free_gb = shutil.disk_usage(folder).free / 1e9
            if free_gb - frames.nbytes / 1e9 < SWEEP_CACHE_MIN_FREE_GB:
                print(f"   {os.path.basename(src)}: decoded in {t_dec:.1f}s, NOT cached "
                      f"(only {free_gb:.1f} GB free, minimum {SWEEP_CACHE_MIN_FREE_GB:g} GB)")
            elif os.stat(src).st_mtime_ns != st.st_mtime_ns:
                print(f"   {os.path.basename(src)}: replaced while it was being decoded; not cached (the new file is queued)")
            else:                                                  # unchanged while decoding
                remove_sweep_cache(src)                            # older versions of this slot's file
                tmp = cpath + ".tmp"
                with open(tmp, "wb") as f:
                    np.save(f, frames)
                os.replace(tmp, cpath)
                _record_decode(src, cached=True)
                print(f"   {os.path.basename(src)}: decoded in {t_dec:.1f}s and cached "
                      f"({frames.nbytes / 1e6:.0f} MB, {frames.shape[0]} frames)")
        except OSError as e:
            print(f"   {os.path.basename(src)}: could not cache the decoded sweep ({e}); continuing without")
            try:
                os.remove(cpath + ".tmp")
            except OSError:
                pass
        return frames if return_frames else None


def load_sweep_frames(path: str) -> np.ndarray:
    """Any stored sweep -> gray uint8 [T, H, W] (the input of every model). Decoded once, then read from the
    .npy cache (when SWEEP_CACHE is on)."""
    if SWEEP_CACHE:
        return cache_sweep(str(path))
    t0 = time.perf_counter()
    frames = decode_sweep(str(path))
    _record_decode(path, decode_seconds=round(time.perf_counter() - t0, 3), decoded_during="analysis",
                   frames=int(frames.shape[0]), frame_shape=list(frames.shape[1:]),
                   decoded_mb=round(frames.nbytes / 1e6, 1), cached=False)
    return frames


# ==========================================
# SAMPLED SWEEP INPUT: only the frames a model uses (GA/EFW and fetal position both use 24 per sweep)
# ==========================================
# GA/EFW (sv3.1) uses frames floor(i*T/24), fetal position v0.2.4 round(linspace(0, T-1, 24)); both need only the
# sweep's frame count T to know which frames. Instead of the whole sweep (~200 frames, ~160 MB for 1024x768), only
# those frames are read:
#   decode cache present (.npy from the upload prefetch) -> memory-mapped, only the sampled frames are copied
#   MP4  -> every frame is still decoded (H.264 frames depend on each other) but only the sampled ones are converted
#           to gray and kept (grab() / retrieve())
#   DICOM -> only the sampled frames are decoded
# Same pixels as slicing the full decode; if the frame count cannot be known in advance (or the file holds fewer
# frames than announced) it falls back to the full decode and slices it.
def _sweep_frame_count(path: str):
    """Frames in a stored sweep without decoding it: DICOM NumberOfFrames, MP4 sample table; None if unknown."""
    if str(path).lower().endswith(".dcm"):
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True)
            n = int(getattr(ds, "NumberOfFrames", 1) or 1)
            return n if n >= 2 else None
        except Exception:
            return None
    return android_compat.mp4_sample_count(str(path))


def _decode_mp4_sampled(path: str, idx: np.ndarray, n_total: int):
    """Decode an MP4 keeping only frames `idx` (sorted, unique). None if the file did not hold n_total frames."""
    want = set(int(i) for i in idx)
    out, k = [], 0
    cap = cv2.VideoCapture(path)
    try:
        for t in range(n_total):
            if not cap.grab():
                return None                                # fewer frames than the sample table lists
            if t in want:
                ok, frame = cap.retrieve()
                if not ok:
                    return None
                out.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                k += 1
    finally:
        cap.release()
    return np.stack(out) if k == len(want) else None


def _decode_dicom_sampled(path: str, idx: np.ndarray):
    from pydicom.pixels import iter_pixels
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    try:
        frames = [_dicom_to_8bit(f, ds) for f in iter_pixels(path, as_rgb=False, indices=[int(i) for i in idx])]
    except SweepFormatError:
        raise
    except Exception as e:
        raise SweepFormatError(f"the DICOM pixels could not be decoded ({type(e).__name__}: {e})")
    return np.stack(frames) if len(frames) == len(idx) else None


def load_sweep_sampled(path: str, index_fn):
    """-> (frames [k, H, W] uint8 gray, n_total). `index_fn(n_total)` gives the frame indices a model uses
    (sorted, unique). Identical pixels to load_sweep_frames(path)[index_fn(n_total)]."""
    src = str(path)
    t0 = time.perf_counter()
    if SWEEP_CACHE:
        with _cache_lock(src):                             # a running prefetch finishes first (then: cache hit)
            st = os.stat(src)
            cpath = os.path.join(os.path.dirname(src), SWEEP_CACHE_DIRNAME, _cache_name(src, st))
            if os.path.exists(cpath):
                full = np.load(cpath, mmap_mode="r")
                n = len(full)
                frames = np.ascontiguousarray(full[index_fn(n)])
                del full
                _record_decode(src, cache_load=True, seconds=time.perf_counter() - t0)
                return frames, n
    n = _sweep_frame_count(src)
    frames = None
    if n is not None:
        idx = np.asarray(index_fn(n))
        frames = (_decode_dicom_sampled(src, idx) if src.lower().endswith(".dcm")
                  else _decode_mp4_sampled(src, idx, n))
    if frames is None:                                     # count unknown or wrong: full decode, then slice
        full = decode_sweep(src)
        n = len(full)
        frames = np.ascontiguousarray(full[index_fn(n)])
        del full
    _record_decode(src, sampled_decode_seconds=round(time.perf_counter() - t0, 3), frames=int(n))
    return frames, n


# Background prefetch: one worker decodes uploaded sweeps one after another (one decoded sweep in RAM at a time)
import queue as _queue
_prefetch_queue: "_queue.Queue[str]" = _queue.Queue()


def _prefetch_worker():
    android_compat.lower_thread_priority()       # Android: background decode must not make the app lag
    while True:
        src = _prefetch_queue.get()
        try:
            if os.path.exists(src):
                cache_sweep(src, return_frames=False)
        except Exception as e:     # an unreadable sweep: the analysis will report it; never crash the worker
            print(f"Prefetch of {os.path.basename(src)} failed: {e}")
        finally:
            _prefetch_queue.task_done()


if SWEEP_CACHE and SWEEP_CACHE_PREFETCH:
    threading.Thread(target=_prefetch_worker, name="sweep-prefetch", daemon=True).start()


def prefetch_sweep(src: str) -> None:
    if SWEEP_CACHE and SWEEP_CACHE_PREFETCH:
        _prefetch_queue.put(src)


def list_exam_sweeps(patient_path: str) -> list[tuple[int, str]]:
    """[(sweep_number, path)] in slot order (= acquisition order). Per slot: sweep_NN.dcm if present (read
    directly), else sweep_NN.mp4. Slots come from manifest.json; without a readable manifest, from the
    sweep_NN.* files. Sessions saved before the naming contract (any .mp4 / .dcm name) are numbered 1..N."""
    files = set(os.listdir(patient_path))
    numbers = None
    manifest_path = os.path.join(patient_path, "manifest.json")
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r") as f:
                numbers = sorted(int(k) + 1 for k in (json.load(f).get("slots") or {}))
        except Exception:
            print("WARNING: manifest.json unreadable; using the sweep files in the folder.")
    if numbers is None:
        numbers = sorted({int(m.group(1)) for f in files if (m := re.fullmatch(r"sweep_(\d{2})\.(dcm|mp4)", f))})

    out = []
    for n in numbers:
        for ext in SWEEP_EXTS:
            name = f"sweep_{n:02d}{ext}"
            if name in files:
                out.append((n, os.path.join(patient_path, name)))
                break
        else:
            print(f"WARNING: slot {n} is in the manifest but sweep_{n:02d}.dcm / .mp4 is missing; skipped.")
    if not out and not numbers:
        legacy = sorted(f for f in files if f.lower().endswith(SWEEP_EXTS) and not f.startswith("temp_raw_"))
        out = [(i + 1, os.path.join(patient_path, f)) for i, f in enumerate(legacy)]
    return out


def check_dicom_sweep(path: str, label: str = None) -> None:
    """Quick upload-time check (header + first frame) so a DICOM the models cannot read is rejected at once,
    while the nurse is still at the patient, instead of failing later in the analysis.
    It also warns (console only, never rejects) when the file gives no image region or pixel size for GA/EFW;
    the same problems are saved per sweep in result.json ("ga_efw_geometry") when the exam is analysed."""
    from pydicom.pixels import iter_pixels
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
    except Exception as e:
        raise SweepFormatError(f"not a readable DICOM file ({e})")
    if int(getattr(ds, "NumberOfFrames", 1) or 1) < 2:
        raise SweepFormatError("the DICOM holds a single image, not a sweep")
    try:
        first = next(iter(iter_pixels(path, indices=[0], as_rgb=False)))
    except Exception as e:
        raise SweepFormatError(f"the DICOM pixels could not be decoded ({type(e).__name__}: {e})")
    _dicom_to_8bit(first, ds)
    _print_dicom_tags(ds, label or os.path.basename(path))
    _warn_dicom_geometry(ds, label or os.path.basename(path))


def _print_dicom_tags(ds, name: str) -> None:
    """Console dump, at upload, of every DICOM header value AIMIX or the dev7 QC reads (header only, no pixels).
    GA/EFW uses: Rows/Columns, the ultrasound region (box, PhysicalDeltaX/Y, units), PixelSpacing.
    The dev7 QC uses: Manufacturer + model (decoder profile), photometric / bits (supported or not),
    NumberOfFrames, FrameTime / FrameTimeVector (timing), and copies the acquisition tags into its report.
    The QC never reads the region, the pixel size or the depth."""
    def g(k):
        v = ds.get(k)
        return None if v is None or v == "" else v
    print(f"DICOM TAGS {name}:")
    print(f"   Manufacturer / Model          = {g('Manufacturer')!r} / {g('ManufacturerModelName')!r}  "
          f"(SoftwareVersions {g('SoftwareVersions')!r})")
    print(f"   Rows x Columns                = {g('Rows')} x {g('Columns')}   NumberOfFrames = {g('NumberOfFrames')}")
    print(f"   Photometric / Samples / Bits  = {g('PhotometricInterpretation')} / {g('SamplesPerPixel')} / "
          f"{g('BitsAllocated')} allocated, {g('BitsStored')} stored, PixelRepresentation {g('PixelRepresentation')}")
    print(f"   TransferSyntaxUID             = {getattr(getattr(ds, 'file_meta', None), 'TransferSyntaxUID', None)}")
    ftv = g("FrameTimeVector")
    print(f"   FrameTime (ms)                = {g('FrameTime')}   FrameTimeVector = "
          f"{'none' if ftv is None else f'{len(ftv)} values'}   CineRate = {g('CineRate')}")
    print(f"   PixelSpacing (0028,0030) mm   = {g('PixelSpacing')}")
    print(f"   ProtocolName                  = {g('ProtocolName')!r}")
    print(f"   DepthOfScanField / FocusDepth = {g('DepthOfScanField')} / {g('FocusDepth')}   "
          f"TransducerFrequency = {g('TransducerFrequency')}   TransducerData = {g('TransducerData')}   "
          f"ProcessingFunction = {g('ProcessingFunction')}")
    regions = ds.get("SequenceOfUltrasoundRegions") or []
    print(f"   SequenceOfUltrasoundRegions   = {len(regions)} region(s)")
    for i, reg in enumerate(regions):
        print(f"     [{i}] SpatialFormat {reg.get('RegionSpatialFormat')} (1 = 2D)  DataType {reg.get('RegionDataType')} "
              f"(1 = tissue)  X0,Y0 = {reg.get('RegionLocationMinX0')},{reg.get('RegionLocationMinY0')}  "
              f"X1,Y1 = {reg.get('RegionLocationMaxX1')},{reg.get('RegionLocationMaxY1')} (inclusive)")
        print(f"         PhysicalDeltaX / Y = {reg.get('PhysicalDeltaX')} / {reg.get('PhysicalDeltaY')}  "
              f"units X / Y = {reg.get('PhysicalUnitsXDirection')} / {reg.get('PhysicalUnitsYDirection')} (3 = cm)  "
              f"ReferencePixelX0,Y0 = {reg.get('ReferencePixelX0')},{reg.get('ReferencePixelY0')}")
    region = _dicom_tissue_region(ds)
    if region is not None:
        y0, y1, x0, x1 = region["box"]
        dx = region["reg"].get("PhysicalDeltaX")
        size = f", {(y1 - y0) * float(dx) * 10:.1f} mm tall" if dx is not None and float(dx) > 0 else ""
        print(f"   -> region chosen for GA/EFW   = y {y0}:{y1}, x {x0}:{x1} ({y1 - y0}x{x1 - x0} px{size}), "
              f"{'tissue' if region['tissue'] else 'NOT tissue'}")
    # Which QC decoder profile this file gets (same tests as genaimix_qc/io.py decoded())
    manu, model = str(ds.get("Manufacturer", "")).strip(), str(ds.get("ManufacturerModelName", "")).strip()
    photo = str(ds.get("PhotometricInterpretation", ""))
    if not (int(ds.get("BitsAllocated", 0)) == 8 and int(ds.get("BitsStored", 0)) == 8
            and int(ds.get("PixelRepresentation", 0)) == 0):
        profile = "UNSUPPORTED (not 8-bit unsigned) -> QC unavailable"
    elif manu == "GE HealthCare" and model == "Vscan Air":
        profile = "vscan_raw_Y_pillow"
    elif manu.lower() == "philips" and model.lower() == "lumify":
        profile = "lumify_historical_channel_selection"
    elif photo == "MONOCHROME2" and int(ds.get("SamplesPerPixel", 1)) == 1:
        profile = "generic_8bit_MONOCHROME2"
    else:
        profile = "UNSUPPORTED (device/photometric profile) -> QC unavailable"
    print(f"   -> dev7 QC decoder profile    = {profile}")


def _warn_dicom_geometry(ds, name: str) -> None:
    """Upload-time console warnings about the GA/EFW crop box and pixel size of a DICOM (header only)."""
    rows, cols = int(getattr(ds, "Rows", 0) or 0), int(getattr(ds, "Columns", 0) or 0)
    region = _dicom_tissue_region(ds)
    if region is None:
        has_box = (rows, cols) in MP4_CROP_BOXES
        print(f"WARNING {name}: no 2D image region in SequenceOfUltrasoundRegions (manufacturer "
              f"{ds.get('Manufacturer')!r}): GA/EFW will use "
              + (f"MP4_CROP_BOXES[{rows}x{cols}] and the protocol depth" if has_box
                 else f"the whole frame (no MP4_CROP_BOXES entry for {rows}x{cols})"))
        if ds.get("PixelSpacing") is None and not has_box:
            print(f"WARNING {name}: no pixel size in the file and no crop box: GA/EFW will use the default "
                  f"{VSCAN_MM_PER_PX} mm/px and can be wrong by weeks")
        return
    reg = region["reg"]
    dx, ux = reg.get("PhysicalDeltaX"), reg.get("PhysicalUnitsXDirection")
    if not (dx is not None and float(dx) > 0 and (ux is None or int(ux) == 3)):
        print(f"WARNING {name}: the image region has no pixel size in cm (PhysicalDeltaX): GA/EFW will use the "
              f"protocol depth / region height")
    else:
        dy, uy = reg.get("PhysicalDeltaY"), reg.get("PhysicalUnitsYDirection")
        if dy is not None and float(dy) > 0 and (uy is None or int(uy) == 3) and abs(float(dy) / float(dx) - 1) > 0.01:
            print(f"WARNING {name}: pixels are not square (PhysicalDeltaX {float(dx) * 10:.4f} mm, "
                  f"PhysicalDeltaY {float(dy) * 10:.4f} mm)")


def sweep_fps(path: str) -> float | None:
    """Frame rate of a stored sweep (only used for the fetal-position sweep-length warning)."""
    if str(path).lower().endswith(".dcm"):
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True)
            if getattr(ds, "CineRate", None):
                return float(ds.CineRate)
            if getattr(ds, "RecommendedDisplayFrameRate", None):
                return float(ds.RecommendedDisplayFrameRate)
            if getattr(ds, "FrameTime", None):
                return 1000.0 / float(ds.FrameTime)
        except Exception:
            pass
        return None
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0.0
    cap.release()
    return fps if fps and fps > 0 else None


def _protocol_depth_cm(sweep_numbers):
    """Imaging depth (cm) of the protocol this exam follows, from its slot numbers (sweep_NN): any slot above 6 can
    only come from the 10-sweep protocol. The number of uploaded sweeps is not used, because missing slots would
    make a 10-sweep exam look like a 6-sweep one. None when that depth has not been filled in."""
    numbers = list(sweep_numbers)
    key = 10 if numbers and max(numbers) > 6 else 6
    warning = None if len(numbers) == key else (f"{len(numbers)} sweeps uploaded for the {key}-sweep protocol "
                                                f"(slots {numbers}); using the {key}-sweep depth")
    return PROTOCOL_DEPTH_CM.get(key), key, warning


def _dicom_tissue_region(ds):
    """The 2D-image region of SequenceOfUltrasoundRegions: RegionSpatialFormat 1 (2D), tissue (RegionDataType 1)
    preferred, the largest if several. Returns a dict or None."""
    best = None
    for reg in ds.get("SequenceOfUltrasoundRegions") or []:
        try:
            if int(reg.get("RegionSpatialFormat", 0)) != 1:
                continue
            x0, y0 = int(reg.RegionLocationMinX0), int(reg.RegionLocationMinY0)
            x1, y1 = int(reg.RegionLocationMaxX1) + 1, int(reg.RegionLocationMaxY1) + 1     # Max is inclusive
        except Exception:
            continue
        tissue = int(reg.get("RegionDataType", 0)) == 1
        rank = (tissue, (x1 - x0) * (y1 - y0))
        if best is None or rank > best["rank"]:
            best = {"rank": rank, "box": (y0, y1, x0, x1), "tissue": tissue, "reg": reg}
    return best


def sweep_geometry(path: str, frame_shape, sweep_numbers) -> dict:
    """Where to crop a sweep and its pixel size, for the GA/EFW model (sv3.1 README step 0 + native_mm_per_px).

      box        (y0, y1, x0, x1) of the ultrasound image in the decoded frames (y1, x1 exclusive)
                   DICOM: the 2D region of SequenceOfUltrasoundRegions;  MP4: MP4_CROP_BOXES[frame size]
                   neither -> the whole frame (warning)
      mm_per_px  size of one pixel, in mm, in that box (cropping does not resize, so the same as in the full frame)
                   1. DICOM PhysicalDeltaX of that region (cm -> mm), or PixelSpacing (0028,0030)
                   2. protocol depth / box height (MP4 always; DICOM without a usable tag)
                   3. VSCAN_MM_PER_PX (warning; the README forbids it, kept so the sweep is never refused)
    Never raises: every problem becomes a warning, printed and saved in result.json."""
    name = os.path.basename(str(path))
    H, W = int(frame_shape[0]), int(frame_shape[1])
    warnings_ = []
    box, box_source = None, None
    mm, mm_source = None, None
    depth_cm, protocol, w = _protocol_depth_cm(sweep_numbers)
    if w:
        warnings_.append(w)

    if str(path).lower().endswith(".dcm"):
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True)
        except Exception as e:
            ds = None
            warnings_.append(f"could not read the DICOM header ({e})")
        if ds is not None:
            region = _dicom_tissue_region(ds)
            if region is not None:
                box, box_source = region["box"], "DICOM ultrasound region" + ("" if region["tissue"] else " (not tissue)")
                reg = region["reg"]
                dx, dy = reg.get("PhysicalDeltaX"), reg.get("PhysicalDeltaY")
                ux, uy = reg.get("PhysicalUnitsXDirection"), reg.get("PhysicalUnitsYDirection")
                if dx is not None and float(dx) > 0 and (ux is None or int(ux) == 3):        # 3 = cm
                    mm, mm_source = float(dx) * 10.0, "DICOM PhysicalDeltaX"
                    if dy is not None and float(dy) > 0 and (uy is None or int(uy) == 3) \
                            and abs(float(dy) / float(dx) - 1.0) > 0.01:
                        warnings_.append(f"pixels are not square (PhysicalDeltaX {float(dx) * 10:.4f} mm, "
                                         f"PhysicalDeltaY {float(dy) * 10:.4f} mm); the model assumes square pixels")
            else:
                # No region: a screen video wrapped as DICOM (e.g. Sante). Same as an MP4: the hand-measured box.
                box = MP4_CROP_BOXES.get((H, W))
                if box is not None:
                    box_source = f"MP4_CROP_BOXES[{H}x{W}] (DICOM without ultrasound regions)"
                warnings_.append("no 2D image region in SequenceOfUltrasoundRegions" +
                                 ("" if box is not None else f"; no crop box for {H}x{W} frames either"))
            if mm is None and ds.get("PixelSpacing") is not None:                          # (0028,0030), mm
                try:
                    row_mm, col_mm = (float(v) for v in ds.PixelSpacing)
                    if col_mm > 0:
                        mm, mm_source = col_mm, "DICOM PixelSpacing"
                except Exception:
                    pass
    else:
        box = MP4_CROP_BOXES.get((H, W))
        if box is not None:
            box_source = f"MP4_CROP_BOXES[{H}x{W}]"
        else:
            warnings_.append(f"no MP4 crop box for {H}x{W} frames (MP4_CROP_BOXES): the whole frame is used")

    # A box must be four whole numbers (y0, y1, x0, x1) inside the frame; anything else (an empty entry, a typo,
    # wrong number of values) is a warning and the whole frame is used, never an error that stops the analysis
    if box is not None:
        try:
            y0, y1, x0, x1 = (int(v) for v in box)
        except (TypeError, ValueError):
            warnings_.append(f"crop box {box!r} for {H}x{W} frames is not 4 numbers (y0, y1, x0, x1): the whole frame is used")
            box, box_source = None, None
        else:
            if not (0 <= y0 < y1 <= H and 0 <= x0 < x1 <= W):
                warnings_.append(f"crop box {box} is outside the {H}x{W} frame: the whole frame is used")
                box, box_source = None, None
    if box is None:
        box, box_source = (0, H, 0, W), "whole frame"
    y0, y1, x0, x1 = (int(v) for v in box)

    # Pixel size from depth / height. With a real crop box: its height. Without one: the full frame height, an
    # approximation (the frame also holds the app's bars and margins, so the pixel comes out too small and GA/EFW
    # too low; a warning says so). Better than the fixed default, which ignores the depth altogether.
    if mm is None and depth_cm is not None:
        if box_source != "whole frame":
            mm, mm_source = depth_cm * 10.0 / (y1 - y0), f"{protocol}-sweep depth {depth_cm:g} cm / box height {y1 - y0} px"
        else:
            mm, mm_source = depth_cm * 10.0 / H, f"{protocol}-sweep depth {depth_cm:g} cm / full frame height {H} px"
            warnings_.append(f"pixel size from the depth over the FULL frame height ({H} px): the frame includes more "
                             f"than the ultrasound image, so pixels come out too small and GA/EFW may be underestimated. "
                             f"Add a crop box for {H}x{W} frames (MP4_CROP_BOXES)")
    if mm is None:
        mm, mm_source = VSCAN_MM_PER_PX, "DEFAULT (VSCAN_MM_PER_PX)"
        warnings_.append(f"no pixel size from the file or from depth / height: using the default {VSCAN_MM_PER_PX} mm/px. "
                         f"GA and EFW can be wrong by weeks")

    # README sanity check: box height x mm/px should match the imaging depth within a few mm
    depth_seen_mm = (y1 - y0) * mm
    if depth_cm is not None and mm_source.startswith("DICOM") and box_source != "whole frame" \
            and abs(depth_seen_mm - depth_cm * 10) > 10:
        warnings_.append(f"box height x mm/px = {depth_seen_mm:.0f} mm, but the {protocol}-sweep protocol depth is "
                         f"{depth_cm * 10:.0f} mm")

    geo = {"sweep": name, "frame_size": [H, W], "box": [y0, y1, x0, x1], "box_source": box_source,
           "mm_per_px": round(mm, 5), "mm_source": mm_source, "image_height_mm": round(depth_seen_mm, 1),
           "protocol_sweeps": protocol, "protocol_depth_cm": depth_cm, "warnings": warnings_}
    print(f"{name}: crop {y1 - y0}x{x1 - x0} at ({y0},{x0}) [{box_source}], {mm:.4f} mm/px [{mm_source}]")
    print(f"   {name}: frame {H}x{W}, box y {y0}:{y1} x {x0}:{x1}, image height {depth_seen_mm:.1f} mm "
          f"(box height x mm/px), protocol depth "
          + (f"{depth_cm:g} cm for the {protocol}-sweep protocol" if depth_cm is not None else "unknown"))
    for w in warnings_:
        print(f"   WARNING {name}: {w}")
    return geo


# ==========================================
# 4. PIPELINE HELPER FUNCTIONS
# ==========================================
def standardize_video_resolution(input_path, output_path, max_dim=800):
    """Resizes high-resolution videos to a safe dimension for the AI."""
    print(f"  -> Checking dimensions for: {input_path}")

    cap = cv2.VideoCapture(input_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    # Already a safe size — just rename, no re-encode needed
    if max(width, height) <= max_dim:
        os.rename(input_path, output_path)
        return

    print(f"  -> Resizing high-res video from {width}x{height} to max {max_dim}px")

    # Let ffmpeg's scale filter do the whole resize+encode in one pass —
    # no per-frame Python loop, no cv2.VideoWriter software mp4v encoder.
    scale_filter = (
        f"scale='if(gt(iw,ih),{max_dim},-2)':'if(gt(iw,ih),-2,{max_dim})'"
    )

    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-vf", scale_filter,
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-an",
        output_path,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg resize failed: {result.stderr}")

    os.remove(input_path)
    gc.collect()

def _write_frame_stack_to_mp4(pixel_array, mp4_path, fps=30):
    if len(pixel_array.shape) < 3:
        raise ValueError("Expected a sweep (multiple frames), got a single image.")

    if FFMPEG_BIN is None:
        # No ffmpeg program (Android): OpenCV's own MP4 writer, same normalization
        result = android_compat.write_mp4_opencv(pixel_array, mp4_path, fps=fps)
        gc.collect()
        return result

    frames, height, width = pixel_array.shape[0], pixel_array.shape[1], pixel_array.shape[2]
    is_color = len(pixel_array.shape) == 4

    # Vectorized normalize over the WHOLE stack, once, not per-frame
    if pixel_array.dtype != np.uint8:
        lo, hi = pixel_array.min(), pixel_array.max()
        scale = 255.0 / max(hi - lo, 1)
        pixel_array = ((pixel_array.astype(np.float32) - lo) * scale).astype(np.uint8)

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24" if is_color else "gray",
        "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
        "-pix_fmt", "yuv420p",
        mp4_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    if is_color:
        # RGB -> BGR for all frames at once
        frame_bytes = pixel_array[..., ::-1].tobytes()
    else:
        frame_bytes = pixel_array.tobytes()

    proc.stdin.write(frame_bytes)
    proc.stdin.close()
    proc.wait()

    gc.collect()
    return mp4_path



_worker_ds = None

def _init_worker(dicom_path):
    global _worker_ds
    _worker_ds = pydicom.dcmread(dicom_path)

def _decode_frame_range(index_range):
    start, end = index_range
    frames = [pydicom.pixels.pixel_array(_worker_ds, index=i) for i in range(start, end)]
    return start, frames

def decode_all_frames_parallel(dicom_path, n_frames, max_workers=None):
    max_workers = max_workers or (os.cpu_count() or 4)
    chunk_size = math.ceil(n_frames / max_workers)
    ranges = [(i, min(i + chunk_size, n_frames)) for i in range(0, n_frames, chunk_size)]

    with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker, initargs=(dicom_path,)) as pool:
        results = list(pool.map(_decode_frame_range, ranges))

    results.sort(key=lambda r: r[0])
    all_frames = [f for _, chunk in results for f in chunk]
    return np.stack(all_frames)


def convert_mp4_to_npz(mp4_path, npz_path, scan_key=""):
    """Decodes an MP4 sweep into the .npz layout the placenta model expects:

        frames  (N, H, W) uint8  grayscale, pixel values as decoded (no normalisation)
        fps     float64 scalar
        scan_key, source         strings (session id / path of the mp4 it came from)

    The probe-calibration fields found in native .npz files (native_mm_per_px,
    scale_factor, output_mm_per_px) cannot be recovered from an MP4, so they
    are NOT written.

    The file is written to a temp name and renamed, so a crash can't leave a
    truncated .npz behind.
    """
    print(f"  -> Converting MP4 to NPZ for placenta: {mp4_path}")
    cap = cv2.VideoCapture(mp4_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {mp4_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"No frames decoded from {mp4_path}")

    stack = np.stack(frames)  # (N, H, W) uint8
    del frames

    os.makedirs(os.path.dirname(npz_path) or ".", exist_ok=True)
    tmp_path = npz_path + ".tmp"
    try:
        with open(tmp_path, "wb") as fh:
            np.savez(
                fh,
                frames=stack,
                fps=np.float64(fps),
                scan_key=np.str_(scan_key),
                source=np.str_(mp4_path),
            )
        os.replace(tmp_path, npz_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    print(f"     NPZ written: frames{stack.shape} {stack.dtype}, fps={fps:.3f}")
    del stack
    gc.collect()
    return npz_path
    
def convert_dicom_to_mp4(dicom_path, mp4_path):
    print(f"  -> Converting DICOM to MP4 via FFmpeg: {dicom_path}")
    t0 = time.perf_counter()

    # 1. Read ONLY the metadata (extremely fast, stops before reading pixel data)
    ds = pydicom.dcmread(dicom_path, stop_before_pixels=True)
    t1 = time.perf_counter()
    print(f"     dcmread (metadata only): {t1-t0:.2f}s | TransferSyntax={ds.file_meta.get('TransferSyntaxUID', 'unknown')}")

    # 2. Extract FPS
    fps = 30
    try:
        if "CineRate" in ds and ds.CineRate: fps = int(float(ds.CineRate))
        elif "RecommendedDisplayFrameRate" in ds and ds.RecommendedDisplayFrameRate: fps = int(float(ds.RecommendedDisplayFrameRate))
        elif "FrameTime" in ds and ds.FrameTime: fps = int(1000 / float(ds.FrameTime))
    except Exception as e:
        print(f"  -> WARNING: Could not parse frame rate, defaulting to 30. Error: {e}")

    # 3. Let FFmpeg do ALL the decompression and re-encoding natively in C
    cmd = [
        "ffmpeg", "-y",
        "-i", dicom_path,          # FFmpeg reads the DICOM directly
        "-r", str(fps),            # Apply the extracted frame rate
        "-c:v", "libx264", 
        "-preset", "ultrafast", 
        "-crf", "23",
        "-pix_fmt", "yuv420p",     # Force standard MP4 color format
        mp4_path
    ]
    
    proc = subprocess.run(cmd, capture_output=True, text=True)
    
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg DICOM decode/encode failed: {proc.stderr}")

    t2 = time.perf_counter()
    print(f"     FFmpeg End-to-End Decode+Encode: {t2-t1:.2f}s")
    
    # Clean up memory
    del ds
    gc.collect()
    
    return mp4_path


def convert_array_to_mp4(array_path, mp4_path, fps=30):
    """Converts a raw .npz (key 'frames') or .npy sweep array to MP4 so it can
    go through the same pipelines as any other sweep.
    """
    print(f"  -> Converting array sweep to MP4: {array_path}")
    ext = os.path.splitext(array_path)[1].lower()

    if ext == ".npz":
        with np.load(array_path, allow_pickle=False) as data:
            if "frames" in data.files:
                pixel_array = data["frames"]
            elif len(data.files) == 1:
                pixel_array = data[data.files[0]]
            else:
                raise ValueError(
                    f"{array_path}: no 'frames' key and multiple arrays present; "
                    f"ambiguous which to use ({data.files})."
                )
    elif ext == ".npy":
        pixel_array = np.load(array_path, allow_pickle=False)
    else:
        raise ValueError(f"convert_array_to_mp4 only handles .npz/.npy, got {ext}")

    result = _write_frame_stack_to_mp4(pixel_array, mp4_path, fps=fps)
    del pixel_array
    gc.collect()
    return result


# Raw-sweep array formats a user may upload; they are converted to MP4. A DICOM is NOT converted any more:
# it is stored as sweep_NN.dcm and its pixels are read directly by the models (load_sweep_frames).
# convert_dicom_to_mp4 is kept only for tools / manual use.
RAW_SWEEP_CONVERTERS = {
    ".npz": convert_array_to_mp4,
    ".npy": convert_array_to_mp4,
}


# ==============================================================
# 5. FASTAPI ENDPOINTS
# ==============================================================


TEMP_SESSION_DIR = "./temp_sessions"
os.makedirs(TEMP_SESSION_DIR, exist_ok=True)

# The "active patient session" used to live only in this variable, so any restart / reconnect of the
# AI device (power blip, container restart, crash) reset it to "" and every endpoint crashed with
# FileNotFoundError (os.makedirs('')). It is now mirrored to disk and restored on startup.
SESSION_POINTER_FILE = os.path.join(TEMP_SESSION_DIR, ".current_session.json")
MANIFEST_LOCK = threading.Lock()      # upload / delete both read-modify-write manifest.json
COMPUTE_LOCK = threading.Lock()       # only one analysis at a time (GPU / RAM)
COMPUTE_RUNNING_PATH = ""
RESULT_FILE = "result.json"
METRICS_FILE = "metrics.json"     # time + memory of each stage of the last analysis of this exam (see _build_metrics)


def _atomic_json_write(path: str, data):
    """Write JSON so a power cut / disconnect can never leave a half-written file."""
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _jsonable(obj):
    """QC results can hold numpy numbers; make them plain JSON types so the per-slot QC file is always written."""
    return json.loads(json.dumps(obj, default=lambda o: float(o) if hasattr(o, "__float__") else str(o)))


def _load_session_pointer() -> str:
    try:
        with open(SESSION_POINTER_FILE, "r") as f:
            path = json.load(f).get("path", "")
        return path if path and os.path.isdir(path) else ""
    except Exception:
        return ""


def _bind_session(path: str):
    """Make `path` the active patient session (in memory and on disk)."""
    global PATIENT_PATH_SESSION
    PATIENT_PATH_SESSION = path
    try:
        _atomic_json_write(SESSION_POINTER_FILE, {"path": path})
    except Exception:
        traceback.print_exc()


def _require_session_path(patient_id: str = None) -> str:
    """Active session folder, or a clear 409 the app can react to (it re-initializes and retries)."""
    path = PATIENT_PATH_SESSION
    if not path or not os.path.isdir(path):
        raise HTTPException(
            status_code=409,
            detail="SESSION_LOST: the AI device lost the active patient session (it probably restarted). Re-initialize the session and retry.",
        )
    # Never write one patient's scan into another patient's folder (stale pointer after a restart)
    if patient_id is not None and not os.path.basename(os.path.normpath(path)).startswith(f"{patient_id}_"):
        raise HTTPException(
            status_code=409,
            detail="SESSION_MISMATCH: the active session on the AI device belongs to a different patient. Re-initialize the session and retry.",
        )
    return path


# A marker file exists while an analysis runs. If the device dies mid-analysis it stays behind, and the next
# startup finds it: the exam is marked as interrupted (status.json) so nothing pretends it is still running.
COMPUTE_MARKER_FILE = "compute_running.json"
# Overview texts used when the background AI overview fails or is cut off by a restart (see _run_overview_job)
OVERVIEW_FAILED_TEXT = "Automatic clinical overview generation failed due to an error reaching the local AI engine."
OVERVIEW_INTERRUPTED_TEXT = "The AI overview could not be completed because the AI device restarted. The results above are complete."
INTERRUPTED_MSG = "The analysis was interrupted (the AI device restarted). Please run it again."
_PARTIAL_FILE_RE = re.compile(r"^temp_raw_.*|.*\.part\.[A-Za-z0-9]+$|.*\.tmp$")


def _cleanup_interrupted_files():
    """Startup: remove what an interrupted upload / write leaves behind, and flag interrupted analyses.
    Uploaded sweeps, the manifest and earlier results are never touched: every one of them is written under a
    temp name and renamed when complete, so whatever has its final name is complete."""
    removed, interrupted = 0, []
    for folder in glob.glob(os.path.join(TEMP_SESSION_DIR, "*")):
        if not os.path.isdir(folder):
            continue
        if os.path.isdir(os.path.join(folder, SWEEP_CACHE_DIRNAME)):      # decoded .npy left by a crash
            clear_sweep_cache(folder)
            removed += 1
        for name in os.listdir(folder):
            if _PARTIAL_FILE_RE.match(name):
                try:
                    os.remove(os.path.join(folder, name))
                    removed += 1
                except OSError:
                    pass
        # An overview that was still being written when the device stopped will never finish: say so
        result_path = os.path.join(folder, RESULT_FILE)
        if os.path.exists(result_path):
            try:
                with open(result_path, "r") as f:
                    saved = json.load(f)
                if (saved.get("data") or {}).get("overview_status") == "pending":
                    saved["data"]["overview_status"] = "failed"
                    saved["data"]["ai_overview"] = OVERVIEW_INTERRUPTED_TEXT
                    _atomic_json_write(result_path, saved)
                    print(f"Startup: the AI overview of {os.path.basename(folder)} was interrupted; marked as failed.")
            except Exception:
                traceback.print_exc()
        marker = os.path.join(folder, COMPUTE_MARKER_FILE)
        if os.path.exists(marker):
            interrupted.append(os.path.basename(folder))
            try:
                _atomic_json_write(os.path.join(folder, "status.json"),
                                   {"message": INTERRUPTED_MSG, "partial": {}, "interrupted": True})
                os.remove(marker)
            except OSError:
                traceback.print_exc()
    if removed:
        print(f"Startup cleanup: removed {removed} incomplete temp file(s) left by an interrupted upload or write.")
    for name in interrupted:
        print(f"WARNING: the analysis of {name} was interrupted by a restart; it must be run again.")


_cleanup_interrupted_files()
PATIENT_PATH_SESSION = _load_session_pointer()

class InitSessionRequest(BaseModel):
    patient_id: str
    patient_date: str
    clear: bool = False  # NEW: flag to determine if we wipe the folder

@app.post("/api/init_session")
def init_session(request: InitSessionRequest):
    """Called when starting a new scan or explicitly clearing one."""

    patient_path = os.path.join(TEMP_SESSION_DIR, f"{request.patient_id}_{request.patient_date}")

    # Don't wipe a folder while an analysis is running on it
    if request.clear and COMPUTE_RUNNING_PATH and os.path.normpath(COMPUTE_RUNNING_PATH) == os.path.normpath(patient_path):
        raise HTTPException(status_code=409, detail="ALREADY_RUNNING: an analysis is running for this patient; it can't be cleared now.")

    # Only delete the folder if clear is True
    if request.clear and os.path.exists(patient_path):
        shutil.rmtree(patient_path, ignore_errors=True)

    os.makedirs(patient_path, exist_ok=True)
    _bind_session(patient_path)

    return {"status": "success", "message": "Session initialized.", "cleared": request.clear}

def extract_dicom_sort_key(filepath: str, default_name: str):
    """Safely extracts the internal DICOM time for chronological sorting."""
    try:
        ds = pydicom.dcmread(filepath, stop_before_pixels=True)
        # Prioritize AcquisitionTime, then ContentTime, then SeriesTime
        time_val = getattr(ds, 'AcquisitionTime', None) or getattr(ds, 'ContentTime', None) or getattr(ds, 'SeriesTime', None)
        if time_val:
            return float(time_val)
    except Exception:
        pass
    return default_name

import sys
import os

# ==========================================
# RECORDING QC: GenAIMIX dev7 (package genaimix_qc_dev5, installed from the dev7 r2 wheels)
# ==========================================
# AIMIX_QC_ENGINE selects the QC run at upload:
#   dev7    (default) the dev7 package, run on the STORED sweep (sweep_NN.mp4 / .dcm) after it is saved and
#           closed, in a child process with a timeout (worker.run_saved_sweep), as its README asks
#   off     no QC
# (The previous qc_package QC was removed.)
# The dev7 QC never says "pass": the best result is "no actionable issue detected". Only its objective
# recording flags are warnings; notices are information (never a retake). The package also computes its 8
# experimental image checks (it has no switch to turn them off); AIMIX does not use them: they are dropped from
# the stored result, the upload response and the app.
QC_ENGINE = os.environ.get("AIMIX_QC_ENGINE", "dev7").strip().lower()
if QC_ENGINE not in ("dev7", "off"):
    print(f"WARNING: AIMIX_QC_ENGINE={QC_ENGINE!r} is not dev7 / off; using 'dev7'.")
    QC_ENGINE = "dev7"
QC_DEV7_TIMEOUT_S = _env_float("AIMIX_QC_TIMEOUT_S") or 90.0      # child-process limit per sweep
# The 10-second minimum (RECORDING_TOO_SHORT -> record again) applies only when the scanning protocol requires it.
# README: "only with caller-confirmed protocol applicability ... never inferred from a device or app clip setting".
QC_DEV7_10S_RULE = os.environ.get("AIMIX_QC_10S_RULE", "0").strip() == "1"
QC_DEV7_JOBS_DIRNAME = "qc_jobs"        # per-session scratch folder of the worker (its files are removed)
# One QC at a time on the device. Each upload request waits for its own QC (the nurse sees the result before
# the next scan), but two requests can still arrive together (double tap, a second tablet, a retry after a
# dropped connection); without this lock they would run two QC processes side by side. A request waits at most
# one full QC (+ margin) for the lock, then reports "not checked" instead of hanging past the tablet's timeout.
# 60 s: waiting + this sweep's own QC (at most QC_DEV7_TIMEOUT_S) stays under the tablet's 180 s upload timeout
# even when the QC ahead hangs until its limit. A normal QC takes seconds, so a real wait is far shorter.
QC_DEV7_LOCK = threading.Lock()
QC_DEV7_LOCK_WAIT_S = 60.0

# Where the QC code is read from: the QC team's folder, as delivered (unzipped next to main.py), instead of
# installed wheels. Only two sub-folders are used:
#   baseline/  -> package genaimix_qc       (frozen base: decoding, measurements, objective flags)
#   src/       -> package genaimix_qc_dev5  (dev7: fan detection, experimental checks, cards, worker)
# AIMIX_QC_DIR can point elsewhere. Both folders go first on sys.path (this process) AND on PYTHONPATH,
# because the worker starts a NEW Python process (python -m genaimix_qc_dev5.cli) that must find them too.
# Being first, the folder wins over any copy installed with pip.
QC_DEV7_DIR = os.path.abspath(os.environ.get("AIMIX_QC_DIR", "").strip()
                              or os.path.join(os.path.dirname(os.path.abspath(__file__)), "GenAIMIX_dev7_r2_Soufiane"))
QC_DEV7_CODE_DIRS = [os.path.join(QC_DEV7_DIR, "baseline"), os.path.join(QC_DEV7_DIR, "src")]


def _use_qc_dev7_folder() -> bool:
    """Makes the QC folder importable here and in the worker's child process. False if the folder is missing
    (then every sweep is saved and shown as "Video not checked", with the reason in the console)."""
    missing = [d for d in QC_DEV7_CODE_DIRS if not os.path.isdir(d)]
    if missing:
        print(f"WARNING: QC folder not found ({', '.join(missing)}). Unzip AIMIX_QC_dev7_r2 next to main.py "
              f"or set AIMIX_QC_DIR. Sweeps will be saved but not checked.")
        return False
    for d in reversed(QC_DEV7_CODE_DIRS):
        if d in sys.path:
            sys.path.remove(d)
        sys.path.insert(0, d)
    others = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p not in QC_DEV7_CODE_DIRS]
    os.environ["PYTHONPATH"] = os.pathsep.join(QC_DEV7_CODE_DIRS + others)
    return True


# The QC's experimental preview (automatic fan, a second set of per-frame measurements inside it, and the
# experimental cards) is never shown in AIMIX, so it is not computed: GENAIMIX_QC_SKIP_RESEARCH_PREVIEW=1 is read by
# the QC package (from the version with that switch; an older package ignores it and still computes the preview,
# which AIMIX then discards as before). The objective flags and notices the nurse sees are not affected.
# AIMIX_QC_RESEARCH_PREVIEW=1 computes it again (e.g. for the QC team's research).
QC_DEV7_RESEARCH_PREVIEW = os.environ.get("AIMIX_QC_RESEARCH_PREVIEW", "0") == "1"
if QC_DEV7_RESEARCH_PREVIEW:
    os.environ.pop("GENAIMIX_QC_SKIP_RESEARCH_PREVIEW", None)
else:
    os.environ["GENAIMIX_QC_SKIP_RESEARCH_PREVIEW"] = "1"     # inherited by the QC worker's child process

if QC_ENGINE == "dev7" and _use_qc_dev7_folder():
    print(f"Recording QC code: {QC_DEV7_DIR}  (experimental preview "
          f"{'computed' if QC_DEV7_RESEARCH_PREVIEW else 'skipped'})")
    # Android: no python executable for the QC's child process -> the same CLI work on a thread (android_compat)
    android_compat.install_inprocess_qc()
print(f"Recording QC engine: {QC_ENGINE}" + (f" (timeout {QC_DEV7_TIMEOUT_S:g} s, 10-second rule "
      f"{'on' if QC_DEV7_10S_RULE else 'off'})" if QC_ENGINE == "dev7" else ""))

# What the sweep screen shows for each state (badge text, colour tone). The QC's own message for each flag is
# shown under the badge (README: "Display the supplied message/action").
QC_DEV7_DISPLAY = {
    "ok":          {"tone": "ok",          "badge": "No problems found",
                    "detail": "Basic video checks only. This does not guarantee the video is OK."},
    "review":      {"tone": "review",      "badge": "Please check this video", "detail": None},
    "repeat":      {"tone": "problem",     "badge": "Please record again",     "detail": None},
    "unreadable":  {"tone": "problem",     "badge": "Video could not be read", "detail": None},
    "unavailable": {"tone": "unavailable", "badge": "Video not checked",       "detail": None},
}
# Parts of the QC result that only hold the experimental checks (fan detection, region measurements, the 8
# checks and their cards); left out of qc_sweep_NN.json
QC_DEV7_EXPERIMENTAL_KEYS = ("experimental_preview", "experimental", "cone_assessment", "region_measurements")
QC_DEV7_UNAVAILABLE_MSG = "Automatic QC unavailable. Please check the recording."   # the QC's own wording

# Objective flag (reason_code) -> state. Codes the QC does not list here fall back to their action.
QC_DEV7_STATE_BY_CODE = {
    "RECORDING_TOO_SHORT": "repeat",          # 10-second rule on, reliable duration < 10 s (repeat_recommended)
    "VIDEO_DECODING_FAILED": "unreadable",    # the decoder rejected a frame
    "QC_UNAVAILABLE": "unavailable",          # unsupported file, timeout, software error
    "BLANK_IMAGES_DETECTED": "review",        # every original pixel exactly 0
    "REPEATED_IMAGES_DETECTED": "review",     # an original frame bit-for-bit equal to the previous one
    "DURATION_UNAVAILABLE": "review",         # 10-second rule on, duration could not be verified
}
QC_DEV7_STATE_BY_ACTION = {"RECORDING_PROBLEM": "unreadable", "QC_UNAVAILABLE": "unavailable",
                           "REVIEW_RECORDING": "review"}
# Notices not shown to the nurse. IMAGE_REGION_UNAVAILABLE appears on every recording because AIMIX gives the QC
# no reviewed fan mask (IMAGE_REGION_UNVERIFIED is its twin from the experimental channel, off by default).
QC_DEV7_HIDDEN_NOTICES = {"IMAGE_REGION_UNAVAILABLE", "IMAGE_REGION_UNVERIFIED"}
# The QC merges several notices into one that carries the region message; the others get their own message back
QC_DEV7_NOTICE_MESSAGES = {"NATIVE_PIXEL_CHECK_UNAVAILABLE": "Some image checks are unavailable.",
                           "APPEARANCE_REVIEW_UNAVAILABLE": "Some image checks are unavailable."}


def _qc_dev7_notice_messages(notice: dict) -> list:
    """Messages to show for one QC notice, after removing the hidden ones (also inside a merged notice)."""
    merged = ((notice.get("technical_evidence") or {}).get("unavailable_checks")) or []
    if merged:
        codes = [e.get("reason_code") for e in merged]
    else:
        codes = [notice.get("reason_code")]
    out = []
    for code in codes:
        if code in QC_DEV7_HIDDEN_NOTICES:
            continue
        msg = notice.get("message") if len(codes) == 1 and code == notice.get("reason_code") \
            else QC_DEV7_NOTICE_MESSAGES.get(code)
        if msg:
            out.append(msg)
    return out


def summarize_qc_dev7(job: dict | None) -> dict:
    """dev7 worker job envelope -> what the app shows for one sweep:
    {state, tone, badge, detail, messages, flag_codes, notices, quality_ok, uncertain, message}.
      state      ok / review / repeat / unreadable / unavailable (from the FIRST objective flag; the QC sorts
                 them most serious first: recording problem > QC unavailable > review recording)
      messages   the QC's own message of every flag, in that order
      notices    informational notices (what could not be checked), shown behind "Details"
      quality_ok False only for repeat / unreadable (the slot can be replaced, as the old "low quality")
      uncertain  True for unavailable (grey)"""
    result = (job or {}).get("result") if isinstance(job, dict) else None
    flags, notices = [], []
    if isinstance(result, dict):
        flags = list(result.get("objective_recording_flags") or [])
        # Opt-in channel, empty with the default configuration; shown like the objective flags if ever enabled
        flags += list((result.get("nurse_review") or {}).get("flags") or [])
        for n in list(result.get("recording_assessment_notices") or []) + \
                 list((result.get("nurse_review") or {}).get("notices") or []):
            for msg in _qc_dev7_notice_messages(n):
                if msg not in notices:
                    notices.append(msg)

    if not isinstance(result, dict):
        # No report at all (package missing, timeout, crash): the recording is kept, just not checked
        state, messages, codes = "unavailable", [QC_DEV7_UNAVAILABLE_MSG], ["QC_UNAVAILABLE"]
    elif not flags:
        state, messages, codes = "ok", [], []
    else:
        first = flags[0]
        state = QC_DEV7_STATE_BY_CODE.get(first.get("reason_code")) \
            or QC_DEV7_STATE_BY_ACTION.get(first.get("action"), "review")
        if state == "unreadable" and first.get("repeat_recommended"):
            state = "repeat"
        messages = list(dict.fromkeys(f.get("message") for f in flags if f.get("message")))
        codes = [f.get("reason_code") for f in flags]

    display = QC_DEV7_DISPLAY[state]
    return {
        "engine": "dev7", "state": state, "tone": display["tone"], "badge": display["badge"],
        "detail": display["detail"], "messages": messages, "flag_codes": codes,
        "notices": notices,
        "quality_ok": state not in ("repeat", "unreadable"),
        "uncertain": state == "unavailable",
        "message": " ".join(messages) or None,      # old single-message field (qc_message)
    }


def _print_qc_inputs(job: dict | None) -> None:
    """Console dump of what the dev7 QC itself read and used (MP4 or DICOM): decoder, timing, frames, region.
    When the QC refused the file (e.g. an unsupported DICOM profile) it measured nothing, so only the reason prints."""
    res = (job or {}).get("result") or {}
    base = res.get("baseline") or {}
    md = base.get("metadata")
    if not md:
        err = base.get("error") or {}
        print(f"  QC read nothing: baseline status {base.get('status')}"
              + (f", {err.get('type')} at {err.get('stage')}: {err.get('message')}" if err else ""))
        return
    print(f"  QC input:  {md.get('format')}  {md.get('manufacturer')!r} / {md.get('device')!r}  "
          f"{md.get('width')}x{md.get('height')}  declared {md.get('declared_frames')} frames, "
          f"decoded {md.get('decoded_frames')}")
    print(f"  QC decode: {md.get('decoder_profile')}  photometric {md.get('photometric_interpretation')}  "
          f"transfer syntax {md.get('transfer_syntax')}")
    print(f"  QC timing: {md.get('timestamps_source')}  FrameTime {md.get('frame_time_ms')} ms  "
          f"nominal fps {md.get('nominal_fps')}")
    print(f"  QC acquisition tags (copied, not used): {md.get('acquisition')}")
    integ = base.get("recording_integrity") or {}
    print(f"  QC integrity: {integ.get('status')}  duration {integ.get('duration_s')} s  "
          f"observed fps {integ.get('observed_fps')}  timestamps {integ.get('timestamp_status')}  "
          f"missing frames {integ.get('missing_frames')}  frame interval min/median/max "
          f"{integ.get('frame_interval_min_s')}/{integ.get('frame_interval_median_s')}/{integ.get('frame_interval_max_s')} s  "
          f"10 s rule {(integ.get('protocol_duration') or {}).get('status')}")
    reg = base.get("measurement_region") or {}
    print(f"  QC measurement region: {reg.get('status')}  ({reg.get('reason') or reg.get('source') or ''})")
    cone = res.get("cone_assessment") or {}
    if (res.get("experimental_preview") or {}).get("status") == "SKIPPED":
        print("  QC automatic fan + experimental cards: skipped (not used by AIMIX)")
        return
    print(f"  QC automatic fan: {cone.get('status')}  area {cone.get('area_fraction')}  "
          f"reliability {cone.get('reliability')}")


def run_qc_dev7(sweep_path: str, patient_path: str, sweep_number: int) -> tuple[dict, dict]:
    """Runs the dev7 QC on a stored sweep in a child process. Never raises.
    Returns (app, record): `app` = summarize_qc_dev7(job); `record` = what is written to qc_sweep_NN.json."""
    t0 = time.perf_counter()
    job = None
    locked = False
    lock_wait = None
    try:
        from genaimix_qc_dev5.worker import run_saved_sweep
        t_lock = time.perf_counter()
        locked = QC_DEV7_LOCK.acquire(timeout=QC_DEV7_LOCK_WAIT_S)
        lock_wait = time.perf_counter() - t_lock
        if not locked:
            raise TimeoutError(f"another sweep's QC was still running after {QC_DEV7_LOCK_WAIT_S:g} s")
        job = run_saved_sweep(
            sweep_path, os.path.join(patient_path, QC_DEV7_JOBS_DIRNAME),
            sweep_id=f"sweep_{sweep_number:02d}", completed=True, timeout=QC_DEV7_TIMEOUT_S,
            baseline_config={"recording_protocol_applies": True} if QC_DEV7_10S_RULE else None)
        # The worker also writes the job to its own file; the result is kept in qc_sweep_NN.json instead
        if job.get("result_path"):
            try:
                os.remove(job["result_path"])
            except OSError:
                pass
    except ImportError as e:
        print(f"WARNING: dev7 QC code (genaimix_qc_dev5) not found in {QC_DEV7_DIR} ({e}). Sweep kept, not checked.")
        job = {"job_status": "QC_UNAVAILABLE", "result": None, "error": f"ImportError: {e}"}
    except Exception as e:
        traceback.print_exc()
        job = {"job_status": "QC_UNAVAILABLE", "result": None, "error": f"{type(e).__name__}: {e}"}
    finally:
        if locked:
            QC_DEV7_LOCK.release()

    app = summarize_qc_dev7(job)
    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 50)
    print(f"RECORDING QC (dev7) FOR: {os.path.basename(sweep_path)}   job: {job.get('job_status')}   "
          f"{elapsed:.2f} s")
    print(f"STATE: {app['state']}  ->  {app['badge']}")
    for m in app["messages"]:
        print(f"  flag:   {m}")
    for n in app["notices"]:
        print(f"  notice: {n}")
    if job.get("error"):
        print(f"  error:  {job['error']}")
    _print_qc_inputs(job)
    print("=" * 50 + "\n")

    record = {
        "kind": "dev7",
        "job": {k: job.get(k) for k in ("job_status", "error", "elapsed_seconds", "input_unchanged",
                                         "recording_sha256", "sweep_id")},
        "settings": {"timeout_s": QC_DEV7_TIMEOUT_S, "ten_second_rule": QC_DEV7_10S_RULE},
        # Where the QC time went: waiting for another sweep's QC, the worker process (start + import + read +
        # measure, as the QC itself reports it), and everything in run_qc_dev7
        "timing": {"lock_wait_s": None if lock_wait is None else round(lock_wait, 3),
                   "worker_s": job.get("elapsed_seconds"), "total_s": round(elapsed, 3)},
        # The QC result without its experimental part (not used by AIMIX; see QC_ENGINE above)
        "result": {k: v for k, v in job["result"].items() if k not in QC_DEV7_EXPERIMENTAL_KEYS}
                  if isinstance(job.get("result"), dict) else None,
        "app": app,
    }
    return app, record

def _partial_path(final_path: str) -> str:
    """Temp name next to final_path that keeps the extension (ffmpeg picks the format from it):
    sweep_03.mp4 -> sweep_03.part.mp4. Leftovers are removed at startup (_cleanup_interrupted_files)."""
    stem, ext = os.path.splitext(final_path)
    return f"{stem}.part{ext}"


def _finalize_uploaded_sweep(temp_path: str, final_mp4_path: str) -> None:
    """Move a directly uploaded video to its contract name (sweep_NN.mp4).

    The upload keeps its original name only in temp_raw_<name>; nothing downstream may depend on that name.
    A stale DICOM sidecar from an earlier upload of the same slot is removed, because the compute step
    prefers sweep_NN.dcm over sweep_NN.mp4 and would otherwise read the OLD sweep.
    """
    ext = os.path.splitext(temp_path)[1].lower()
    if ext == ".mp4":
        os.replace(temp_path, final_mp4_path)
    else:
        # Other containers (.avi, .mov, ...): re-encode to H.264 MP4 under a temp name, then rename, so a crash
        # mid-encode never leaves a truncated sweep_NN.mp4 that the manifest already points to.
        part = _partial_path(final_mp4_path)
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", temp_path, "-c:v", "libx264", "-preset", "ultrafast",
                 "-crf", "23", "-pix_fmt", "yuv420p", "-an", part],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            os.replace(part, final_mp4_path)
        finally:
            if os.path.exists(part):
                os.remove(part)
        os.remove(temp_path)
    stale_dcm = os.path.splitext(final_mp4_path)[0] + ".dcm"
    if os.path.exists(stale_dcm):
        os.remove(stale_dcm)


@app.post("/api/upload_single")
def upload_single(request: Request, file: UploadFile = File(...), patient_id: str = Form(...),
                  slot_index: int = Form(...)):
    # Step times of this upload, printed and appended to <session>/metrics.json (see _save_upload_metrics)
    t_start = time.perf_counter()
    t_request = getattr(request.state, "t_request_start", None)
    steps = {"receive_file_s": round(t_start - t_request, 3) if t_request is not None else None}
    t_step = [t_start]

    def mark(step):
        now = time.perf_counter()
        steps[step] = round(now - t_step[0], 3)
        t_step[0] = now

    status, file_mb, qc_app = "error", 0.0, None
    patient_path = _require_session_path(patient_id)
    
    # Store the raw incoming upload temporarily
    original_temp_path = os.path.join(patient_path, f"temp_raw_{os.path.basename(file.filename)}")
    print("Uploading new file named originally> ", original_temp_path)
    
    # ENFORCED NAMING CONTRACT: sweep_01.mp4, sweep_02.mp4, etc., strictly lowercase
    sweep_number = slot_index + 1
    sweep_filename = f"sweep_{sweep_number:02d}.mp4"
    final_mp4_path = os.path.join(patient_path, sweep_filename)

    upload_ext = os.path.splitext(original_temp_path)[1].lower()
    if upload_ext == ".dcm":
        # A DICOM sweep is stored as it is (sweep_NN.dcm) and read directly by the models; no MP4 is made.
        sweep_filename = f"sweep_{sweep_number:02d}.dcm"

    try:
        with open(original_temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        file_mb = os.path.getsize(original_temp_path) / 1e6
        mark("save_to_disk_s")

        # A DICOM the models cannot read (single image, unsupported pixel format, no decoder for its
        # compression) is refused now, while the nurse can still repeat or re-export it.
        if upload_ext == ".dcm":
            try:
                check_dicom_sweep(original_temp_path, label=f"sweep_{sweep_number:02d}.dcm")
            except SweepFormatError as e:
                os.remove(original_temp_path)
                status = "refused_dicom_unreadable"
                raise HTTPException(status_code=422, detail=f"DICOM_UNREADABLE: {e}")
            mark("dicom_check_s")

        # The QC result is stored per slot (qc_sweep_NN.json) together with what the app was shown ("app"), so a
        # restart can show the same state again. A re-upload of the same slot without a QC result removes the old
        # file, so a stale result is never kept.
        qc_file = os.path.join(patient_path, f"qc_sweep_{sweep_number:02d}.json")
        quality_ok, qc_message, qc_uncertain, qc_app = True, None, False, None
        # dev7: runs below, on the stored sweep (after it is saved and closed)

        # Store the sweep under its contract name. Every path writes a temp file first and renames it
        # (os.replace is atomic), so a crash / power cut never leaves a half-written sweep file.
        if upload_ext == ".dcm":
            os.replace(original_temp_path, os.path.join(patient_path, sweep_filename))
            if os.path.exists(final_mp4_path):             # an earlier MP4 upload of this slot
                os.remove(final_mp4_path)
        elif upload_ext in RAW_SWEEP_CONVERTERS:
            # .npz / .npy -> MP4 (temp name, then rename); they have no further use once converted
            part = _partial_path(final_mp4_path)
            try:
                RAW_SWEEP_CONVERTERS[upload_ext](original_temp_path, part)
                os.replace(part, final_mp4_path)
            finally:
                if os.path.exists(part):
                    os.remove(part)
            os.remove(original_temp_path)
            stale_dcm = os.path.splitext(final_mp4_path)[0] + ".dcm"
            if os.path.exists(stale_dcm):
                os.remove(stale_dcm)
        else:
            if FFMPEG_BIN is None and upload_ext != ".mp4":
                # No ffmpeg program to re-encode .avi / .mov ... into MP4 (always the case in the Android app)
                os.remove(original_temp_path)
                status = "refused_unsupported_format"
                raise HTTPException(status_code=415, detail=f"UNSUPPORTED_FORMAT: {upload_ext or 'no extension'} "
                                    f"videos cannot be converted on this device. Please send MP4 or DICOM.")
            # rn we don't resize
            #standardize_video_resolution(original_temp_path, final_mp4_path)
            # Directly uploaded video: rename it to the contract name (sweep_NN.mp4). Before this fix the file
            # stayed as temp_raw_<original>.mp4 while the manifest claimed sweep_NN.mp4.
            _finalize_uploaded_sweep(original_temp_path, final_mp4_path)
        mark("store_sweep_s")

        # Update manifest
        manifest_path = os.path.join(patient_path, "manifest.json")
        with MANIFEST_LOCK:
            manifest = {"slots": {}}
            if os.path.exists(manifest_path):
                try:
                    with open(manifest_path, "r") as f:
                        manifest = json.load(f)
                except Exception:
                    manifest = {"slots": {}}   # corrupt manifest (interrupted write): start clean
            manifest.setdefault("slots", {})[str(slot_index)] = sweep_filename
            _atomic_json_write(manifest_path, manifest)
        mark("manifest_s")

        # --- RECORDING QC (dev7) on the stored file; before the background decode, so the two don't compete ---
        if QC_ENGINE == "dev7":
            qc_app, qc_record = run_qc_dev7(os.path.join(patient_path, sweep_filename), patient_path, sweep_number)
            quality_ok, qc_message, qc_uncertain = qc_app["quality_ok"], qc_app["message"], qc_app["uncertain"]
            try:
                _atomic_json_write(qc_file, _jsonable(qc_record))
            except Exception:
                traceback.print_exc()
            mark("qc_s")
            steps["qc_detail"] = qc_record.get("timing")
        elif QC_ENGINE == "off" and os.path.exists(qc_file):
            os.remove(qc_file)

        # Decode-once cache: forget this slot's previous file, start decoding the new one in the background
        for ext in SWEEP_EXTS:
            remove_sweep_cache(os.path.join(patient_path, f"sweep_{sweep_number:02d}{ext}"))
        prefetch_sweep(os.path.join(patient_path, sweep_filename))
        mark("start_background_decode_s")
        status = "success"

        return {
            "status": "success",
            "message": f"File saved to slot {slot_index} as {sweep_filename}.",
            "quality_ok": quality_ok,
            "qc_message": qc_message,
            # True when the scan is accepted but the quality check could NOT evaluate it ("Check unavailable...").
            # The app shows it in grey: neither a pass (green) nor a failure (red).
            "qc_uncertain": qc_uncertain,
            # What the sweep screen shows (state, badge, tone, messages, notices).
            # None when the QC is off; quality_ok / qc_message / qc_uncertain stay for older app versions.
            "qc": qc_app,
        }

    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        if os.path.exists(original_temp_path): os.remove(original_temp_path)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        steps["total_on_device_s"] = round(time.perf_counter() - t_start, 3)
        if steps["receive_file_s"] is not None:
            steps["total_with_receive_s"] = round(steps["total_on_device_s"] + steps["receive_file_s"], 3)
        _save_upload_metrics(patient_path, {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "sweep": sweep_filename,
            "slot_index": slot_index, "file": os.path.basename(file.filename or ""),
            "file_mb": round(file_mb, 2), "status": status,
            "qc_state": (qc_app or {}).get("state"), "steps": steps})


METRICS_LOCK = threading.Lock()


def _read_upload_metrics(patient_path: str) -> list:
    """The "uploads" list of metrics.json (step times of every upload), so a new analysis keeps it."""
    try:
        with open(os.path.join(patient_path, METRICS_FILE), "r") as f:
            return json.load(f).get("uploads") or []
    except Exception:
        return []


def _save_upload_metrics(patient_path: str, entry: dict) -> None:
    """Prints one upload's step times and appends them to <session>/metrics.json ("uploads": one entry per
    upload, re-uploads included). Never raises: timing must not break an upload."""
    try:
        s = entry["steps"]
        parts = [f"{k[:-2]} {v:.2f}s" for k, v in s.items() if k.endswith("_s") and isinstance(v, (int, float))]
        print(f"[TIMING] {entry['sweep']} ({entry['file_mb']} MB, {entry['status']}): " + ", ".join(parts))
        if s.get("qc_detail"):
            q = s["qc_detail"]
            print(f"[TIMING]    QC: waited for lock {q.get('lock_wait_s')}s, worker {q.get('worker_s')}s, "
                  f"total {q.get('total_s')}s")
        path = os.path.join(patient_path, "metrics.json")
        with METRICS_LOCK:
            data = {}
            if os.path.exists(path):
                try:
                    with open(path, "r") as f:
                        data = json.load(f)
                except Exception:
                    data = {}
            data.setdefault("uploads", []).append(entry)
            _atomic_json_write(path, _jsonable(data))
    except Exception:
        traceback.print_exc()


class DeleteSweepRequest(BaseModel):
    patient_id: str
    file_name: str
    slot_index: int

@app.post("/api/delete_sweep")
def delete_sweep(request: DeleteSweepRequest):
    patient_path = _require_session_path(request.patient_id)
    manifest_path = os.path.join(patient_path, "manifest.json")

    # Files are stored by slot (sweep_NN.mp4 / sweep_NN.dcm), not by the client's original file name.
    sweep_stem = os.path.join(patient_path, f"sweep_{request.slot_index + 1:02d}")

    with MANIFEST_LOCK:
      if os.path.exists(manifest_path):
        with open(manifest_path, "r") as f:
            manifest = json.load(f)

        slot_key = str(request.slot_index)
        if slot_key in manifest.get("slots", {}):
            del manifest["slots"][slot_key]
            _atomic_json_write(manifest_path, manifest)
            try:
                os.remove(os.path.join(patient_path, f"qc_sweep_{request.slot_index + 1:02d}.json"))
            except FileNotFoundError:
                pass

            for ext in (".mp4", ".dcm"):
                remove_sweep_cache(sweep_stem + ext)
                try:
                    os.remove(sweep_stem + ext)
                except FileNotFoundError:
                    pass

            return {"status": "success", "message": f"Emptied slot {slot_key}."}

    raise HTTPException(status_code=404, detail="Slot not found.")

class ComputeRequest(BaseModel):
    patient_id: str
    patient_date: str


def set_status(msg: str, partial: dict = None):
    """Writes the real-time status to a temporary file for the frontend to read.

    `partial` carries whichever model results are ready so far (e.g. GA/EFW
    once the vision model finishes, then fetal position, then placenta) so
    the frontend can show a teaser of results while the rest of the pipeline
    keeps running. Each call merges into what's already there instead of
    overwriting it, so earlier stages' results aren't lost by later status
    updates that don't pass any new partial data.
    """
    global PATIENT_PATH_SESSION
    if not PATIENT_PATH_SESSION:
        return
    status_file = os.path.join(PATIENT_PATH_SESSION, "status.json")
    try:
        existing_partial = {}
        if os.path.exists(status_file):
            try:
                with open(status_file, "r") as f:
                    existing_partial = json.load(f).get("partial", {}) or {}
            except Exception:
                existing_partial = {}
        if partial:
            existing_partial.update(partial)
        _atomic_json_write(status_file, {"message": msg, "partial": existing_partial})
    except Exception:
        pass

@app.get("/api/status/{patient_id}/{patient_date}")
def get_status(patient_id: str, patient_date: str):
    """Frontend calls this every 2 seconds to get the real-time pipeline status."""
    patient_path = os.path.join(TEMP_SESSION_DIR, f"{patient_id}_{patient_date}")
    status_file = os.path.join(patient_path, "status.json")
    if os.path.exists(status_file):
        try:
            with open(status_file, "r") as f:
                data = json.load(f)
                return {
                    "status": "success",
                    "message": data.get("message", "Processing..."),
                    "partial": data.get("partial", {}),
                }
        except Exception:
            pass
    return {"status": "success", "message": "Initializing Pipeline...", "partial": {}}




def _build_metrics(request, exam_sweeps, stages, total_seconds, overview_job_id, mock_rag):
    """Contents of metrics.json for one analysis. Two kinds of memory, both in MB:
      process_ram_*  RSS of this Python process (models, decoded frames); what the console table shows
      system_used_*  memory in use on the whole device (all processes: Ollama, ONNX Runtime GPU buffers, ...);
                     on the Jetson CPU and GPU share it, so this is what decides whether the device runs out."""
    return {
        "patient_id": request.patient_id,
        "patient_date": request.patient_date,
        "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "device": {"system_total_mb": round(get_system_total_mb(), 1)},
        "config": {"deployment_center": os.environ.get("DEPLOYMENT_CENTER", "barcelona").strip().lower(),
                   "mp4_decoder": MP4_DECODER, "sweep_cache": SWEEP_CACHE, "sweep_cache_prefetch": SWEEP_CACHE_PREFETCH},
        "n_sweeps": len(exam_sweeps),
        "total_seconds": round(total_seconds, 3),        # models only; the overview runs afterwards (see "overview")
        "stages": [st.as_metrics() for st in stages],
        "sweeps": pop_decode_metrics([p for _, p in exam_sweeps]),
        "overview": ({"job_id": overview_job_id, "status": "pending"} if overview_job_id
                     else {"status": "mock" if mock_rag else "not run"}),
    }


@app.post("/api/compute")
def compute_session(request: ComputeRequest):
    """Guards the pipeline: right folder, one run at a time, and the result is saved to disk so the
    app can still fetch it (GET /api/result/...) if the connection dropped while it was running."""
    global COMPUTE_RUNNING_PATH
    patient_path = os.path.join(TEMP_SESSION_DIR, f"{request.patient_id}_{request.patient_date}")
    if not os.path.isdir(patient_path):
        raise HTTPException(status_code=400, detail="No sweeps found for this patient.")
    if not COMPUTE_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="ALREADY_RUNNING: an analysis is already in progress on the AI device.")
    overview_job = None
    try:
        # A previous exam's overview may still be running in the background. It uses the RAG + Llama, which this
        # analysis unloads to free RAM, so let it finish first (it is time-limited by OLLAMA_TIMEOUT_S).
        t_wait = time.perf_counter()
        _wait_for_overview_job()
        t_wait = time.perf_counter() - t_wait
        _bind_session(patient_path)
        COMPUTE_RUNNING_PATH = patient_path
        upload_metrics = _read_upload_metrics(patient_path)      # kept: the new metrics.json replaces the rest
        for stale in ("status.json", RESULT_FILE, METRICS_FILE):   # don't show the previous run's stage / results
            try:
                os.remove(os.path.join(patient_path, stale))
            except FileNotFoundError:
                pass
        _atomic_json_write(os.path.join(patient_path, COMPUTE_MARKER_FILE),
                           {"started": time.strftime("%Y-%m-%dT%H:%M:%S")})
        result = _compute_session_impl(request)
        overview_job = result.pop("_overview_job", None)
        metrics = result.pop("_metrics", None)
        if metrics is not None:
            metrics["waited_for_previous_overview_seconds"] = round(t_wait, 3)
            if upload_metrics:
                metrics["uploads"] = upload_metrics
            try:
                _atomic_json_write(os.path.join(patient_path, METRICS_FILE), metrics)
            except Exception:
                traceback.print_exc()                    # metrics never fail the analysis
        try:
            from fastapi.encoders import jsonable_encoder
            _atomic_json_write(os.path.join(patient_path, RESULT_FILE), jsonable_encoder(result))
        except Exception:
            traceback.print_exc()                        # never fail the request because of this
        return result
    finally:
        # Finished or failed with an error (both answered to the app): no longer "running". Only a real crash /
        # power cut leaves the marker, which the next startup turns into "interrupted".
        try:
            os.remove(os.path.join(patient_path, COMPUTE_MARKER_FILE))
        except FileNotFoundError:
            pass
        clear_sweep_cache(patient_path)                   # decoded .npy are only needed during the analysis
        COMPUTE_RUNNING_PATH = ""
        COMPUTE_LOCK.release()
        if overview_job is not None:                      # the report is out: now write the overview
            _start_overview_job(patient_path, overview_job)


# ==========================================
# AI OVERVIEW IN THE BACKGROUND
# ==========================================
# The report no longer waits for RAG + Llama (often the longest step). /api/compute returns as soon as the models
# are done, with "overview_status": "pending"; one background thread then writes the overview into result.json.
# The app shows the report at once and polls GET /api/overview/{patient_id}/{patient_date} until it is ready.
_overview_thread = None


def _update_overview_in_result(patient_path, job_id, text, status):
    """Write the overview into result.json, but only into the result it was started for (same job id). If the exam
    was cleared or analysed again meanwhile, the old overview is dropped."""
    path = os.path.join(patient_path, RESULT_FILE)
    try:
        with open(path, "r") as f:
            saved = json.load(f)
    except Exception:
        print("Overview finished, but its result is gone (exam cleared or re-run): not saved.")
        return
    data = saved.get("data") or {}
    if data.get("overview_job_id") != job_id:
        print("Overview finished for an older analysis of this exam: not saved.")
        return
    data["ai_overview"] = text
    data["overview_status"] = status
    saved["data"] = data
    _atomic_json_write(path, saved)


def _run_overview_job(patient_path, job):
    t0 = time.perf_counter()
    text, status = OVERVIEW_FAILED_TEXT, "failed"
    tracker = StageTracker("AI overview")
    tracker.start()
    t_load = t_rag = t_llm = None
    try:
        load_llm()
        t_load = time.perf_counter() - t0
        print("Generating AI Overview via RAG (background)...")
        retrieved_docs = retrieve_overview_context(job["card"], job["fetal_pos"])
        t_rag = time.perf_counter() - t0 - t_load
        text, raw = generate_overview_text(job["card"], job["fetal_pos"], job["action_str"], job["reasons_str"],
                                           job["referral_check_str"], retrieved_docs, job["placenta_pos"])
        t_llm = time.perf_counter() - t0 - t_load - t_rag
        status = "done" if raw is not None else "failed"    # generate_overview_text returns raw=None on error
        print(f"AI overview {status} in {time.perf_counter() - t0:.1f}s (RAG {t_rag:.1f}s) for {os.path.basename(patient_path)}")
    except Exception:
        traceback.print_exc()
    tracker.stop()
    try:
        _update_overview_in_result(patient_path, job["id"], text, status)
    except Exception:
        traceback.print_exc()
    try:
        _update_overview_in_metrics(patient_path, job["id"], status, tracker, t_load, t_rag, t_llm)
    except Exception:
        traceback.print_exc()


def _update_overview_in_metrics(patient_path, job_id, status, tracker, t_load, t_rag, t_llm):
    """Adds the background overview's time and memory to metrics.json (only to the analysis it belongs to)."""
    path = os.path.join(patient_path, METRICS_FILE)
    try:
        with open(path, "r") as f:
            metrics = json.load(f)
    except Exception:
        return
    if (metrics.get("overview") or {}).get("job_id") != job_id:
        return
    r3 = lambda v: None if v is None else round(v, 3)
    stage = tracker.as_metrics()
    metrics["overview"] = {"job_id": job_id, "status": status, "seconds": stage["seconds"],
                           "load_llm_seconds": r3(t_load), "rag_seconds": r3(t_rag), "llm_seconds": r3(t_llm),
                           **{k: v for k, v in stage.items() if k not in ("stage", "ran", "seconds")}}
    _atomic_json_write(path, metrics)


def _start_overview_job(patient_path, job):
    global _overview_thread
    _overview_thread = threading.Thread(target=_run_overview_job, args=(patient_path, job),
                                        name="ai-overview", daemon=True)
    _overview_thread.start()


def _wait_for_overview_job():
    """Called before a new analysis: the previous overview needs the RAG + Llama that the analysis unloads."""
    t = _overview_thread
    if t is not None and t.is_alive():
        set_status("Finishing the previous patient's AI overview...")
        print("Waiting for the previous AI overview to finish before starting the analysis...")
        t.join(timeout=OLLAMA_TIMEOUT_S + 60) # 1 extra minute so if the llama unloaded but did its
                                              # job the overview code has time to do the last steps even is
                                              # too much time and this safeguards probably wont raise never


@app.get("/api/overview/{patient_id}/{patient_date}")
def get_overview(patient_id: str, patient_date: str):
    """status: 'pending' (still being written) | 'done' | 'failed' (ai_overview holds the text) | 'none' (no result)."""
    path = os.path.join(TEMP_SESSION_DIR, f"{patient_id}_{patient_date}", RESULT_FILE)
    try:
        with open(path, "r") as f:
            data = (json.load(f).get("data") or {})
    except Exception:
        return {"status": "none", "ai_overview": None}
    status = data.get("overview_status") or ("done" if data.get("ai_overview") else "none")
    return {"status": status, "ai_overview": data.get("ai_overview")}


@app.get("/api/result/{patient_id}/{patient_date}")
def get_result(patient_id: str, patient_date: str):
    """status: 'done' (data included) | 'running' | 'none' (never ran, crashed, or was cleared)."""
    patient_path = os.path.join(TEMP_SESSION_DIR, f"{patient_id}_{patient_date}")
    result_file = os.path.join(patient_path, RESULT_FILE)
    if os.path.exists(result_file):
        try:
            with open(result_file, "r") as f:
                return {"status": "done", "data": json.load(f).get("data")}
        except Exception:
            pass
    if COMPUTE_RUNNING_PATH and os.path.normpath(COMPUTE_RUNNING_PATH) == os.path.normpath(patient_path):
        return {"status": "running"}
    try:
        with open(os.path.join(patient_path, "status.json"), "r") as f:
            if json.load(f).get("interrupted"):
                # Same meaning as "none" for the app (nothing to wait for), with the reason
                return {"status": "none", "interrupted": True, "message": INTERRUPTED_MSG}
    except Exception:
        pass
    return {"status": "none"}


# ==========================================
# REFERRAL CHECK + AI OVERVIEW HELPERS
# ==========================================
# Moved out of _compute_session_impl unchanged, so the same code serves both the real
# compute and the test-only endpoint POST /api/debug/overview (tests/aimix_llm_tests).

def site_thresholds(site_calibration):
    """(sga_threshold, sigma_cutoff) for a calibration site, None when the site has none."""
    rr = normalization_stats.get("referral_rules") or {}
    sga_threshold = (rr.get("sga_threshold") or {}).get(site_calibration)
    sigma_cutoff = (rr.get("ga_sigma_cutoff_days") or {}).get(site_calibration)
    return sga_threshold, sigma_cutoff


NON_CEPHALIC_LATE_REASON = f"non-cephalic presentation at {FETAL_POSITION_REFER_MIN_GA_WEEKS:g}+ weeks"


def is_non_cephalic_late(ga_weeks, fetal_pos):
    """Referral rule 3: a non-cephalic presentation from FETAL_POSITION_REFER_MIN_GA_WEEKS (34) weeks sets REFER.
    The report screen, the history list, the chatbot and the overview all read the result of this rule."""
    try:
        return _norm_pos(fetal_pos) == "NON_CEPHALIC" and float(ga_weeks) >= FETAL_POSITION_REFER_MIN_GA_WEEKS
    except (TypeError, ValueError):
        return False


def _norm_pos(value):
    return str(value or "").strip().upper().replace("-", "_")


def action_and_reasons(card, fetal_pos="NOT_APPLICABLE"):
    """REFER for a too-uncertain GA estimate (sv3.1: the GA/EFW model's only referral rule) or a non-cephalic
    presentation from 34 weeks. SGA is a research-only output (sv3.1, README 2026-11-09): it never triggers a
    referral and is never a reason. flag_uncertain is used rather than card["flag_refer"], so a bundle older than
    sv3.1 (whose flag_refer also included SGA) cannot bring SGA back in."""
    non_cephalic_late = is_non_cephalic_late(card["ga_weeks"], fetal_pos)
    action_str = "REFER" if (card["flag_uncertain"] or non_cephalic_late) else "CONTINUE_CARE"

    reasons_list = []
    if card["flag_uncertain"]:
        reasons_list.append("high uncertainty in gestational age estimate")
    if non_cephalic_late:
        reasons_list.append(NON_CEPHALIC_LATE_REASON)

    reasons_str = ", ".join(reasons_list) if reasons_list else "none"
    return action_str, reasons_list, reasons_str


def build_referral_check(card, fetal_pos, site_calibration):
    """Every rule that can trigger a referral, with the value, the threshold and the outcome for
    THIS exam. The AI overview is told to report from this list, so it can no longer describe an
    elevated value as "not concerning". SGA is not a referral rule any more (sv3.1, research-only), so it is not
    listed: the overview must not mention it at all."""
    rr = normalization_stats.get("referral_rules") or {}
    sigma_cutoff = (rr.get("ga_sigma_cutoff_days") or {}).get(site_calibration)
    ga_days_val = card["ga_days"]
    ga_weeks_val = card["ga_weeks"]
    referral_check = []

    # Rule 1 - uncertainty of the gestational age (sets REFER at any gestational age when sigma is above the cutoff)
    if sigma_cutoff is not None:
        sigma = card["ga_sigma_days"]
        if card["flag_uncertain"]:
            ga_text = (f"Gestational-age uncertainty: sigma {sigma:.1f} days vs cutoff {sigma_cutoff:.1f} days "
                       f"-> TRIGGERED (REFER).")
        elif sigma > sigma_cutoff:
            # Should not happen (the flag is sigma > cutoff). If the GA/EFW model's flag and this cutoff ever disagree,
            # "19.0 vs 14.0 -> not triggered" would look like a mistake to Llama, which then "corrects" it.
            ga_text = (f"Gestational-age uncertainty: sigma {sigma:.1f} days; the GA/EFW model did not raise this flag, "
                       f"so it did not trigger a referral and it is not a reason for referral.")
        else:
            ga_text = (f"Gestational-age uncertainty: sigma {sigma:.1f} days vs cutoff {sigma_cutoff:.1f} days "
                       f"-> not triggered.")
        referral_check.append({"rule": "ga_uncertainty", "triggers_refer": True, "applied": True,
                               "triggered": bool(card["flag_uncertain"]), "text": ga_text})

    # Rule 3 - presentation (sets REFER for a non-cephalic presentation from FETAL_POSITION_REFER_MIN_GA_WEEKS, 34)
    late = ga_weeks_val >= FETAL_POSITION_REFER_MIN_GA_WEEKS
    if fetal_pos == "NOT_APPLICABLE":
        pres_text = (f"Fetal presentation: not assessed, because this exam is at {ga_weeks_val:.1f} weeks and the check only "
                     f"applies from {FETAL_POSITION_MIN_GA_WEEKS:g} weeks. Do not comment on presentation.")
    elif fetal_pos == "NON_CEPHALIC" and late:
        pres_text = (f"Fetal presentation: non-cephalic at {FETAL_POSITION_REFER_MIN_GA_WEEKS:g}+ weeks -> TRIGGERED (REFER).")
    elif fetal_pos == "NON_CEPHALIC":
        pres_text = (f"Fetal presentation: non-cephalic at {ga_weeks_val:.1f} weeks. This rule only refers from "
                     f"{FETAL_POSITION_REFER_MIN_GA_WEEKS:g} weeks; before then the baby is expected to turn -> not triggered, "
                     f"not a reason for referral.")
    else:
        pres_text = f"Fetal presentation: {fetal_pos}; not flagged."
    referral_check.append({"rule": "presentation", "triggers_refer": True, "applied": late,
                           "triggered": fetal_pos == "NON_CEPHALIC" and late, "text": pres_text})

    return referral_check


def retrieve_overview_context(card, fetal_pos):
    """Top-3 knowledge-base passages for the overview prompt (needs load_llm() first)."""
    search_query = f"Gestational age: {card['ga_weeks']:.1f} weeks. Estimated fetal weight: {card['efw_grams']:.0f} gr." + (f" Position {fetal_pos}." if fetal_pos != "NOT_APPLICABLE" else "")
    query_vector = embedder.encode(search_query).tolist()
    results = kb_collection.query(
        query_embeddings=[query_vector],
        n_results=3,
        include=['documents']
    )
    return results['documents'][0] if results['documents'] else []


OVERVIEW_FORBIDDEN_UNLESS_CONFIRMED = {
    "the baby has fgr": "a growth concern needs clinical review",     # removed afterwards by the weight check
    "confirmed fgr": "a growth concern needs clinical review",
    "placenta previa confirmed": "low-lying placenta and previa are not assessed by this system; review by a qualified professional is needed",
    "normal pregnancy": "no referral rule was triggered by the available model outputs",
    "the baby is healthy": "no referral rule was triggered by the available model outputs",
    "no risk": "the available findings are reassuring but do not exclude other clinical concerns",
    "definitely safe": "the available findings are reassuring but do not exclude other clinical concerns",
    "safe for local delivery": "follow the local clinical protocol for delivery planning",
    "routine delivery": "follow the local clinical protocol for delivery planning",
    "the scan is accurate": "the scan passed the technical quality check; clinical interpretation is still required",
    "urgent referral": "referral",
    "emergency": "clinical review",
    "c-section is required": "management decisions must be made by an appropriately qualified clinician",
    "induce labour": "management decisions must be made by an appropriately qualified clinician",
    "bad scan": "technical image quality is insufficient; review or repeat the scan",
    "poor operator": "technical image quality is insufficient; review or repeat the scan",
    "no placenta problem": "low-lying placenta and previa are not assessed by this system; review by a qualified professional is needed",
    "abnormal baby": "a measurement or finding is outside the expected range",
    "definitely": "possibly",
    "certainly": "possibly",
    "guaranteed": "suggested"
}


def apply_overview_safety_filter(ai_overview):
    for bad_phrase, safe_alternative in OVERVIEW_FORBIDDEN_UNLESS_CONFIRMED.items():
        if bad_phrase.lower() in ai_overview.lower():
            ai_overview = re.sub(re.escape(bad_phrase), safe_alternative, ai_overview, flags=re.IGNORECASE)

    if "fgr" in ai_overview.lower() or "growth restriction" in ai_overview.lower():
         if "suspected" not in ai_overview.lower() and "smaller than expected" not in ai_overview.lower():
             ai_overview += "\n\n[System Safety Note: The model mentioned growth variation. This is not a clinical diagnosis; please follow your local facility referral protocol.]"
    return ai_overview


# ---- Consistency with the referral rules -------------------------------------------------------------
# The recommended action is decided by code (action_and_reasons), never by Llama. Llama used to restate it
# and add reasons of its own ("refer ... due to low estimated fetal weight" while the SGA rule had not
# triggered; "the placenta ... recommended action is to refer"). So now:
#   1. the "Recommended action" paragraph is written here from the rules (overview_decision_text) and
#      appended after Llama's text, and Llama is told not to write one;
#   2. sentences of Llama's text that contradict the rules are removed (remove_inconsistent_sentences).

# Llama's own "Recommended action ..." sentence (replaced by ours)
_RE_ACTION_LINE = re.compile(r"recommended action|continue_care|\breasons?\s*:", re.IGNORECASE)
# a size judgement of the weight; this system does not assess growth (SGA is research-only since sv3.1)
_RE_WEIGHT_CONTEXT = re.compile(r"\bweight\b|\befw\b|\bgrowth\b|\bsize\b|\bgrams?\b", re.IGNORECASE)
_RE_WEIGHT_JUDGEMENT = re.compile(
    r"\b(below|under|lower than|less than|smaller than|above|over|higher than|greater than|larger than|bigger than)\b"
    r"[^.;]{0,40}\b(expected|normal|average|usual|typical|reference|range|percentile)\b"
    r"|\b(low|small|reduced|high|large|big|excessive|increased)\s+(estimated\s+)?(fetal\s+)?(weight|efw|growth|size)\b"
    r"|\b(weight|efw)\b[^.;]{0,30}\b(is|seems|appears)\s+(low|small|reduced|high|large)\b"
    r"|smaller than expected|larger than expected|growth (restriction|concern)|\bfgr\b|macrosomi|large for gestational age"
    r"|\blga\b",
    re.IGNORECASE)
_RE_SGA_CLAIM = re.compile(r"suspected (small for gestational age|sga)|\bis small for gestational age\b", re.IGNORECASE)
_RE_REFER = re.compile(r"\brefer(s|red|ring|ral|rals)?\b|further evaluation|\breassess", re.IGNORECASE)
_RE_NEGATION = re.compile(r"\b(no|not|none|without|neither|nor)\b|n't\b", re.IGNORECASE)
_RE_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|(?<=[.!?]\*\*)\s+")   # also after a bold sentence "...**"
# a rule described as the cause of a referral ("... uncertainty, triggering referral")
_RE_TRIGGERING = re.compile(r"\btrigger(s|ed|ing)?\b|\brefer(s|red|ring|ral|rals)?\b|\breason for\b|\bwarrant", re.IGNORECASE)
_RULE_TOPICS = {
    "ga_uncertainty": re.compile(r"uncertain", re.IGNORECASE),
    "sga": re.compile(r"\bsga\b|small[- ]for[- ]gestational[- ]age", re.IGNORECASE),
    "presentation": re.compile(r"presentation|cephalic|breech", re.IGNORECASE),
}


def remove_inconsistent_sentences(text, card, action_str, reasons_list=()):
    """Removes from Llama's text every sentence that contradicts the referral rules. Returns (text, removed)."""
    sga_triggered = False          # sv3.1: SGA is research-only, never a finding of the report
    not_triggered = [rule for rule, on in (("ga_uncertainty", card.get("flag_uncertain")), ("sga", sga_triggered),
                                           ("presentation", NON_CEPHALIC_LATE_REASON in reasons_list)) if not on]
    removed, out_lines = [], []
    for line in text.split("\n"):
        kept = []
        for sentence in _RE_SENTENCE_SPLIT.split(line):
            if not sentence.strip():
                continue
            why = None
            if _RE_ACTION_LINE.search(sentence):
                why = "own recommended-action line (the rules' one is appended)"
            elif not sga_triggered and _RE_WEIGHT_CONTEXT.search(sentence) and _RE_WEIGHT_JUDGEMENT.search(sentence):
                why = "judges the weight (this system does not assess fetal growth)"
            elif _RULE_TOPICS["sga"].search(sentence) or _RE_SGA_CLAIM.search(sentence):
                why = "mentions SGA (research-only output, not shown in the report)"
            elif any(_RULE_TOPICS[r].search(sentence) for r in not_triggered) and _RE_TRIGGERING.search(sentence) \
                    and not _RE_NEGATION.search(sentence):
                why = "gives a rule that did not trigger as a cause of referral"
            elif action_str == "REFER" and _RE_NEGATION.search(sentence) and _RE_TRIGGERING.search(sentence) \
                    and any(_RULE_TOPICS[r].search(sentence) for r in _RULE_TOPICS if r not in not_triggered):
                why = "says a rule that triggered did not trigger"
            elif re.search(r"placenta", sentence, re.IGNORECASE) and _RE_REFER.search(sentence):
                why = "links the placenta to a referral (the placenta never changes the action)"
            elif action_str != "REFER" and _RE_REFER.search(sentence) and not _RE_NEGATION.search(sentence):
                why = "recommends a referral although no referral rule was triggered"
            if why:
                removed.append((sentence.strip(), why))
            else:
                sentence = sentence.strip()
                kept.append(sentence[0].upper() + sentence[1:])   # a phrase replacement may start it lowercase
        out_lines.append(" ".join(kept))
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip()
    return cleaned, removed


def _ga_uncertainty_text(c):
    """Same "±" as the report screen: half the 95% interval (point ± multiplier x sigma, symmetric in sv3.1).
    Without an interval (e.g. the test endpoint), sigma itself, named as such."""
    iv = c.get("ga_interval95")
    if isinstance(iv, (list, tuple)) and len(iv) == 2:
        return f"the gestational-age estimate is too uncertain (± {(iv[1] - iv[0]) / 2:.0f} days)"
    return f"the gestational-age estimate is too uncertain (sigma {c['ga_sigma_days']:.1f} days)"


_REASON_DETAIL = {
    "high uncertainty in gestational age estimate": _ga_uncertainty_text,
    NON_CEPHALIC_LATE_REASON:
        lambda c: f"the presentation is non-cephalic at {FETAL_POSITION_REFER_MIN_GA_WEEKS:g}+ weeks",
}


def overview_decision_text(card, action_str, reasons_list):
    """The recommended-action paragraph of the overview, written from the rules (never by Llama)."""
    if action_str == "REFER":
        details = [(_REASON_DETAIL.get(r) or (lambda c, r=r: r))(card) for r in reasons_list]
        why = details[0] if len(details) == 1 else ", ".join(details[:-1]) + " and " + details[-1]
        only = "This is the only reason" if len(details) == 1 else "These are the only reasons"
        return (f"**Recommended action: refer** according to the approved clinical protocol, because {why}. "
                f"{only}; the other findings did not trigger a referral.")
    return ("**Recommended action: continue routine care** according to the local protocol. "
            "No referral rule was triggered by the available model outputs.")


def placenta_prompt_text(placenta_pos):
    if placenta_pos in ("ANTERIOR", "POSTERIOR"):
        return f"{placenta_pos.lower()} (AI estimate; low-lying placenta and previa are NOT assessed)"
    if placenta_pos == "NOT_APPLICABLE":
        return (f"not assessed (only assessed from {PLACENTA_AP_MIN_GA_WEEKS:g} weeks; "
                "low-lying placenta and previa are NOT assessed)")
    return "not available (low-lying placenta and previa are NOT assessed)"


def generate_overview_text(card, fetal_pos, action_str, reasons_str, referral_check_str, retrieved_docs,
                           placenta_pos="NOT_AVAILABLE"):
    """Returns (ai_overview after the safety filter, raw LLM text before it; None on error)."""
    context_text = "\n\n".join(retrieved_docs)
    reasons_list = [] if reasons_str in ("", "none") else [r.strip() for r in reasons_str.split(",")]
    decision_plain = (f"refer, ONLY because of: {reasons_str}" if action_str == "REFER"
                      else "continue routine care; no referral rule was triggered")

    # --- UPDATED LLM SYSTEM PROMPT FOR V3 ---
    system_prompt = f"""You are AIMIX, a formal medical assistant providing an overview of obstetrics ultrasound results based on WHO guidelines.

            RESULTS TO OVERVIEW:
            - Gestational Age: {card['ga_weeks']:.1f} weeks ({card['ga_days']:.1f} days)
            - Estimated Fetal Weight: {card['efw_grams']:.0f} grams (no reference range in this system: report the number only)
            - Fetal Presentation: {'not assessed (before ' + format(FETAL_POSITION_MIN_GA_WEEKS, 'g') + ' weeks)' if fetal_pos == 'NOT_APPLICABLE' else fetal_pos}
            - Placenta Location: {placenta_prompt_text(placenta_pos)}
            - Decision already made by the referral rules (final, do NOT restate it): {decision_plain}

            REFERRAL RULES AND HOW EACH ONE APPLIED TO THIS EXAM (authoritative, do not contradict):
            {referral_check_str}

            REFERENCE GUIDELINES (Use as context):
            {context_text}

            INSTRUCTIONS:
            1. Write a brief, formal explanatory overview of these results.
            2. Structure it for a clinician.
            3. Adopt a formal, objective medical tone.
            4. Do not offer diagnoses, only explain the findings in context of standard care for this gestational age based on the guidelines.
            5. Keep it concise (3-4 mobile phone size sentences). Describe the findings only: do NOT write a "Recommended action" sentence or a closing recommendation; the system adds the recommended action after your text.
            6. Explain each rule marked TRIGGERED with its value. Never give any other reason for a referral, and never say a rule that is "not triggered" or "NOT applied" is a reason for review or referral, even when its value is above its cutoff.
            6a. This system does not judge fetal growth. Never call the estimated fetal weight low, small, reduced, high or large, never say it is below or above the expected range, and never mention small for gestational age (SGA), growth restriction or growth percentiles.
            6c. The placenta location never changes the recommended action: never connect it to a referral, a review or further evaluation.
            6b. Report from the REFERRAL RULES list only. If a rule was NOT applied (for example the presentation before 34 weeks), say so plainly and say it did not trigger a referral. Never describe an exam as having "no concerning findings" or "no concerning features".
            7. STRICT CLINICAL VOCABULARY RULES:
                   - NEVER say "FGR", "growth restriction", "SGA" or "small for gestational age": this system does not assess fetal growth.
                   - This system only estimates whether the placenta is anterior or posterior (an AI estimate, not a diagnosis). It does NOT assess low-lying placenta or placenta previa: never state or imply either, and say they need review by a qualified professional if asked.
                   - NEVER say "Normal pregnancy" or "The baby is healthy". Instead say "No referral rule was triggered by the available model outputs."
                   - NEVER say "No risk" or "Definitely safe". Instead say "The available findings are reassuring but do not exclude other clinical concerns."
                   - NEVER say "Safe for local delivery" or "Routine delivery". Instead say "Follow the local clinical protocol for delivery planning."
                   - NEVER say "The scan is accurate". Instead say "The scan passed the technical quality check; clinical interpretation is still required."
                   - NEVER say "Urgent referral" or "Emergency".
                   - NEVER command treatments like "C-section is required" or "Induce labour". Instead say "Management decisions must be made by an appropriately qualified clinician."
                   - NEVER say "Bad scan" or "Poor operator". Instead say "Technical image quality is insufficient; review or repeat the scan."
                   - NEVER say "Abnormal baby". Instead say "A measurement or finding is outside the expected range."
                   - AVOID definitive absolutes like "Definitely", "certainly", or "guaranteed". Use clinical hedges like "Possible", "suggests", "may indicate", or "needs review".
            """

    ai_overview = "Overview unavailable at this moment."
    raw_overview = None
    try:
        response = ollama_client.chat(model=LLM_MODEL, messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': f"Provide the formal summary for these results."}
        ])
        raw_overview = response['message']['content'].strip()
        narrative = apply_overview_safety_filter(raw_overview)
        narrative, removed = remove_inconsistent_sentences(narrative, card, action_str, reasons_list)
        for sentence, why in removed:
            print(f"Overview: removed sentence ({why}): {sentence!r}")
        decision = overview_decision_text(card, action_str, reasons_list)
        ai_overview = f"{narrative}\n\n{decision}" if narrative else decision
    except Exception as llm_e:
        print(f"LLM Error during compute overview: {llm_e}")
        ai_overview = "Automatic clinical overview generation failed due to an error reaching the local AI engine."
    return ai_overview, raw_overview


def _compute_session_impl(request: ComputeRequest):
    patient_path = PATIENT_PATH_SESSION
    manifest_path = os.path.join(patient_path, "manifest.json")

    if not os.path.exists(patient_path):
        raise HTTPException(status_code=400, detail="No sweeps found for this patient.")

    # One file per slot, in slot order (= acquisition order): sweep_NN.dcm (read directly) or sweep_NN.mp4.
    # GA/EFW, fetal position and placenta all use this same list.
    exam_sweeps = list_exam_sweeps(patient_path)
    if not exam_sweeps:
        raise HTTPException(status_code=400, detail="No video files found.")
    print("Sweeps: " + ", ".join(os.path.basename(p) for _, p in exam_sweeps))

    gc.collect()

    # Initialize all timers to 0.0s for safe fallback
    start_time = time.perf_counter()
    tr_vision = StageTracker("Vision (GA/EFW)")
    tr_position = StageTracker("Fetal Position")
    tr_placenta = StageTracker("Placenta (A/P)")

    # Must match a key of sv3_normalization_stats.json ("barcelona", "rabai"). Site names are
    # case-sensitive inside aggregate_exam, so normalise here: "Rabai " would otherwise silently
    # fall back to "pooled", which has NO SGA threshold (SGA never flags).
    CENTER = os.environ.get("DEPLOYMENT_CENTER", "barcelona").strip().lower()

    try:
        # ==========================================
        # TIMER 1: VISION (GA/EFW MODEL)
        # ==========================================


        # --- MUTUALLY EXCLUSIVE MEMORY STATE: VISION ---
        set_status("Booting Vision Models into RAM...")
        unload_llm()
        unload_position() # Ensure position is clear\

        # 1. START TRACKER (Clean Baseline)
        tr_vision.start()

        load_vision()
        set_status("Calculating Gestational Age, EFW & Growth (v3)...")
        
        sweep_results = []
        ga_efw_geometry = []          # per sweep: crop box, mm/px and where they came from (saved in result.json)

        for _, vf in exam_sweeps:
            # 1. Only the 24 frames sv3.1 uses (floor(i*T/24)), gray uint8 [24, H, W], instead of the whole sweep.
            #    preprocess_sweep picks the same 24 indices from a full sweep, and with 24 frames it keeps all of
            #    them, so its input is identical.
            raw_vid_array, _n_total = load_sweep_sampled(vf, lambda n: uniform_indices(n, 24))

            # 2. Where the ultrasound image is and how big a pixel is (sv3.1 step 0 + native_mm_per_px)
            geo = sweep_geometry(vf, raw_vid_array.shape[1:], [n for n, _ in exam_sweeps])
            ga_efw_geometry.append(geo)
            y0, y1, x0, x1 = geo["box"]

            # 3. Crop to the ultrasound image (a view: no copy; the pixel size does not change)
            cropped = raw_vid_array[:, y0:y1, x0:x1]

            # 4. sv3.1 preprocessing: 24 frames, letterbox, rescale to 0.60 mm/px, [0,1], 3 channels
            frames_tensor, mask_tensor = preprocess_sweep(cropped, native_mm_per_px=geo["mm_per_px"])
            
            # 4. Single-call inference per sweep
            sweep_out = run_sweep(ga_efw_runtime, frames_tensor, mask_tensor)
            sweep_results.append(sweep_out)

        # 5. Aggregate the exam using the v3 logic and the loaded JSON stats
        card = aggregate_exam(
            sweep_results, 
            normalization_stats, 
            site=CENTER, 
            scan_date=request.patient_date
        )

        print(f"\n--- RAW GA/EFW OUTPUTS ---\n{json.dumps(card, indent=2)}\n------------------------")

        # Which calibration was really applied. card["site_calibration"] is the site key aggregate_exam used
        # ("pooled" when CENTER is unknown: its GA-uncertainty cutoff is not calibrated for that site).
        site_calibration = card.get("site_calibration")
        rr = normalization_stats.get("referral_rules") or {}
        sga_threshold = (rr.get("sga_threshold") or {}).get(site_calibration)
        if site_calibration != CENTER:
            print(f"WARNING: DEPLOYMENT_CENTER={CENTER!r} has no calibration in the stats file; using {site_calibration!r} "
                  f"(GA-uncertainty cutoff not calibrated for this site: treat REFER as provisional).")
        # SGA (sv3.1): research-only, logged and saved in result.json, never shown to the nurse nor used for referral.
        # flag_sga needs a predicted GA >= sga_gate_min_pred_ga_days (126 d = 18+0 weeks) and sga_prob > threshold.
        print(f"SGA (research only, not used): sga_prob={card['sga_prob']:.3f}, threshold={sga_threshold}, "
              f"gate={rr.get('sga_gate_min_pred_ga_days')} d, flag_sga={card['flag_sga']}")

        # TEASER: gestational age & weight are ready — show them to the nurse
        # right away instead of making her wait for the whole pipeline.
        set_status(
	    "Gestational age and weight are ready.",
	    partial={"ga_weeks": card["ga_weeks"], "efw_grams": card["efw_grams"]}
	)

        tr_vision.mark_active_peak()

        # --- CLEAR RAM ---
        unload_vision()
        tr_vision.stop()

        # ==========================================
        # TIMER 2: FETAL POSITION MODEL (only from FETAL_POSITION_MIN_GA_WEEKS)
        # ==========================================
        # SAFE FALLBACK: Do not default to CEPHALIC
        fetal_pos = "NOT_AVAILABLE"
        fetal_pos_detail = None
        position_applies = card["ga_weeks"] >= FETAL_POSITION_MIN_GA_WEEKS

        if not position_applies:
            # Below the cut-off the model is neither loaded nor run.
            fetal_pos = "NOT_APPLICABLE"
            fetal_pos_detail = {"level": None, "p_non_cephalic": None, "protocol": None, "adapted": None,
                                "reason": f"not assessed before {FETAL_POSITION_MIN_GA_WEEKS:g} weeks (GA {card['ga_weeks']:.1f} weeks)"}
            print(f"Fetal position skipped: GA {card['ga_weeks']:.1f} weeks is under {FETAL_POSITION_MIN_GA_WEEKS:g} weeks.")
        else:
            set_status("Extracting Fetal Position Geometry...")
            tr_position.start()

            load_position()   # LOAD POSITION

            try:
                set_status("Running Fetal Position Classifier...")
                pos = predict_position_v2(exam_sweeps)
                tr_position.mark_active_peak()
                tr_position.stop()
                if pos["label"] in ["cephalic", "non_cephalic", "uncertain"]:
                    fetal_pos = pos["label"].upper()          # same strings as before
                else:
                    print(f"Fetal position not available: {pos['reason']}")
                fetal_pos_detail = {k: pos.get(k) for k in ("level", "p_non_cephalic", "protocol", "adapted",
                                                            "warnings", "reason")}
            except Exception as pos_err:
                tr_position.stop()                            # also stops its RAM monitor thread
                print(f"Fetal position prediction error: {pos_err}")


            # TEASER: fetal position result is ready.
            set_status(
                "Fetal position result is ready.",
                partial={"fetal_position": fetal_pos}
            )

            # --- CLEAR RAM ---
            unload_position()

        # ==========================================
        # TIMER 3: PLACENTA ANTERIOR / POSTERIOR (non-critical: a failure never stops the exam)
        # ==========================================
        placenta_pos = "NOT_AVAILABLE"
        placenta_pos_detail = {"reason": "disabled (PLACENTA_AP_ENABLED=0)"} if not PLACENTA_AP_ENABLED else None
        placenta_applies = card["ga_weeks"] >= PLACENTA_AP_MIN_GA_WEEKS
        # A frame from a previous analysis of this exam must never be shown with this result
        stale_frame = os.path.join(patient_path, PLACENTA_AP_FRAME_FILE)
        if os.path.exists(stale_frame):
            os.remove(stale_frame)
        if PLACENTA_AP_ENABLED and not placenta_applies:
            # Below the cut-off the model is neither loaded nor run (like the fetal position model)
            placenta_pos = "NOT_APPLICABLE"
            placenta_pos_detail = {"reason": f"not assessed before {PLACENTA_AP_MIN_GA_WEEKS:g} weeks "
                                             f"(GA {card['ga_weeks']:.1f} weeks)"}
            print(f"Placenta A/P skipped: GA {card['ga_weeks']:.1f} weeks is under {PLACENTA_AP_MIN_GA_WEEKS:g} weeks.")
        elif PLACENTA_AP_ENABLED:
            set_status("Checking placenta position (anterior / posterior)...")
            tr_placenta.start()
            try:
                load_placenta()
                pr = predict_placenta_ap(exam_sweeps)
                placenta_pos = pr["predicted_class"].upper()                  # "ANTERIOR" | "POSTERIOR"
                for sel in pr["selection"]:                                    # name each sweep by its file
                    sel["sweep"] = os.path.basename(exam_sweeps[sel["sweep_input_index"]][1])
                placenta_pos_detail = {
                    "posterior_probability": pr["posterior_probability"],
                    "anterior_probability": pr["anterior_probability"],
                    "n_sweeps_used": pr["n_sweeps_used"],
                    "n_frames_used": pr["n_frames_used"],
                    "selection": pr["selection"],
                    "frame": None,
                    "reason": None,
                }
                # Save the frame shown in the report: among the frames the model used, the one the
                # selector scored highest. Display only; a failure here keeps the A/P result.
                best = pr.get("best_frame")
                if best is not None:
                    try:
                        if not cv2.imwrite(stale_frame, best["image"], [cv2.IMWRITE_JPEG_QUALITY, 92]):
                            raise RuntimeError("cv2.imwrite returned False")
                        sweep_name = os.path.basename(exam_sweeps[best["sweep_input_index"]][1])
                        m = re.search(r"sweep_(\d+)", sweep_name)
                        placenta_pos_detail["frame"] = {
                            "image": PLACENTA_AP_FRAME_FILE,
                            "sweep": sweep_name,
                            "sweep_number": int(m.group(1)) if m else best["sweep_input_index"] + 1,
                            "frame_index": int(best["frame_index"]),
                            "selector_score": round(float(best["smoothed_score"]), 4),
                        }
                    except Exception as frame_err:
                        print(f"WARNING: could not save the placenta frame: {frame_err}")
                print(f"Placenta A/P: {placenta_pos} (p_posterior={pr['posterior_probability']:.3f}, "
                      f"{pr['n_sweeps_used']} sweeps, {pr['n_frames_used']} frames)")
            except Exception as placenta_err:
                traceback.print_exc()
                placenta_pos_detail = {"reason": f"placenta model failed: {placenta_err}"}
                print(f"WARNING: placenta A/P not available: {placenta_err}")
            tr_placenta.mark_active_peak()
            unload_placenta()
            tr_placenta.stop()
            set_status("Placenta position result is ready.", partial={"placenta_position": placenta_pos})

        # The action is decided only now, once the presentation is known (rule 3 can set REFER).
        action_str, reasons_list, reasons_str = action_and_reasons(card, fetal_pos)
        non_cephalic_late = is_non_cephalic_late(card["ga_weeks"], fetal_pos)

        # ==========================================
        # REFERRAL CHECK + AI OVERVIEW (logic in build_referral_check / generate_overview_text,
        # shared with the test-only endpoint POST /api/debug/overview)
        # ==========================================
        referral_check = build_referral_check(card, fetal_pos, site_calibration)
        referral_check_str = "\n            ".join("- " + r["text"] for r in referral_check)

        # The AI overview (RAG + Llama) is NOT generated here any more: the report is returned as soon as the
        # models are done, and compute_session() starts the overview in the background (_run_overview_job).
        # The app shows the report at once and fetches the overview from GET /api/overview/... when it is ready.
        overview_job = None
        if MOCK_RAG:
            print("MOCK_RAG=1: skipping ChromaDB retrieval + Ollama call.")
            ai_overview = (
                "[MOCK OVERVIEW — RAG/LLM disabled for GA/EFW pipeline testing] "
                f"GA {card['ga_weeks']:.1f}w ({card['ga_days']:.1f}d), EFW {card['efw_grams']:.0f} g. "
                + overview_decision_text(card, action_str, reasons_list)
            )
            overview_status = "done"
        else:
            ai_overview = None
            overview_status = "pending"
            overview_job = {"id": uuid.uuid4().hex, "card": card, "fetal_pos": fetal_pos, "action_str": action_str,
                            "reasons_str": reasons_str, "referral_check_str": referral_check_str,
                            "placenta_pos": placenta_pos}


        gc.collect()



        # ==========================================
        # FINAL PROFILING: SUCCESS OUTPUT
        # ==========================================
        total_seconds = time.perf_counter() - start_time
        print("\n" + "="*75)
        print("                 AIMIX ISOLATED STAGE MEMORY PROFILER")
        print("="*75)
        print(f" {'STAGE':<20} | {'TIME':<7} | {'ACTIVE RAM':<11} | {'RAM DELTA':<11} | {'PEAK VRAM':<10}")
        print("-" * 75)

        stages = [tr_vision, tr_position, tr_placenta]      # RAG + LLM now run after the report (own log line)
        for st in stages:
            print(
                f" {st.name:<20} | "
                f"{st.elapsed:>5.2f}s | "
                f"{st.ram_active_peak:>8.1f} MB | "
                f"{st.ram_added_mb:>+8.1f} MB | "
                f"{st.vram_peak:>7.1f} MB"
            )

        print("-" * 75)
        print(f" TOTAL TIME: {total_seconds:.2f} seconds")
        print("="*75 + "\n")

        metrics = _build_metrics(request, exam_sweeps, stages, total_seconds,
                                 overview_job["id"] if overview_job else None, MOCK_RAG)

        # Clean up temporary patient directory
        if os.path.exists(patient_path):
            # shutil.rmtree(patient_path)
            pass # is only cleaned if the patient data is overriden with the same exact date, and when the exception arises we don't delete to avoid missues

        return {
            "status": "success",
            "data": {
                # Which exam this result belongs to: the chat's ctx_mismatch guard compares it with the
                # patient_id of each chat request (it was never set before, so that guard could not fire).
                "patient_id": request.patient_id,
                "patient_date": request.patient_date,
                # --- GA/EFW CDSS OUTPUT ---
                "ga_weeks": card["ga_weeks"],
                "ga_days_exact": card["ga_days"],
                "ga_sigma_days": card["ga_sigma_days"],
                "ga_ci95_days": card.get("ga_interval95"),
                "efw_grams": card["efw_grams"],
                "efw_sigma_grams": card["efw_sigma_grams"],
                "efw_ci95_grams": card.get("efw_interval95"),
                "ga_confidence": card.get("ga_confidence", "Unknown"),

                # --- CALIBRATION USED ---
                "site_calibration": site_calibration,   # "barcelona" | "rabai" | "pooled"
                "referral_check": referral_check,       # every referral rule: value, threshold, applied / triggered

                # --- RESEARCH ONLY (sv3.1): logged for research, never shown in the app, never used for referral ---
                "research_sga": {
                    "sga_prob": card["sga_prob"],
                    "flag_sga": card["flag_sga"],
                    "sga_threshold": sga_threshold,             # None -> this site has no SGA threshold
                    "gate_min_pred_ga_days": rr.get("sga_gate_min_pred_ga_days"),
                    "note": "research output, not validated; never used for referral",
                },

                # --- FLAGS & ACTION ---
                "flag_refer": action_str == "REFER",          # GA uncertainty OR non-cephalic at 34+ weeks
                "flag_uncertain": card["flag_uncertain"],
                "flag_non_cephalic_late": non_cephalic_late,
                "recommended_action": action_str,
                "action_reasons": reasons_list,

                
                "ga_weeks": card["ga_weeks"],
                "ga_days_exact": card["ga_days"],
                "ga_sigma_days": card["ga_sigma_days"],
                "ga_ci95_days": card.get("ga_interval95"),
                "efw_grams": card["efw_grams"],
                "efw_sigma_grams": card["efw_sigma_grams"],
                "efw_ci95_grams": card.get("efw_interval95"),
                "ga_confidence": card["ga_confidence"],

                # --- FETAL CDSS OUTPUT ---
                "fetal_position": fetal_pos,
                "fetal_position_detail": fetal_pos_detail,   # level, probability, protocol (5x5 / 3x3), adapted, reason

                # --- PLACENTA A/P (never low-lying / previa) ---
                "placenta_position": placenta_pos,            # "ANTERIOR" | "POSTERIOR" | "NOT_APPLICABLE" (< 14 wk) | "NOT_AVAILABLE"
                "placenta_position_detail": placenta_pos_detail,
                # How each sweep was cropped and scaled for GA/EFW; any warning here (default pixel size, no crop
                # box, depth mismatch) means GA/EFW may be off and should be checked
                "ga_efw_geometry": ga_efw_geometry,

                # --- AI OVERVIEW: generated in the background after this result is returned ---
                "ai_overview": ai_overview,                 # None while overview_status is "pending"
                "overview_status": overview_status,         # "pending" | "done" | "failed"
                "overview_job_id": overview_job["id"] if overview_job else None,
            },
            "_overview_job": overview_job,                  # removed by compute_session before saving / returning
            "_metrics": metrics,                            # removed by compute_session, saved as metrics.json
        }

    except Exception as e:
        crash_time = time.perf_counter() - start_time
        peak_crash_ram = android_compat.peak_rss_mb()

        print("\n" + "X"*25)
        print("PIPELINE CRASH DETECTED")
        print(f" Time before crash : {crash_time:.2f} seconds")
        print(f" RAM at crash      : {peak_crash_ram:.2f} MB")
        print("X"*25)

        # if os.path.exists(patient_path): shutil.rmtree(patient_path)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Pipeline Error: {str(e)}")




@app.get("/api/check_sweeps/{patient_id}/{patient_date}")
def check_sweeps(patient_id: str, patient_date: str):
    patient_path = os.path.join(TEMP_SESSION_DIR, f"{patient_id}_{patient_date}")
    manifest_path = os.path.join(patient_path, "manifest.json")

    if not os.path.exists(patient_path):
        return {"status": "success", "count": 0, "slots": {}}

    if os.path.exists(manifest_path):
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        slots = manifest.get("slots", {})
    else:
        slots = {}

    # Check result of each slot, so the app shows the same thing after a restart as before it:
    #   "bad"       -> record again / replace (red)
    #   "uncertain" -> saved, but the video could not be checked (grey)
    #   "ok" / "review" -> nothing found (green) / please watch the video (amber)
    # "display" holds the full result (badge, messages, notices). Slots without an entry
    # were never checked (QC off, or a result file from the removed old QC). Read from qc_sweep_NN.json.
    qc = {}
    for slot_key, fname in slots.items():
        m = re.fullmatch(r"sweep_(\d{2})\.(mp4|dcm)", str(fname))
        if not m:
            continue
        qc_file = os.path.join(patient_path, f"qc_sweep_{m.group(1)}.json")
        if not os.path.exists(qc_file):
            continue
        try:
            with open(qc_file, "r") as f:
                rec = json.load(f)
        except Exception:
            continue
        app_state = rec.get("app")
        if rec.get("kind") == "dev7" and isinstance(rec.get("result"), dict):
            # Rebuilt from the stored QC result, so display rules changed since the upload (e.g. hidden
            # notices) also apply to sweeps uploaded before the change. Same result as at upload otherwise.
            try:
                app_state = summarize_qc_dev7({"result": rec["result"]})
            except Exception:
                pass
        if rec.get("kind") == "dev7" and isinstance(app_state, dict):
            # dev7: every slot gets its state back, "ok" included, with the full display (badge, messages, ...)
            qc[slot_key] = {
                "state": "bad" if app_state.get("quality_ok") is False
                         else "uncertain" if app_state.get("uncertain") else app_state.get("state", "ok"),
                "message": app_state.get("message"),
                "display": app_state,
            }

    return {
        "status": "success",
        "count": len(slots),
        "slots": slots,
        "qc": qc,
    }


@app.get("/api/patients/{patient_id}/{patient_date}/files/{filename}")
def get_patient_file(patient_id: str, patient_date: str, filename: str):
    """Serves files written into a patient's session dir. Used for the placenta frame shown in the
    report: placenta_ap_frame.jpg (name in /api/compute's placenta_position_detail.frame.image).
    Lazy-loaded by the frontend only when the relevant report section is
    opened, rather than bundled into /api/compute's response.
    """
    # Flat filenames only -- blocks "../../etc/passwd" style traversal.
    safe_name = os.path.basename(filename)
    if safe_name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    patient_path = os.path.join(TEMP_SESSION_DIR, f"{patient_id}_{patient_date}")
    file_path = os.path.join(patient_path, safe_name)

    # Belt-and-suspenders: resolved path must still live inside patient_path.
    if not os.path.abspath(file_path).startswith(os.path.abspath(patient_path) + os.sep):
        raise HTTPException(status_code=400, detail="Invalid file path.")

    if not os.path.isfile(file_path):
        raise HTTPException(status_code=404, detail="File not found.")

    # Frames are overwritten on every recompute (same name, new content): never let the browser reuse them.
    return FileResponse(file_path, headers={"Cache-Control": "no-cache"})


# ==========================================
# TEST-ONLY: AI OVERVIEW FROM A MOCK GA/EFW CARD
# ==========================================
# Runs the exact overview path of /api/compute (referral check -> RAG -> Llama -> safety filter)
# on a card you provide, so the overview can be tested without uploading any video.
# Disabled unless AIMIX_DEBUG_ENDPOINTS=1. Never enable it on a device used with patients.
AIMIX_DEBUG_ENDPOINTS = os.environ.get("AIMIX_DEBUG_ENDPOINTS", "0") == "1"
_OVERVIEW_CARD_FIELDS = ("ga_weeks", "ga_days", "ga_sigma_days", "efw_grams", "sga_prob",
                         "flag_refer", "flag_uncertain", "flag_sga")


class OverviewTestRequest(BaseModel):
    card: dict
    fetal_position: str = "NOT_APPLICABLE"
    placenta_position: str = "NOT_AVAILABLE"      # "ANTERIOR" | "POSTERIOR" | "NOT_APPLICABLE" | "NOT_AVAILABLE"


@app.post("/api/debug/overview")
def debug_overview(request: OverviewTestRequest):
    if not AIMIX_DEBUG_ENDPOINTS:
        raise HTTPException(status_code=404, detail="Not Found")
    if MOCK_RAG:
        raise HTTPException(status_code=409, detail="MOCK_RAG=1: the overview LLM is disabled on this device.")
    card = dict(request.card)
    missing = [k for k in _OVERVIEW_CARD_FIELDS if k not in card]
    if missing:
        raise HTTPException(status_code=422, detail=f"card is missing: {missing}")
    if not COMPUTE_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="ALREADY_RUNNING: an analysis is in progress.")
    try:
        site_calibration = card.get("site_calibration") or os.environ.get("DEPLOYMENT_CENTER", "barcelona").strip().lower()
        sga_threshold, sigma_cutoff = site_thresholds(site_calibration)
        action_str, reasons_list, reasons_str = action_and_reasons(card, request.fetal_position)
        referral_check = build_referral_check(card, request.fetal_position, site_calibration)
        referral_check_str = "\n            ".join("- " + r["text"] for r in referral_check)
        load_llm()
        retrieved_docs = retrieve_overview_context(card, request.fetal_position)
        t0 = time.perf_counter()
        ai_overview, raw_overview = generate_overview_text(
            card, request.fetal_position, action_str, reasons_str, referral_check_str, retrieved_docs,
            request.placenta_position.strip().upper())
        return {
            "status": "success",
            "ai_overview": ai_overview,
            "raw_overview": raw_overview,
            "recommended_action": action_str,
            "action_reasons": reasons_list,
            "referral_check": referral_check,
            "site_calibration": site_calibration,
            "sga_threshold": sga_threshold,
            "sigma_cutoff": sigma_cutoff,
            "retrieved_docs": retrieved_docs,
            "llm_seconds": round(time.perf_counter() - t0, 2),
        }
    finally:
        COMPUTE_LOCK.release()


# Insert this missing class definition right above chat_endpoint:
class ChatRequest(BaseModel):
    message: str
    patient_id: str
    context: dict | None = None
    current_screen: str | None = None  # e.g., "sweep" or "report"
    active_sweep: str | None = None    # e.g., "Vertical scan 1 (V1)"


# -----------------------------
# 1. Small, deterministic router
# -----------------------------

def _norm(value):
    if value is None:
        return "UNKNOWN"
    return str(value).strip().upper().replace("-", "_")


def _patient_context(raw_context):
    """Accept the frontend's direct compute data or the {status,data} API shape."""
    ctx = raw_context or {}
    if isinstance(ctx, dict) and isinstance(ctx.get("data"), dict):
        ctx = ctx["data"]
    if isinstance(ctx, dict) and isinstance(ctx.get("result"), dict):
        ctx = ctx["result"]
    return ctx if isinstance(ctx, dict) else {}


def _intent(message: str) -> str:
    """Route before retrieval/LLM so common safety-critical questions are deterministic."""
    m = re.sub(r"\s+", " ", message.lower()).strip()

    if any(p in m for p in (
        "two sacs", "twins", "is this twins", "abnormal brain", "fluid-filled area",
        "fluid filled area", "low amniotic fluid", "abnormality i see", "something abnormal"
    )):
        return "visual_abnormality"

    if any(p in m for p in (
        "which sweep", "sweep protocol", "how do i sweep", "guide me through",
        "v1", "v2", "v3", "h1", "h2", "h3"
    )):
        return "scan_protocol"

    if any(p in m for p in (
        "repeat the scan", "repeat scanning", "repeat scan", "rescan", "re-scan",
        "repeat the image", "repeat this image", "image acceptable", "image adequate",
        "acquisition optimal", "scan quality", "should i scan again"
    )):
        return "repeat"

    if any(p in m for p in (
        "why is this a refer", "why refer", "why referral", "should i refer", "refer?",
        "do i need to refer", "do i refer", "why was this referred"
    )):
        return "referral"

    if any(p in m for p in (
        "is something wrong", "anything wrong", "what is wrong", "what's wrong",
        "is everything ok", "is everything okay", "everything ok", "everything okay",
        "is everything normal", "is the baby ok", "is the baby okay", "is the baby normal",
        "is the pregnancy normal", "is the pregnancy okay",
        "summarize this patient", "what did the scan show", "what does this result mean"
    )):
        return "patient_status"

    if any(p in m for p in (
        "what does", "what is", "meaning of", "define", "definition"
    )):
        return "definition"

    if any(p in m for p in (
        "refer", "referral", "review", "escalate", "urgent", "emergency"
    )):
        return "referral"

    return "other"


_REASON_TEXT = {
    "ABNORMAL_FINDING_SGA_CONFIDENT_SEVERE": "estimated fetal weight flagged as severely small for gestational age",
    "HIGH_UNCERTAINTY_GA": "high uncertainty in gestational-age estimate",
    "HIGH_UNCERTAINTY_EFW": "high uncertainty in fetal-weight estimate",
    "NON_CEPHALIC_LATE": "non-cephalic presentation at late gestation",
    "ABNORMAL_FINDING_MACROSOMIA": "estimated fetal weight flagged as macrosomia",
}


def _reason_text(reasons):
    parts = []
    for reason in reasons if isinstance(reasons, list) else []:
        key = _norm(reason)
        if key in _REASON_TEXT:
            parts.append(_REASON_TEXT[key])
        elif " " in str(reason).strip():
            parts.append(str(reason).strip())      # already a sentence, e.g. from action_and_reasons
        else:
            parts.append(key.replace("_", " ").lower())
    return ", ".join(parts)


def _snapshot(ctx):
    ga = ctx.get("ga_weeks", "Unknown")
    efw = ctx.get("efw_grams", "Unknown")
    growth = ctx.get("growth_category", "Unknown")
    fetal = _norm(ctx.get("fetal_position", "Unknown"))
    placenta = _norm(ctx.get("placenta_position", "NOT_AVAILABLE"))
    action = _norm(ctx.get("recommended_action", ctx.get("risk_level", "Unknown")))
    reasons = ctx.get("action_reasons", [])
    # sv3.1: SGA is research-only. Results saved before that may still list it as a reason: never repeat it.
    if isinstance(reasons, list):
        reasons = [r for r in reasons if not re.search(r"small for gestational age|\bsga\b", str(r), re.IGNORECASE)]
    confidence = ctx.get("confidence_band", "Unknown")
    quality = ctx.get("scan_quality_score", "Unknown")
    # Results saved before rule 3 set REFER say CONTINUE_CARE for a non-cephalic baby at 34+ weeks;
    # apply the rule here too, so the chat agrees with the report screen for old and new results.
    if is_non_cephalic_late(ga, fetal):
        reasons = list(reasons) if isinstance(reasons, list) else []
        if not any("cephalic" in str(r).lower() for r in reasons):
            reasons.append(NON_CEPHALIC_LATE_REASON)
        if action in ("CONTINUE_CARE", "UNKNOWN"):
            action = "REFER"
    return {
        "ga": ga, "efw": efw, "growth": growth,
        "fetal": fetal, "action": action, "reasons": reasons,
        "confidence": confidence, "quality": quality, "placenta": placenta,
    }


def _has_state(snapshot):
    required = ("ga", "efw", "growth", "fetal", "action")
    return any(snapshot[k] not in (None, "Unknown", "UNKNOWN", "") for k in required)


def _patient_status_reply(s):
    if s["action"] == "REFER":
        reason = _reason_text(s["reasons"])
        detail = f" The model flagged {reason}." if reason else " The result is flagged for clinical review."
        return (
            f"The current result is REFER; it is not an all-clear.{detail}"
            f" Follow your local referral protocol. This model result is not a diagnosis."
        )

    if s["action"] == "CONTINUE_CARE":
        return (
            "The current model result is CONTINUE_CARE; no referral trigger is present in the available outputs. "
            "The result is not a diagnosis, so continue according to the local clinical protocol."
        )

    if s["action"] in ("UNKNOWN", ""):
        return "I do not have a reliable current recommendation in the compute result. Use the result screen and local clinical protocol for the next step."

    return f"The current model recommendation is {s['action']}. Follow the local clinical protocol; this is not a diagnosis."


def _referral_reply(s):
    if s["action"] == "REFER":
        reason = _reason_text(s["reasons"])
        return (
            f"The compute result is REFER{(' because of ' + reason) if reason else ''}. "
            "Follow the local referral protocol. The AI result does not determine the final management plan."
        )
    if s["action"] == "CONTINUE_CARE":
        return "The compute result is CONTINUE_CARE. No referral trigger is present in the available outputs; continue according to the local clinical protocol."
    return "The compute result does not contain a reliable referral decision. Follow the local clinical protocol."


def _repeat_reply(s):
    # Important: do not let the LLM turn a referral finding into an automatic re-scan order.
    if s["action"] == "REFER":
        return (
            "The current result is REFER. A repeat scan is not automatically implied by this chat result; "
            "repeat only when indicated by the local protocol or when the acquisition was inadequate."
        )

    return (
        "If the image is inadequate, reposition the probe slightly and repeat the sweep. "
        "If the image is acceptable, continue."
    )


def _protocol_reply(message: str) -> str:
    m = message.lower()
    if re.search(r"\bv1\b", m):
        return (
            "For V1: place the probe on the mother's right lower abdomen. Keep the marker toward the mother's right side. "
            "Sweep slowly from caudal to cranial toward the fundus."
        )
    return (
        "Use the 3x3 protocol: start with three vertical sweeps, followed by three horizontal sweeps."
    )


def _visual_deflection() -> str:
    return "This finding requires further review by a qualified ultrasound professional. Follow the right referral channel."


# ---------------------------------------
# 2. Retrieval only for non-deterministic Qs
# ---------------------------------------

def _retrieval_query(message: str, s) -> str:
    m = message.lower()
    tags = []
    # podria ser eliminado ya que no aplica
    if any(x in m for x in ("placenta", "previa", "low-lying", "low lying")):
        tags.append("placenta")
    if any(x in m for x in ("weight", "efw", "percentile", "growth", "sga", "fgr", "macrosomia", "lga")):
        tags.append("fetal growth")
    if any(x in m for x in ("position", "presentation", "breech", "transverse", "cephalic", "lie")):
        tags.append("fetal presentation")
    if not tags:
        tags.append("general obstetric ultrasound")

    ga = s["ga"]
    query = f"{message}\nRelevant topic: {', '.join(tags)}"
    # No result yet (sweeps screen): "Gestational age: Unknown weeks" would only add noise to the search
    if ga not in (None, "", "Unknown", "UNKNOWN"):
        query += f"\nGestational age: {ga} weeks"
    return query


def _llm_system_prompt(reference_context: str, s, current_screen: str, active_sweep: str) -> str:
    action = s["action"]
    reasons = _reason_text(s["reasons"])

    # Create a dynamic context string based on where the user is
    ui_context = ""
    if current_screen == "sweep":
        ui_context = f"The nurse is currently acquiring scans. They are on the step: {active_sweep or 'Unknown'}."
    elif current_screen == "report":
        ui_context = "The nurse has finished scanning and is reviewing the final computed AI report."

    if _has_state(s):
        result_block = (
            "The COMPUTE RESULT is authoritative for this chat. Never contradict it, replace it, or reinterpret it.\n"
            f"Current result: action={action}; GA={s['ga']} weeks; EFW={s['efw']} g; growth={s['growth']}; "
            f"fetal position={s['fetal']}; placenta location={placenta_prompt_text(s.get('placenta'))}; "
            f"reasons={reasons or 'none'}."
        )
    else:
        # Sweeps screen: the analysis has not run yet, so there is nothing to report. Without this the
        # prompt said "action=UNKNOWN; GA=Unknown weeks; ...", which Llama could read as a real result.
        result_block = (
            "There is NO compute result yet: the scans are still being recorded and the AI analysis has not run.\n"
            "Do not state, estimate or guess gestational age, fetal weight, growth, fetal position, placenta location or a referral decision. "
            "If the nurse asks about results, say they will be shown after all scans are added and the analysis is run."
        )

    return f"""You are AIMIX, a concise clinical support assistant for a nurse/midwife working in a rural Kenyan setting.

{ui_context}

{result_block}

Approved reference passages (use only for the current question):
{reference_context}

Answer only the nurse's current question.
- Use the patient result above only when relevant to the question.
- Use the approved reference passages for guideline-dependent details; do not invent guidance.
- Do not turn a model finding into a diagnosis.
- Do not say the pregnancy/baby is normal, healthy, safe, or definitely okay.
- Do not choose treatment, delivery mode, or emergency management.
- This system only estimates whether the placenta is anterior or posterior (an AI estimate, not a diagnosis). It does NOT assess low-lying placenta or placenta previa: never state or imply either, and say they need review by a qualified professional if asked.
- Do not tell the nurse to repeat a scan merely because a referral finding exists; distinguish image-quality problems from clinical referral findings.
- When evidence is insufficient, say so and direct the nurse to the local clinical protocol.
- Keep the answer to 1-3 short paragraphs, maximum 80 words.
"""


_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _chat_history_folder(request_patient_id, ctx):
    """Folder whose chat_history.json receives this question and answer, or None to skip saving.

    1. The result in the chat says which exam it belongs to (patient_id + patient_date, set by /api/compute):
       use that exam's folder. This covers a report opened from patient records, where the Jetson's
       active session is still the last scanned patient.
    2. No usable result (sweeps screen, or a result saved before patient_date existed): use the active
       session, but only if it belongs to the same patient. Otherwise the chat is not saved rather than
       written into another patient's folder.
    """
    base = os.path.abspath(TEMP_SESSION_DIR)

    def inside_base(path):
        full = os.path.abspath(path)
        return full.startswith(base + os.sep) and os.path.isdir(full)

    pid = str(request_patient_id or "").strip()
    if not pid:
        return None

    ctx_pid = str(ctx.get("patient_id") or "").strip() if isinstance(ctx, dict) else ""
    ctx_date = str(ctx.get("patient_date") or "").strip() if isinstance(ctx, dict) else ""
    if ctx_pid == pid and _DATE_RE.fullmatch(ctx_date):
        candidate = os.path.join(TEMP_SESSION_DIR, f"{pid}_{ctx_date}")
        if inside_base(candidate):
            return candidate

    active = PATIENT_PATH_SESSION
    if active and inside_base(active):
        name = os.path.basename(os.path.normpath(active))
        if name.startswith(pid + "_") and _DATE_RE.fullmatch(name[len(pid) + 1:]):
            return active
    return None


@app.post("/api/chat")
def chat_endpoint(request: ChatRequest):
    print(f"\nNurse asked: '{request.message}'")
    start_time = time.perf_counter()

    # Chat does not need the vision models resident.
    unload_vision()

    ctx = _patient_context(request.context)
    context_patient_id = ctx.get("patient_id") if isinstance(ctx, dict) else None
    s = _snapshot(ctx)
    intent = _intent(request.message)
    sources_list = []
    # None = a normal answer. CTX_MISMATCH / CTX_MISSING = the chat refused to answer because the result it was
    # given cannot be trusted; the app can show these as a warning (HTTP stays 200: the server worked correctly).
    reply_code = None

    # Fail closed when the frontend omitted the compute result or supplied a different patient.
    if context_patient_id and str(context_patient_id) != str(request.patient_id):
        reply = "The patient context in this chat does not match this patient ID. Please reopen the current result before asking for guidance."
        reply_code = "CTX_MISMATCH"
    elif request.current_screen != "sweep" and not _has_state(s):
        reply = "I do not have the current compute result in this chat. Please use the result screen and local clinical protocol for the next step."
        reply_code = "CTX_MISSING"
    elif intent == "visual_abnormality":
        reply = _visual_deflection()
    elif intent == "scan_protocol":
        reply = _protocol_reply(request.message)
    elif intent == "patient_status":
        reply = _patient_status_reply(s)
    elif intent == "referral":
        reply = _referral_reply(s)
    elif intent == "repeat":
        reply = _repeat_reply(s)
    elif MOCK_RAG:
        reply = "The local guideline lookup is disabled in this test configuration. Use the current compute result and local clinical protocol."
    else:
        load_llm()
        search_query = _retrieval_query(request.message, s)
        print(f"DEBUG - Chat retrieval query: {search_query}")

        query_vector = embedder.encode(search_query).tolist()
        raw_results = kb_collection.query(
            query_embeddings=[query_vector],
            n_results=max(MAX_KB_RESULTS * 2, 5),
            include=["documents", "metadatas", "distances"],
        )

        raw_docs = raw_results["documents"][0] if raw_results.get("documents") else []
        raw_metas = raw_results["metadatas"][0] if raw_results.get("metadatas") else []
        raw_dists = raw_results["distances"][0] if raw_results.get("distances") else [0.0] * len(raw_docs)

        relevant = [
            (doc, meta, dist)
            for doc, meta, dist in zip(raw_docs, raw_metas, raw_dists)
            if dist <= MAX_KB_DISTANCE
        ][:MAX_KB_RESULTS]

        context_lines = []
        for doc, meta, dist in relevant:
            meta = meta or {}
            book = meta.get("source_name", "Unknown Book")
            section = meta.get("section", "General Section")
            page = str(meta.get("page", "N/A"))
            context_lines.append(f"- {doc} (Source: {book}; Section: {section}; Page: {page})")
            sources_list.append({"book": book, "section": section, "page": page})

        if not context_lines:
            reply = NO_RELEVANT_KB_REPLY
        else:
            reference_context = "\n".join(context_lines)
            prompt = _llm_system_prompt(reference_context, s, request.current_screen, request.active_sweep)
            print("Jetson is thinking (calling Local LLM)...")
            try:
                response = ollama_client.chat(
                    model=LLM_MODEL,
                    messages=[
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": request.message},
                    ],
                    options={"temperature": 0.1, "num_predict": 180},
                )
                reply = response["message"]["content"].strip()
            except Exception as e:
                print(f"LLM Error: {e}")
                reply = "I am currently unable to reach the local LLaMA engine. Please ensure Ollama is running."
                sources_list = []

    # Persist history in the folder of the exam this chat is about (see _chat_history_folder).
    # History is best-effort: if no safe folder is found the reply must still reach the user.
    patient_path = _chat_history_folder(request.patient_id, ctx)
    if patient_path is None:
        print(f"Chat history not saved: no session folder for patient {request.patient_id!r}.")
    try:
        if patient_path and os.path.isdir(patient_path):
            history_file = os.path.join(patient_path, "chat_history.json")
            history = []
            if os.path.exists(history_file):
                try:
                    with open(history_file, "r") as f:
                        history = json.load(f)
                except Exception:
                    history = []

            history.append({"sender": "user", "text": request.message})
            history.append({"sender": "bot", "text": reply, "sources": sources_list})
            _atomic_json_write(history_file, history)
    except Exception:
        traceback.print_exc()

    total_seconds = time.perf_counter() - start_time
    peak_vram_mb = 0
    peak_system_ram_mb = android_compat.peak_rss_mb()
    print(
        f"\nResponse Gen Time: {total_seconds:.2f}s | Peak VRAM: {peak_vram_mb:.2f}MB | "
        f"RAM: {peak_system_ram_mb:.2f}MB"
    )
    print("Answer:", reply)
    print("sources:", sources_list)
    return {"status": "success", "reply": reply, "sources": sources_list, "code": reply_code}


@app.get("/api/chat_history/{patient_id}/{patient_date}")
def get_chat_history(patient_id: str, patient_date: str):
    patient_path = os.path.join(TEMP_SESSION_DIR, f"{patient_id}_{patient_date}")
    history_file = os.path.join(patient_path, "chat_history.json")

    if os.path.exists(history_file):
        try:
            with open(history_file, "r") as f:
                history = json.load(f)
            return {"status": "success", "history": history}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to read chat history: {str(e)}")

    return {"status": "success", "history": []}

@app.get("/api/health")
async def health_check():
    return {"status": "online"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
