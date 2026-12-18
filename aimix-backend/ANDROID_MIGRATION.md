# AIMIX on the phone: moving the backend from the Jetson into the APK

Phase 1, December 2026. Status: works end-to-end on a real **Galaxy A21s** (SM-A217F, Android 12) and on an Android 12 emulator.

**On-device LLM (added 2026-12-16):** the AI overview and the chat can now run on the phone with llama.cpp (`llama-server`, Qwen3.5 GGUF) and a numpy knowledge-base search instead of Ollama and ChromaDB (section 9). The APK contains everything except the model file. Without a `.gguf` on the phone the LLM stays mocked, as before. Tested end-to-end on the laptop; on the A21s only the model speed was measured. The target phone is the Galaxy A56.

## 1. Architecture

**Before:**
```
Galaxy A21 (Capacitor app)  --USB tethering / HTTP-->  Jetson Nano
                                                       ├─ Docker: backend (FastAPI, main.py, ONNX models, QC)
                                                       └─ Docker: Ollama (LLM)
```

**After (one APK):**
```
Galaxy A21, one Android process (com.aimix.app)
├─ UI thread:          WebView running the React app (unchanged screens)
├─ BackendService:     foreground service ("AIMIX" notification)
│   └─ Python 3.10 (Chaquopy, embedded libpython) on background threads
│       └─ uvicorn + FastAPI = the same main.py, listening on 127.0.0.1:8081 only
├─ ONNX Runtime (Java library onnxruntime-android 1.32.0), called from Python
└─ child process, only while the overview/chat needs it: llama-server (llama.cpp) on 127.0.0.1:8091
```

- The web app still talks HTTP to `http://127.0.0.1:8081`, the phone's own loopback address. It never leaves the phone and cannot be reached from the Wi-Fi.
- The backend is **the same `main.py`**. Every Android-specific behaviour is switched on by detecting Android (`android_compat.IS_ANDROID`). The Docker/Jetson build behaves as before, except for the 24-frame input (section 5), which applies everywhere.

**Startup sequence**

1. `MainActivity` starts `BackendService` in `onCreate`, and again in `onResume`. Android 12 refuses to start a foreground service while the app is not on screen (e.g. launched with the phone locked); the `onResume` start covers that, and a refused start is caught and logged instead of crashing.
2. On first launch, and after each app update, the service copies the backend folder from the APK assets to `<app files>/aimix_home` (~90 MB, about 2 s on the A21s).
3. The service starts Python and runs `aimix_launcher.start(home)`, which imports `main.py` (9.5 s on the A21s) and starts uvicorn on a thread.
4. The app polls `/api/health` every 5 s, as before. The header shows "AI starting…" until the server answers, then "AI ready".

## 2. Changes, file by file

### Backend (`aimix-backend/`)
| File | Change | Why |
|---|---|---|
| `main.py` | `ollama`, `chromadb` and `onnx_minilm` are imported only when the LLM/RAG is on (`MOCK_RAG=0`) | None of `ollama`, `chromadb`, `tokenizers` can be installed on Android |
| `main.py` | **`LLM_BACKEND`** (`ollama` default, `llamacpp` on the phone) and **`LLM_MODEL`** (default `llama3.2:latest`, replaces the 3 hard-coded names). **`KB_STORE`** (`chroma` default, `numpy` on the phone) with `KB_NUMPY_DIR` and `_load_kb_numpy()` | On-device LLM and RAG (section 9). The Jetson defaults are unchanged |
| `llm_local.py` (new) | `LlamaServerClient`: the `chat()` of `ollama.Client` on top of llama-server, which it starts as a child process on the first chat and stops on `unload_llm()` | Section 9 |
| `kb_store.py` (new), `kb_numpy/` (new), `tools/build_kb_numpy.py` (new) | `NumpyKB`: exact search over the 1169 pre-computed passage embeddings, same API and distances as the ChromaDB collection. `kb_numpy/` is built on the laptop | ChromaDB cannot be installed on Android |
| `bert_wordpiece.py` (new), `onnx_minilm.py` | Pure-Python BERT tokenizer, used by `onnx_minilm` when the `tokenizers` package is missing | No `tokenizers` wheel for Python 3.10 on Android |
| `main.py` | `FFMPEG_BIN` is `None` on Android. A non-MP4 video upload returns **HTTP 415 `UNSUPPORTED_FORMAT`** when there is no ffmpeg. `.npz`/`.npy` uploads are written to MP4 with OpenCV | There is no `ffmpeg` program on Android. On a machine without ffmpeg these paths used to crash with a 500 |
| `main.py` | DICOM decode pool: `SWEEP_DECODE_POOL=thread` (forced on Android) uses threads instead of `spawn` processes | Embedded Python has no executable to start worker processes with. The JPEG decoders run in C and release the GIL, so threads still decode in parallel |
| `main.py` | Peak RAM is read through `android_compat.peak_rss_mb()` | The `resource` module may be missing |
| `main.py` | Calls `android_compat.install_inprocess_qc()` after loading the QC package | See below |
| `main.py` | The background decode after each upload runs at lower CPU priority on Android | It made the phone lag while the nurse records the next sweep |
| `main.py` | Fetal position uses **`v0.2.4`** instead of `v0.2.1` | New package version (black frames judged inside the fan; 24 frames per sweep) |
| `main.py` | **`load_sweep_sampled(path, index_fn)`**: GA/EFW and fetal position read only the 24 frames they use (section 5) | Fetal position took 15 min on the phone |
| `main.py` | `_load_video_frames_opencv` drops the Android decoder's extra last frame (`android_compat.drop_android_extra_frame`) | Section 4, item 10 |
| `android_compat.py` (new) | Android detection, plus in-process QC (a drop-in for the QC's `_run_child`, running `genaimix_qc_dev5.cli`'s work on a thread with the same timeout) | No child processes on Android |
| `android_compat.py` | `_atomic_new_json_nolink`, which replaces the QC's `atomic_new_json` on Android | The QC publishes reports with `os.link()`, and Android forbids hard links for apps (EACCES). The replacement keeps the same guarantees: refuse to overwrite, never half-written |
| `android_compat.py` | `_Cv2VideoCaptureCompat`, scoped to `genaimix_qc.io` only | The QC calls `cv2.VideoCapture(file, CAP_FFMPEG, params)`, an overload added in OpenCV 4.5.2. Android has 4.5.1 |
| `android_compat.py` | `mp4_sample_count` (frame count from the MP4 sample table), `drop_android_extra_frame` | Section 4, item 10 |
| `android_compat.py` | `write_mp4_opencv`, `peak_rss_mb`, `lower_thread_priority` | ffmpeg and `resource` replacements; background priority |
| `v0.2.4/fetal_position.py`, `v0.2.4/pipeline/input_format.py` | **Local change, marked `[AIMIX]`**: the 24 frames are sampled *first*; the fan box, black-frame flags and fan adaptation run on those 24 frames only. The caller may pass the 24 frames already sampled plus the sweep's total frame count (`(frames, fps, total)`); `FetalPosition.sample_indices(total)` gives the indices. The sweep-length warning uses the total count | Upstream v0.2.4 ran the fan detection and adaptation on every frame and only sampled the encoder input |
| `android_tests/` (new) | Mock-data tests (synthetic sweeps only, section 7) | |

The other vendor packages (`GenAIMIX_dev7_r2_Soufiane`, `ga_efw_model_cdss`, `placenta_position_ap_v1`) are **not modified**. The QC adaptations replace names inside the QC modules when the backend starts, on Android only.

To exercise the Android paths on a laptop, set `AIMIX_INPROCESS_QC=1 AIMIX_NO_FFMPEG=1 SWEEP_DECODE_POOL=thread` (and `AIMIX_DROP_EXTRA_FRAME=1` for the extra-frame rule).

### Android project (`aimix-frontend/android/`)
| File | Change |
|---|---|
| `build.gradle` | Chaquopy Gradle plugin `com.chaquo.python:gradle:17.2.0` |
| `app/build.gradle` | Applies Chaquopy with Python 3.10 and the pinned pip packages (section 3). Adds `onnxruntime-android:1.32.0`. ABI `arm64-v8a`; add x86_64 for emulator tests with `-PaimixAbis=arm64-v8a,x86_64`. Adds the **`stageAimixBackend`** task, which copies only the runtime files of `../../aimix-backend` (now `v0.2.4`, without its test vectors, plus the RAG files of section 9) into the APK assets with a `filelist.txt`; its copies are always writable (section 4, item 15). Adds the **`stageLlamaServer`** task (llama.cpp as native libraries, section 9) and `useLegacyPackaging = true` |
| `app/src/main/python/aimix_launcher.py` (new) | Sets the env defaults that `docker-compose.yml` used to set (`MOCK_RAG=1`, `SWEEP_DEPTH_CM_*=16`, paths, `SWEEP_DECODE_WORKERS=3`, `SWEEP_CACHE_MIN_FREE_GB=2`, `AIMIX_ORT_THREADS=8` with `AIMIX_ORT_THREADS_BY_MODEL=sv3_sweep_sv3.1.onnx=4`). **Turns the on-device LLM on** (`MOCK_RAG=0`, `LLM_BACKEND=llamacpp`, `KB_STORE=numpy`) only when llama-server and a `.gguf` are both present (section 9); `AIMIX_LLM_FORCE_MOCK=1` keeps it mocked. Logs the library versions. Starts uvicorn on a thread. Holds the wake lock during `/api/compute` and `/api/upload_single` |
| `app/src/main/python/onnxruntime/` | `AIMIX_ORT_THREADS_BY_MODEL` (`file.onnx=N,...`): per-model thread count. GA/EFW stays at 4 threads: with 8, Android's low-memory killer stopped the app during GA/EFW on the A21s (it was also stopped once with 4, so memory before the analysis is the main cause, see section 6) |
| `app/src/main/python/onnxruntime/` (new) | A Python package named `onnxruntime` that implements the subset AIMIX uses on top of the Java library: `InferenceSession`, `run`, `get_inputs`/`get_outputs`, `get_available_providers`, `SessionOptions`. There is no onnxruntime wheel for Android. Threads per model: `AIMIX_ORT_THREADS` (the launcher sets 8, one per core; the shim's own default is 4). Optional XNNPACK (`AIMIX_ORT_XNNPACK=1`), off: slower for these models (section 5) |
| `java/.../OrtBridge.java` (new) | Java side of the shim. Tensors cross as raw bytes plus dtype plus shape, one input at a time. **The CPU memory arena and memory-pattern planning are off** (section 4, item 8) |
| `java/.../BackendService.java` (new) | Foreground service. Copies the assets when the APK version changes, starts Python, and holds a partial wake lock only while an analysis or upload runs (capped at 30 min) |
| `java/.../MainActivity.java` | Starts `BackendService` in `onCreate` and `onResume` (section 1) |
| `AndroidManifest.xml` | `<service … foregroundServiceType="dataSync">`, permissions `FOREGROUND_SERVICE`, `FOREGROUND_SERVICE_DATA_SYNC` and `WAKE_LOCK`, `largeHeap`, `networkSecurityConfig`, and **`allowBackup="false"`** (patient sessions now live in the app's storage and must not go to Google Drive backups) |
| `res/xml/network_security_config.xml` (new) | Allows plain HTTP **only** to `127.0.0.1` and `localhost` |

### Web app (`aimix-frontend/src/`)
- `apiService.js`: the URL is named `BACKEND_URL` (still `127.0.0.1:8081`). The upload timeout is raised to 300 s because the phone's CPU is slower. Chat errors no longer mention a network cable.
- `IntakeScreen.jsx`, `Header.jsx`, `SweepScreen.jsx`, `ComputingScreen.jsx`: the cable and USB-tethering instructions are replaced by "The AI is still starting…" texts. A 415 upload error gets its own message: "only MP4 videos and DICOM recordings are accepted".

## 3. Python packages on Android

Chaquopy only installs packages that have an Android build in its index. **Python 3.10 is the only version that has all of them.**

| Package | Jetson / desktop | Android (pinned) | Note |
|---|---|---|---|
| numpy | 1.26.4 | **1.23.3** | scipy 1.8.1 requires numpy < 1.25 |
| opencv-python | 4.x (FFmpeg) | **4.5.1** | MP4s are decoded by Android's **MediaNDK** (the phone's MediaCodec), not FFmpeg (section 4, item 10) |
| scipy | recent | **1.8.1** | |
| scikit-image | 0.25 | **0.18.3** | Used by the QC (`measure`, `morphology`). Pulls in matplotlib and PyWavelets as install requirements |
| pillow | 12.2 | 11.0.0 | |
| onnxruntime | 1.32 (GPU on Jetson) | none: **Java onnxruntime-android 1.32.0** via the shim, CPU only | |
| pydantic / fastapi | v2 / recent | **1.10.27 / 0.99.1** | pydantic 2 needs pydantic-core (Rust), which has no Android build |
| pylibjpeg-* | yes | **none** | See limitations |
| chromadb, ollama, tokenizers | yes | **none** | Replaced by `kb_store.NumpyKB`, `llm_local.LlamaServerClient` + llama.cpp, `bert_wordpiece` (section 9) |

pandas and scikit-learn are only used by offline research scripts and are not shipped.

## 4. Problems met and how they were solved

1. **No onnxruntime wheel for Android.** Solved with the Python shim plus `OrtBridge.java` over the official Java library, at the same version (1.32.0) as the desktop wheel.
2. **No pydantic-core.** Switched to pydantic 1 and FastAPI 0.99.1. The backend's models are plain `BaseModel`s, and the whole API was tested with this pair.
3. **No child processes.** `sys.executable` is not a runnable Python in an embedded interpreter. The QC's child process and the DICOM decode pool now run on threads. Side effect: a QC that runs past its 90 s timeout is reported as "Video not checked" but cannot be killed; its thread finishes in the background.
4. **Hard links forbidden.** The QC's report publisher used `os.link()`. Symptom: every sweep showed "Video not checked" with `Child produced no report`. Fixed with `_atomic_new_json_nolink`.
5. **OpenCV 4.5.1 API.** Symptom: QC error `VideoCapture() takes at most 2 arguments (3 given)`. Fixed with the scoped compatibility wrapper.
6. **No ffmpeg.** Non-MP4 videos are refused with HTTP 415. Array sweeps are written with OpenCV.
7. **Decoded-sweep cache threshold.** The cache needs 5 GB of free disk on the Jetson; on the phone the threshold is 2 GB (`SWEEP_CACHE_MIN_FREE_GB`). A decoded 200-frame 1024×768 sweep is ~157 MB on disk.
8. **The analysis was killed by Android (phone).** During GA/EFW, Android's low-memory killer stopped the app ("device is low on swap and thrashing"). ONNX Runtime's CPU memory arena keeps every buffer it ever allocated: the GA/EFW model grew to 1.37 GB after two sweeps. With the arena and memory-pattern planning off (`OrtBridge`), it peaks at ~600 MB and drops to ~200 MB between sweeps, and the analysis completes.
9. **Backend not starting with the phone locked.** "Background start not allowed: service … BackendService". Fixed with the `onResume` start (section 1).
10. **One extra frame per MP4 sweep on Android.** Measured on the A21s on a 10-sweep exam: every real frame decoded by the phone matches FFmpeg (max 0.005 gray levels of mean brightness per frame), but the phone returns **one extra frame at the end** of every sweep, an image that is not in the file (most likely the decoder's empty end-of-stream buffer, still holding an old picture). It changed which 24 frames GA/EFW picks and fed a bogus frame to the other models. Fix: the MP4 sample table (`stsz`) lists every compressed frame stored in the file, so a decoder cannot return more real frames than that. On Android only, and only when the decoder returns **exactly one** frame more than the table, the last frame is dropped; anything else keeps every frame with a warning (the header estimate `CAP_PROP_FRAME_COUNT` is never used for this). The QC still decodes on its own and still sees the extra frame (limitation).

   *Correction:* the "+1.6 gray levels brighter" difference reported in an earlier version of this file came from the **emulator's** software decoder. The phone's hardware decoder shows no brightness difference.
11. **No `tokenizers` wheel** (Chaquopy has it only for Python 3.8). The MiniLM embedder now falls back to `bert_wordpiece.py`, which reproduces `tokenizer.json`: identical token ids on all 1169 KB passages and edge cases (accents, CJK, control characters, truncation), and identical embeddings (max difference 0.0).
12. **No ChromaDB.** Replaced by `NumpyKB`. On 5 test questions the top-6 passages and distances are identical to the existing `chroma_db`. This also showed that ChromaDB uses its default **squared L2** distance here (the collection has no `hnsw:space`), i.e. 2 × cosine distance, although the `MAX_KB_DISTANCE` comment in `main.py` speaks of cosine distance (0–2). `NumpyKB` keeps the squared L2 so the threshold means the same.
13. **Android only executes programs from the app's native-library folder** (W^X rule: files the app writes cannot be executed). llama-server is therefore packaged as `lib/arm64-v8a/libllama_server.so` and extracted at install (`useLegacyPackaging = true`); its libraries sit in the same folder, where ggml also finds its CPU variants.
14. **Gradle `rename` mangled a library name.** `rename "llama-server", "libllama_server.so"` treats the first argument as a regular expression found anywhere in the name, so `libllama-server-impl.so` (the real server code, loaded by the 7 KB launcher by its exact name) became `liblibllama_server.so-impl.so`; the server would have failed to start on the phone. Seen in the APK file list, fixed with `rename(/^llama-server$/, …)`.
15. **Second build failed with "Permission denied"** in `stageAimixBackend`: `v0.2.4/fetal_position*.py` are read-only in the source folder, the staged copies kept that, and Gradle could not overwrite them. The task now writes its copies as writable (`filePermissions`). The source files are unchanged.
16. **llama.cpp's Android release ships with debug symbols** (287 MB, ~80 MB compressed in the APK). They could not be stripped here: the laptop's `strip` cannot read ARM64 files and `zig objcopy` does not support it; the Android NDK's `llvm-strip` (or Gradle, when the NDK is installed) can. It only affects APK size.

## 5. Results

### Emulator (laptop; Android 12 x86_64, 3 GB RAM)

Exam `KE-0050607` (6 MP4 sweeps), all of the app's HTTP calls (before the 24-frame change):

| | Desktop, FFmpeg decode | Android emulator, MediaNDK decode |
|---|---|---|
| GA | 29.59 w (σ 20.6 d) | 29.63 w (σ 20.7 d) |
| EFW | 1323 g | 1337 g (+1.1 %) |
| Recommendation | REFER | REFER |
| Fetal position | CEPHALIC (p_non_ceph 0.0022) | CEPHALIC (0.0021) |
| Placenta | ANTERIOR (p_post 0.127) | ANTERIOR (0.123) |
| QC, 6 exam sweeps + 14 QC test clips | reference | **identical** states and messages |
| Compute time | 39–49 s (laptop CPU) | 69 s (emulator; **not** representative of the A21) |

### Galaxy A21s (SM-A217F, Exynos 850: 8 × Cortex-A55, 3 GB RAM, Android 12)

**Memory budget.** Android reports 2.77 GB of RAM. About 1.8 GB is already used before AIMIX starts (kernel, system services, resident apps), so the realistic budget is **~1 GB**. AIMIX idles at ~440 MB.

**Why fetal position took 15 minutes.** A 10-sweep 1024×768 exam (~200 frames per sweep, 1992 frames in total) took 1067 s to analyse; fetal position alone took 888 s. Time per frame on the phone (64 frames, 4 threads):

| Step | Phone | Laptop |
|---|---|---|
| Image encoder (mobilefetalclip, float32, 11.4 M parameters) | **316 ms** (190 ms with 8 threads) | 18 ms |
| Preprocessing (Pillow resize + normalize) | 31 ms | 6 ms |
| Python → Java tensor transfer | ~5 ms | – |

The encoder ran on **every frame** (1992 × 316 ms ≈ 10.5 min). XNNPACK made it slower (676 ms with 4 threads, 499 ms with 8): the encoder's GELU (`Erf`) and dynamic-shape operations are not XNNPACK operations, so the graph is cut into many pieces that switch between the two engines, and ONNX Runtime's CPU kernels are already optimized for float32 on ARM. GA/EFW is not affected the same way because it already used only 24 frames per sweep.

**24-frame input (this change).** GA/EFW (sv3.1) uses frames `floor(i·T/24)`; fetal position v0.2.4 uses `round(linspace(0, T−1, 24))`. `load_sweep_sampled` reads only those frames (from the decode cache, memory-mapped, when present; otherwise it decodes the MP4 and keeps only the sampled frames, or decodes only those DICOM frames) and passes the total frame count along. Mock exam on the phone (10 synthetic 1024×768 sweeps, 200 frames each, 4 threads):

| Stage | Before (real exam, same size) | After (mock exam) |
|---|---|---|
| GA/EFW | 81 s | 55 s |
| Fetal position | 888 s | **95 s** |
| Placenta (unchanged, all frames) | 93 s | 93 s |
| Whole analysis | 1067 s | **245 s** |

On mock data on the laptop, the sampled input is bit-identical to slicing the full decode (MP4 and DICOM, cache on and off), and GA/EFW's preprocessing output is bit-identical to running it on the whole sweep.

## 6. Limitations

### Phase 1
- **LLM and RAG: on-device only when a model file is on the phone** (section 9); otherwise mocked: the AI overview is the fixed "[MOCK OVERVIEW …]" text, and free-text chat questions get the "guideline lookup is disabled" reply. Rule-based chat answers (patient status, referral, protocol, visual questions) work as before.
- **On-device LLM not yet run inside the app on a phone.** The whole path (backend → llama-server → Qwen3.5 → numpy KB) was tested on the laptop; on the A21s only the model speed was measured with `llama-bench` (the phone was disconnected afterwards). The A56 is not measured yet.
- **Qwen3.5 instead of Llama 3.2.** The prompts were written for Llama 3.2 on the Jetson. The overview and chat texts of Qwen3.5-2B/4B have not been reviewed clinically; the safety filters of `main.py` still apply (one sentence was removed by them in the first laptop test).
- **CPU only.** There is no GPU or NNAPI execution provider. XNNPACK was measured and is slower (section 5).
- **Memory.** The A21s leaves ~1 GB for AIMIX; the GA/EFW stage still reached ~1.66 GB of app memory in the mock run (the phone swaps to compressed RAM). Each sweep is still decoded in full once (cache, background after upload), and the placenta model still reads every frame.
- **24-frame sampling is not re-validated for fetal position.** The classifier and thresholds were fitted on every frame (v0.2.4's own note). With the local change, the fan box (non-896×768 input) and the black-frame share warning are also computed on the 24 sampled frames instead of every frame. The 24-frame results have only been checked on mock data here; the model team should confirm them on validation exams.
- **Only MP4 and DICOM uploads are accepted.** `.avi`, `.mov` and other containers get HTTP 415.
- **JPEG-compressed DICOM.** There is no pylibjpeg, GDCM or pyjpegls for Android, so pydicom has only its built-in decoders plus Pillow. The Chaquopy Pillow 11 wheel is built with libjpeg but **without OpenJPEG** (checked in the build: no `openjp2` library, no `jpg_2000` codec). Result: uncompressed and RLE DICOMs work; JPEG Baseline (8-bit) and 8-bit JPEG Extended should work through Pillow (not yet tested on the phone); **JPEG 2000, JPEG Lossless and JPEG-LS DICOMs cannot be decoded** and are refused at upload with a 422 `DICOM_UNREADABLE`. `dicom_decode.py`'s docstring mentions JPEG 2000 sweeps on the Jetson: if the probe exports JPEG 2000, those DICOMs do not work on the phone (MP4 does). Fix options: build OpenJPEG + a Pillow with it for Chaquopy, or decode JPEG 2000 in Java/C (e.g. an OpenJPEG JNI library) through the bridge.
- **QC metadata and frame count.** The QC report still says `decoder_profile: opencv_ffmpeg_BGR2GRAY`, but on Android the decoder is MediaNDK, and it counts the extra frame (section 4, item 10). There is also no `ffprobe`, so container metadata reads as "UNAVAILABLE". The states and messages shown to the nurse were identical on all emulator test clips.
- **QC timeout** cannot kill a stuck check (thread instead of process).
- **ONNX Runtime telemetry.** `onnxruntime-android` 1.32.0 contains a telemetry HTTP client (`ai.onnxruntime.telemetry`) with no public switch in the Java API. For a medical app this needs a decision (check what it sends, block it, or use a build without it).
- **APK size:** ~398 MB for arm64 only (230 MB before the LLM: + ~90 MB MiniLM embedder, + ~80 MB llama.cpp with debug symbols). The `.gguf` model (1.3–2.7 GB) is not in the APK. That is fine for sideloading; Google Play would need an asset pack.
- **llama-server listens on 127.0.0.1:8091** while it runs. It is not reachable from the network. Since 2026-12-17, other apps and web pages on the same phone get HTTP 401: `llm_local.py` generates a new random API key (`secrets.token_urlsafe(32)`) at every start, gives it to llama-server through the `LLAMA_API_KEY` environment variable (not the command line, so it is not in the process list), and sends it as `Authorization: Bearer …`. The key is never stored and never reaches the web app. Tested in `test_llm_local.py` (fake server: key sent, new key at each start; real server: request without the key → 401). **Still open:** the backend on 8081 has no authentication and allows CORS from any origin, so another app, or a web page open in the phone's browser, could call it and read exam data.

### Pre-existing (unchanged by the migration, recorded here)
- **Resize differences between Pillow and OpenCV.** Reference code and on-device code resize with different libraries, and the results are not pixel-identical. Pillow's `BILINEAR`/`BICUBIC` antialias when downscaling; OpenCV's `INTER_AREA`/`INTER_LINEAR` do not.
  - GA/EFW: `ga_efw_model_cdss/src/deploy/preprocess_reference.py` uses Pillow `BILINEAR`; `ondevice_runner_sv3.py` uses OpenCV `INTER_AREA`/`INTER_LINEAR`. The file's own note measures ~1/255 pixel deltas.
  - Fetal position: `v0.2.4/pipeline/preprocess.py` uses Pillow `BICUBIC`; `v0.2.4/pipeline/input_format.py` uses OpenCV `INTER_AREA`.
  - Placenta selector: `placenta_position_ap_v1/selector/selector_core.py` uses Pillow `BILINEAR` (line 31) and OpenCV `INTER_AREA` (line 34). `tools/compare_resize.py` measures this.
  - On Android these interact with the older OpenCV/Pillow builds, so parity must be re-checked on the device build.
- **GPU vs CPU arithmetic.** The Jetson runs the models with CUDA, the phone on the CPU, both in float32. Different kernels add in a different order, which gives small numeric differences.
- The MP4 crop boxes (`MP4_CROP_BOXES`) and the last-resort `VSCAN_MM_PER_PX` are only measured for specific recording sizes.
- The placenta model never assesses low-lying placenta or previa.
- `MAX_KB_DISTANCE` (RAG relevance cut-off) is uncalibrated, and its comment says cosine distance while ChromaDB measures squared L2 (section 4, item 12).
- The knowledge base file is named for Qwen2.5-7B, while the Jetson generates with Llama 3.2 (`llama3.2:latest`).
- The chat test `status_refer_both` expects "small for gestational age" in the REFER reasons. The current code reports SGA as a research output that is never used for referral, so the test expectation is out of date (seen on 2026-12-14; the chat code is not touched by this migration).

## 7. Build, install, debug, test

```bash
# web app -> Android project
cd aimix-frontend && npm run build && npx cap sync android

# APK (JDK 17 or 21; a Python 3.10 on the build machine for Chaquopy's pip)
cd android
export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64
export AIMIX_BUILD_PYTHON=/path/to/python3.10          # only if python3.10 is not on PATH
./gradlew assembleDebug                                  # phone build (arm64)
./gradlew assembleDebug -PaimixAbis=arm64-v8a,x86_64     # also runs on an x86_64 emulator

adb install -r app/build/outputs/apk/debug/app-debug.apk
adb logcat -s python.stdout python.stderr AIMIX-Backend  # backend logs ("AIMIX platform: ...", uvicorn, QC)
adb forward tcp:18081 tcp:8081                           # call the on-phone API from a laptop (testing only)
```

The backend files ship from `aimix-backend/` at build time. Edit them there and rebuild; the app recopies them after each update.

**Mock-data tests** (synthetic sweeps only, no patient data; run from `aimix-backend/` with the backend's Python environment):
```bash
python android_tests/test_sampled_input.py     # sample table, extra-frame rule, sampled == full[idx], GA and position parity
python android_tests/test_mock_exam.py         # whole analysis through the API on a local server
MOCK_EXAM_BASE=http://127.0.0.1:18081 python android_tests/test_mock_exam.py   # the same on the phone (after adb forward)
python android_tests/test_llm_local.py         # tokenizer, numpy KB, llama-server client (fake server)
AIMIX_TEST_LLAMA_SERVER=../llm_android/bin-linux/llama-b13335/llama-server \
AIMIX_TEST_LLM_MODEL=../llm_android/models/Qwen3.5-2B-Q4_K_M.gguf \
    python android_tests/test_llm_local.py     # + the backend's overview and chat through a real model
```

**Putting a model on the phone** (not in the APK; the app picks the first `*.gguf` of this folder at start):
```bash
adb shell mkdir -p /sdcard/Android/data/com.aimix.app/files/models
adb push llm_android/models/Qwen3.5-4B-Q4_K_M.gguf /sdcard/Android/data/com.aimix.app/files/models/
adb shell am force-stop com.aimix.app            # restart: the log says "AIMIX LLM: on-device, <model> ..."
adb exec-out run-as com.aimix.app cat files/aimix_home/llama_server.log   # llama-server's own log
```

## 8. Next steps

**Speed and memory:**
- Placenta still reads every frame (93 s): check with the model team whether it can use a sample too.
- Single pass per sweep: decode once, compute GA/EFW, position embeddings and placenta while only one sweep is in memory (possibly at upload time), and stop caching full sweeps.
- Fetal position: int8 quantization of the encoder (needs a parity check); OpenCV instead of Pillow for its preprocessing (~1 min; needs a parity check).

**On the A21s:**
- Turn the screen off during an analysis and check that it still finishes.
- Kill the app mid-analysis and check the "interrupted" handling.

**Model teams:**
- Validate fetal position with 24 frames per sweep, including the fan box on 24 frames (section 6).
- Let the QC use the same extra-frame rule, or decode for the QC through `main.py`.

**Tests:**
- Upload a JPEG/JPEG 2000 DICOM.

**On-device LLM (section 9):**
- Install on the A56 with Qwen3.5-4B and Qwen3.5-2B; measure overview/chat time and memory, and run an analysis right after a chat (the LLM must be stopped first).
- Review the Qwen3.5 overview and chat texts clinically; adapt the prompts if needed.
- Strip llama.cpp's debug symbols (NDK `llvm-strip`) and keep only the CPU variants needed (~-60 MB); int8 MiniLM (~-65 MB, needs a retrieval parity check).
- Decide how the model file reaches the phones (download at first start, or provisioning).

**Other:**
- Trim the APK (matplotlib comes in only through scikit-image 0.18).

## 9. On-device LLM and RAG (llama.cpp)

Ollama cannot run inside an APK, but it is a wrapper around **llama.cpp** and uses the same GGUF model files. The backend now talks to llama.cpp's own server instead.

**How it works on the phone**
1. At start, `aimix_launcher` looks for `libllama_server.so` in the app's native-library folder and a `.gguf` in `/sdcard/Android/data/com.aimix.app/files/models/`. Both present → `MOCK_RAG=0`, `LLM_BACKEND=llamacpp`, `KB_STORE=numpy`. One missing → mocked, as before.
2. The first overview or chat question calls `load_llm()`: MiniLM embedder (ONNX, through the shim) + `kb_numpy/` (1169 passages, pre-embedded on the laptop, so nothing is re-embedded on the phone). Then `ollama_client.chat(...)`, which is now `LlamaServerClient`: it starts `llama-server` as a **child process** (a native program, so this works, unlike a second Python) and waits for `/health`.
3. The request goes to `/v1/chat/completions` with thinking off (`enable_thinking: false`); `num_predict` becomes `max_tokens` (default cap 400 when the code sets none).
4. Before each analysis, `unload_llm()` sends the Ollama "unload" call (`keep_alive=0`), which now **stops the process** and gives back all its memory before the vision models load. If Android kills llama-server for memory, the backend survives; the overview/chat then shows its usual error text.

Settings (environment, set by the launcher): `AIMIX_LLAMA_SERVER`, `AIMIX_LLM_MODEL`, `AIMIX_LLM_PORT` (8091), `AIMIX_LLM_CTX` (4096), `AIMIX_LLM_THREADS` (4, generation), `AIMIX_LLM_BATCH_THREADS` (8, prompt), `AIMIX_LLM_MAX_TOKENS` (400), `AIMIX_LLM_LOG_DIR`. The request timeout is the existing `OLLAMA_TIMEOUT_S` (300 s).

**llama.cpp build:** the prebuilt Android arm64 release `b13335` (`llm_android/bin/llama-b13335`, from github.com/ggml-org/llama.cpp releases). It contains CPU variants from armv8.0 to armv9.2; ggml picks the best one at run time. Models: `unsloth/Qwen3.5-2B-GGUF` and `unsloth/Qwen3.5-4B-GGUF`, `Q4_K_M`, SHA-256 checked against Hugging Face, in `llm_android/models/`.

**Measured**

Galaxy A21s, `llama-bench`, app stopped (tokens per second; the Exynos 850 has no ARM dot-product instructions, so llama.cpp uses its slowest armv8.0 code):

| Model | File | Prompt (8 threads) | Prompt (4 threads) | Generation |
|---|---|---|---|---|
| Qwen3.5-2B Q4_K_M | 1.28 GB | 7.7 | 3.9 | ~2 |
| Qwen3.5-4B Q4_K_M | 2.74 GB | 2.5 | – | **0.08** (the model does not fit in the ~1.3 GB of free RAM; Android re-reads it from flash) |

The overview prompt is ~1211 tokens and the chat prompt ~880, so on the A21s the 2B would need ~3–4 min per overview and the 4B is unusable. The A21s is not the target device.

Laptop (x86 CPU, the same llama.cpp release), the backend's own overview and chat through `android_tests/test_llm_local.py`:

| Model | Server start | Overview (1211-token prompt, ~90-token reply) | Chat (882-token prompt) |
|---|---|---|---|
| Qwen3.5-2B | 3 s | 11–13 s (prompt 180–260 tok/s, reply 28 tok/s) | 7.5 s |
| Qwen3.5-4B | 6 s | 32 s (prompt 67 tok/s, reply 12 tok/s) | 25 s |

Both models answered the overview and chat with retrieved ISUOG passages and sources; the 2B overview had one sentence removed by `main.py`'s consistency filter (it linked the placenta to the referral rules).
