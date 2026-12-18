"""Starts the AIMIX FastAPI backend (aimix-backend/main.py) inside the Android app.

Called once from BackendService.java (Chaquopy), after the backend folder was copied from the APK assets to
<filesDir>/aimix_home. The server listens on 127.0.0.1:8081 only (the WebView's apiService.js URL), so no other
device on the network can reach it.
"""
import os
import sys
import threading
import time
import traceback

HOST = "127.0.0.1"
PORT = 8081

_state = {"status": "stopped", "error": None, "server": None}


def _env_defaults(home: str):
    # Same settings as docker-compose.yml's backend service, adapted to the phone (LLM/RAG mocked in phase 1)
    defaults = {
        "MOCK_RAG": "1",
        "ANONYMIZED_TELEMETRY": "False",
        "SWEEP_DEPTH_CM_10": "16",
        "SWEEP_DEPTH_CM_6": "16",
        "RESEARCH_REPO_PATH": os.path.join(home, "ga_efw_model_cdss"),
        "EXPORT_DIR": os.path.join(home, "ga_efw_model_cdss", "results", "deploy", "export"),
        "PLACENTA_AP_PROVIDER": "cpu",
        # Decode threads per DICOM sweep: the A21 has 8 small cores; keep some for the server and the UI
        "SWEEP_DECODE_WORKERS": "3",
        # Decoded-sweep cache (.npy, ~100-300 MB per sweep): keep at least 2 GB of the phone free (Jetson: 5)
        "SWEEP_CACHE_MIN_FREE_GB": "2",
        # ONNX Runtime threads per model (read by the onnxruntime shim). The A21s has 8 cores; measured on the
        # fetal-position encoder: 316 ms/frame with 4 threads, 190 ms with 8. Models run one at a time.
        "AIMIX_ORT_THREADS": "8",
        # Except GA/EFW: it is the memory peak of the analysis (~1.66 GB app memory with 4 threads); with 8 threads
        # Android's low-memory killer stopped the app during that stage (A21s, 2026-12-15).
        "AIMIX_ORT_THREADS_BY_MODEL": "sv3_sweep_sv3.1.onnx=4",
    }
    for k, v in defaults.items():
        os.environ.setdefault(k, v)
    _llm_settings(home)


def _android_dirs():
    """(nativeLibraryDir, app-specific external files dir) of this app, or (None, None) off Android."""
    try:
        from java import jclass
        app = jclass("com.chaquo.python.Python").getPlatform().getApplication()
        ext = app.getExternalFilesDir(None)
        return app.getApplicationInfo().nativeLibraryDir, (ext.getAbsolutePath() if ext is not None else None)
    except Exception:
        return None, None


def _llm_settings(home: str):
    """Turns the on-device LLM + RAG on (MOCK_RAG=0, llama.cpp, numpy KB) when both are on the phone:
      * llama-server, packaged in the APK as <nativeLibraryDir>/libllama_server.so (build.gradle,
        stageLlamaServer; Android only lets an app run programs from that folder)
      * a .gguf model: AIMIX_LLM_MODEL, or the first *.gguf in <external files dir>/models/, i.e.
        /sdcard/Android/data/com.aimix.app/files/models/ (adb push it there; it is not in the APK).
    Otherwise the LLM stays mocked as in phase 1. The choice is printed in the log."""
    if os.environ.get("AIMIX_LLM_FORCE_MOCK") == "1":
        return
    lib_dir, ext_dir = _android_dirs()
    server = os.environ.get("AIMIX_LLAMA_SERVER") or (os.path.join(lib_dir, "libllama_server.so") if lib_dir else "")
    model = os.environ.get("AIMIX_LLM_MODEL", "")
    if not model and ext_dir:
        models_dir = os.path.join(ext_dir, "models")
        try:
            ggufs = sorted(f for f in os.listdir(models_dir) if f.endswith(".gguf"))
        except OSError:
            ggufs = []
        if ggufs:
            model = os.path.join(models_dir, ggufs[0])
    if not (server and os.path.isfile(server) and model and os.path.isfile(model)):
        print(f"AIMIX LLM: mocked (llama-server {'found' if server and os.path.isfile(server) else 'missing'}, "
              f"model {'found' if model and os.path.isfile(model) else 'missing'})")
        return
    os.environ["MOCK_RAG"] = "0"
    for k, v in {
        "LLM_BACKEND": "llamacpp",
        "KB_STORE": "numpy",                          # chromadb cannot be installed on Android
        "AIMIX_LLAMA_SERVER": server,
        "AIMIX_LLM_MODEL": model,
        "AIMIX_LLM_LOG_DIR": home,                    # llama_server.log next to the backend's files
        "AIMIX_LLM_THREADS": "4",                     # generation (memory-bound: more threads do not help)
        "AIMIX_LLM_BATCH_THREADS": "8",               # reading the prompt (compute-bound: all cores)
    }.items():
        os.environ.setdefault(k, v)
    print(f"AIMIX LLM: on-device, {os.path.basename(model)} via {server}")


# Requests during which the phone must not sleep (the analysis, and an upload with its QC)
_KEEP_AWAKE_PATHS = ("/api/compute", "/api/upload_single")


def _add_keep_awake(app):
    """Hold BackendService's partial wake lock while a long request runs. No-op off Android."""
    try:
        from java import jclass
        service = jclass("com.aimix.app.BackendService")
    except Exception:
        return

    @app.middleware("http")
    async def _keep_awake(request, call_next):
        if request.url.path not in _KEEP_AWAKE_PATHS:
            return await call_next(request)
        service.beginWork(request.url.path)
        try:
            return await call_next(request)
        finally:
            service.endWork()


def _log_platform():
    """One line per library version and the video backends of this OpenCV build (useful in field logs)."""
    try:
        import platform
        import cv2
        import numpy
        import scipy
        backends = [cv2.videoio_registry.getBackendName(b) for b in cv2.videoio_registry.getStreamBackends()]
        print(f"AIMIX platform: Python {platform.python_version()}, numpy {numpy.__version__}, "
              f"scipy {scipy.__version__}, OpenCV {cv2.__version__} (video file backends: {', '.join(backends)})")
    except Exception as e:
        print(f"AIMIX platform: could not read versions ({e})")


def _serve(home: str):
    try:
        t0 = time.perf_counter()
        _env_defaults(home)
        os.chdir(home)                      # main.py uses paths relative to its folder (./temp_sessions, ...)
        if home not in sys.path:
            sys.path.insert(0, home)

        _log_platform()
        import uvicorn
        import main                        # loads configs and static data (models load lazily per analysis)
        print(f"AIMIX backend imported in {time.perf_counter() - t0:.1f} s")
        _add_keep_awake(main.app)

        config = uvicorn.Config(main.app, host=HOST, port=PORT, loop="asyncio", http="h11",
                                lifespan="on", log_level="info", workers=1)
        server = uvicorn.Server(config)
        # Signal handlers can only be installed on the main thread; Android owns process signals anyway.
        server.install_signal_handlers = lambda: None
        _state["server"] = server
        _state["status"] = "running"
        server.run()
        _state["status"] = "stopped"
    except BaseException as e:
        traceback.print_exc()
        _state["status"] = "error"
        _state["error"] = f"{type(e).__name__}: {e}"


def start(home: str) -> str:
    """Start the server on a background thread (idempotent). Returns the current status."""
    if _state["status"] in ("starting", "running"):
        return _state["status"]
    _state["status"] = "starting"
    _state["error"] = None
    threading.Thread(target=_serve, args=(home,), name="aimix-backend", daemon=True).start()
    return _state["status"]


def status() -> str:
    return _state["status"] if not _state["error"] else f"error: {_state['error']}"


def stop():
    server = _state.get("server")
    if server is not None:
        server.should_exit = True
