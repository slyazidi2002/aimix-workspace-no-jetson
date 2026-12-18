"""Helpers that let main.py run inside the Android APK (Chaquopy), with no effect on the Jetson/Docker build.

On Android the Python interpreter is a library loaded inside the app process (libpython.so): there is no
`python` executable to start child processes with, and no `ffmpeg` program. This module provides in-process
replacements for those two things. Everything here is only activated when IS_ANDROID is true (or when
AIMIX_INPROCESS_QC=1 / AIMIX_NO_FFMPEG=1 force it, to test the Android paths on a laptop).
"""
import os
import subprocess
import threading
import traceback
from pathlib import Path

# Android always sets ANDROID_ROOT / ANDROID_DATA in the environment of every app process.
IS_ANDROID = "ANDROID_ROOT" in os.environ and "ANDROID_DATA" in os.environ

INPROCESS_QC = IS_ANDROID or os.environ.get("AIMIX_INPROCESS_QC", "0") == "1"
NO_FFMPEG = IS_ANDROID or os.environ.get("AIMIX_NO_FFMPEG", "0") == "1"


def lower_thread_priority(nice: int = 10) -> None:
    """Android: make the calling thread a background thread (Linux nice +10 for this thread only), so the
    WebView and the web server keep the CPU when a sweep is checked or decoded. No-op elsewhere. Only ever used
    on threads that run nothing else afterwards (a thread can lower its priority, not raise it back)."""
    if not IS_ANDROID:
        return
    try:
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), nice)   # PRIO_PROCESS + tid = this thread
    except Exception:
        pass


# =====================================================================================================
# 1. dev7 QC without a child process
# =====================================================================================================
# genaimix_qc_dev5.worker.run_saved_sweep builds the command
#     [sys.executable, '-m', 'genaimix_qc_dev5.cli', <recording>, '--json', <out>,
#      '--baseline-config', <file>, '--experimental-config', <file>, ('--acquisition', <file>)]
# and hands it to genaimix_qc.worker._run_child(command, timeout, env, workdir), which must return an object
# with .returncode (0 MEASURED, 2 UNSUPPORTED, 1 otherwise) after the CLI wrote <out>.
# _run_child_inprocess does exactly what genaimix_qc_dev5.cli.main does, on a thread of this process.
# The vendor files are not modified: the name is replaced in the worker module's namespace at runtime.

def _parse_qc_command(command):
    args = list(command)
    if "-m" in args:                                    # drop [python, -m, module]
        args = args[args.index("-m") + 2:]
    recording, opts, i = None, {}, 0
    while i < len(args):
        a = args[i]
        if a.startswith("--"):
            opts[a[2:].replace("-", "_")] = args[i + 1]
            i += 2
        else:
            recording = a
            i += 1
    if recording is None or "json" not in opts:
        raise ValueError(f"unexpected QC command: {command!r}")
    return recording, opts


def _run_child_inprocess(command, timeout, env, workdir):
    from genaimix_qc_dev5.api import analyze
    from genaimix_qc_dev5.cli import atomic_new_json, read_object

    recording, opts = _parse_qc_command(command)
    out_json = Path(opts["json"])
    outcome = {}

    def work():
        lower_thread_priority()
        try:
            result = analyze(Path(recording),
                             read_object(Path(opts["baseline_config"])) if "baseline_config" in opts else None,
                             read_object(Path(opts["experimental_config"])) if "experimental_config" in opts else None,
                             acquisition=read_object(Path(opts["acquisition"])) if "acquisition" in opts else None)
            atomic_new_json(out_json, result)
            status = result["baseline"].get("status")
            outcome["rc"] = 0 if status == "MEASURED" else 2 if status == "UNSUPPORTED" else 1
        except BaseException as exc:                    # same as the CLI exiting with an error
            outcome["rc"] = 1
            outcome["err"] = f"{type(exc).__name__}: {exc}"
            print(f"WARNING: in-process QC failed for {os.path.basename(str(recording))}:")
            traceback.print_exc()

    # A Python thread cannot be killed from outside: on timeout it is left to finish in the background
    # (daemon, so it never blocks shutdown) and the sweep is reported as QC_UNAVAILABLE by the caller.
    t = threading.Thread(target=work, name="qc-dev7-inprocess", daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise subprocess.TimeoutExpired(command, timeout)
    return subprocess.CompletedProcess(command, outcome.get("rc", 1), stderr=outcome.get("err", ""))


def hard_links_allowed(folder=None) -> bool:
    """Android's SELinux policy forbids apps to create hard links (link() -> EACCES) in their own storage."""
    import tempfile
    try:
        with tempfile.TemporaryDirectory(dir=folder) as d:
            a = os.path.join(d, "a")
            open(a, "w").close()
            os.link(a, os.path.join(d, "b"))
        return True
    except OSError:
        return False


def _atomic_new_json_nolink(path, data):
    """Same contract as genaimix_qc_dev5.cli.atomic_new_json (publish a complete new file, refuse to overwrite an
    existing file or symlink) without os.link: the name is claimed with O_CREAT|O_EXCL (fails on any existing
    entry, symlinks included), the content is written and fsynced to a temp file, which then replaces the claimed
    empty file with os.replace (atomic). The JSON is never visible half-written."""
    import json
    import tempfile
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=".qc-", suffix=".tmp",
                                     delete=False) as stream:
        pending = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            pending.unlink(missing_ok=True)
            raise
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)   # FileExistsError if anything is there
        os.close(fd)
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


class _Cv2VideoCaptureCompat:
    """Stand-in for the `cv2` module inside genaimix_qc.io only. OpenCV < 4.5.2 (the Android build is 4.5.1)
    has no VideoCapture(filename, apiPreference, params) overload; the QC calls exactly that with CAP_FFMPEG.
    Here the params are applied with cap.set(), and if the FFmpeg backend cannot open the file the automatic
    backend choice is used (on Android: the MediaNDK decoder). Every other attribute is the real cv2."""

    CAP_PROP_N_THREADS = 70          # constant added in OpenCV 4.5.2; set() ignores it where unsupported

    def __init__(self, cv2_module):
        self._cv2 = cv2_module
        self.backend_used = None

    def __getattr__(self, name):
        return getattr(self._cv2, name)

    def VideoCapture(self, *args):
        cv2 = self._cv2
        if len(args) != 3:
            return cv2.VideoCapture(*args)
        filename, api, params = args
        cap = cv2.VideoCapture(filename, api)
        if not cap.isOpened() and api != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(filename, cv2.CAP_ANY)
        for prop, value in zip(list(params)[0::2], list(params)[1::2]):
            try:
                cap.set(int(prop), float(value))
            except Exception:
                pass
        try:
            used = cap.getBackendName() if cap.isOpened() else None
        except Exception:
            used = None
        if used != self.backend_used:
            print(f"Recording QC: MP4 decoded with the OpenCV {used} backend")
            self.backend_used = used
        return cap


def _videocapture_params_supported(cv2) -> bool:
    try:
        cv2.VideoCapture("", cv2.CAP_ANY, []).release()
        return True
    except TypeError:
        return False
    except Exception:
        return True                  # the overload exists (the empty file name just failed)


def install_qc_opencv_compat() -> bool:
    """Give genaimix_qc.io a VideoCapture that accepts the 3-argument form, if this OpenCV lacks it."""
    try:
        import cv2
        import genaimix_qc.io as qc_io
    except ImportError:
        return False
    if _videocapture_params_supported(cv2):
        return False
    qc_io.cv2 = _Cv2VideoCaptureCompat(cv2)
    print(f"Recording QC: OpenCV {cv2.__version__} has no VideoCapture(file, api, params); compatibility "
          f"wrapper installed (FFmpeg backend if it opens the file, else OpenCV's automatic choice).")
    return True


def install_inprocess_qc() -> bool:
    """Replace the QC child-process runner with the in-process one (and, where hard links are forbidden, the
    QC's link-based JSON publisher). Returns True if installed."""
    if not INPROCESS_QC:
        return False
    try:
        import genaimix_qc_dev5.cli as c
        import genaimix_qc_dev5.worker as w
    except ImportError as e:
        print(f"WARNING: in-process QC not installed, QC package missing ({e})")
        return False
    w._run_child = _run_child_inprocess
    install_qc_opencv_compat()
    if IS_ANDROID or not hard_links_allowed(os.getcwd()):
        # The QC publishes its reports with os.link, which Android forbids for apps (EACCES)
        c.atomic_new_json = _atomic_new_json_nolink
        w.atomic_new_json = _atomic_new_json_nolink
        print("Recording QC writes its reports without hard links (not allowed on this platform).")
    print("Recording QC runs in-process (no child process on this platform).")
    return True


# =====================================================================================================
# 2. MP4 writing without the ffmpeg program
# =====================================================================================================
def write_mp4_opencv(pixel_array, mp4_path, fps=30):
    """[T, H, W] gray or [T, H, W, 3] RGB uint8 -> MP4 with cv2.VideoWriter (mp4v; avc1 if available).
    Raises RuntimeError if this OpenCV build cannot write MP4 (then the caller reports the format as unsupported)."""
    import cv2
    import numpy as np

    if pixel_array.ndim < 3:
        raise ValueError("Expected a sweep (multiple frames), got a single image.")
    if pixel_array.dtype != np.uint8:
        lo, hi = pixel_array.min(), pixel_array.max()
        pixel_array = ((pixel_array.astype(np.float32) - lo) * (255.0 / max(hi - lo, 1))).astype(np.uint8)
    is_color = pixel_array.ndim == 4
    h, w = pixel_array.shape[1], pixel_array.shape[2]

    part = f"{os.path.splitext(mp4_path)[0]}.part.mp4"
    writer = None
    for fourcc in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(part, cv2.VideoWriter_fourcc(*fourcc), float(fps), (w, h), True)
        if writer.isOpened():
            break
        writer.release()
        writer = None
    if writer is None:
        raise RuntimeError("this OpenCV build cannot write MP4 files")
    try:
        for frame in pixel_array:
            writer.write(frame[..., ::-1].copy() if is_color else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()
    if not os.path.exists(part) or os.path.getsize(part) == 0:
        raise RuntimeError("OpenCV wrote an empty MP4")
    os.replace(part, mp4_path)
    return mp4_path


# =====================================================================================================
# 3. Memory statistics
# =====================================================================================================
def peak_rss_mb() -> float:
    """Peak RSS of this process in MB (resource.getrusage, else /proc/self/status VmHWM)."""
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except Exception:
        pass
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except Exception:
        pass
    return 0.0


# =====================================================================================================
# 4. MP4 frame count from the sample table (Android decoder fix)
# =====================================================================================================
# OpenCV on Android decodes MP4 through the phone's MediaCodec (CAP_ANDROID_MEDIANDK). Measured on the A21s:
# every real frame matches FFmpeg (max 0.005 gray levels), but the decoder returns ONE EXTRA FRAME at the end of
# each sweep, an image that is not in the file (most likely the empty end-of-stream buffer, still holding an old
# picture, converted as a frame). The MP4 sample table (stsz box of the video track) lists every compressed frame
# stored in the file; a decoder cannot produce more real frames than that. It is NOT the header estimate
# (duration x fps) that CAP_PROP_FRAME_COUNT often returns.
def mp4_sample_count(path) -> "int | None":
    """Number of video samples in an MP4's sample table, or None when it cannot be read (not an MP4, fragmented
    MP4 without a sample table, no video track, damaged file). Reads only the box headers and the moov box."""
    import struct
    try:
        with open(path, "rb") as f:
            # Find the top-level moov box without reading the media data (mdat can be hundreds of MB)
            moov = None
            while True:
                head = f.read(8)
                if len(head) < 8:
                    break
                size, typ = struct.unpack(">I4s", head)
                hlen = 8
                if size == 1:
                    size, hlen = struct.unpack(">Q", f.read(8))[0], 16
                elif size == 0:                           # box runs to the end of the file
                    size = os.fstat(f.fileno()).st_size - f.tell() + hlen
                if size < hlen:
                    return None
                if typ == b"moov":
                    moov = f.read(size - hlen)
                    break
                f.seek(size - hlen, 1)
        if moov is None:
            return None

        def boxes(d, s, e):
            while s + 8 <= e:
                size, typ = struct.unpack(">I4s", d[s:s + 8])
                h = 8
                if size == 1:
                    size, h = struct.unpack(">Q", d[s + 8:s + 16])[0], 16
                elif size == 0:
                    size = e - s
                if size < h or s + size > e:
                    return
                yield typ, s + h, s + size
                s += size

        def find(d, s, e, path_):
            for typ, a, b in boxes(d, s, e):
                if typ == path_[0]:
                    yield from ([(a, b)] if len(path_) == 1 else find(d, a, b, path_[1:]))

        for ta, tb in find(moov, 0, len(moov), [b"trak"]):
            if any(moov[a + 8:a + 12] == b"vide" for a, _ in find(moov, ta, tb, [b"mdia", b"hdlr"])):
                for a, _ in find(moov, ta, tb, [b"mdia", b"minf", b"stbl", b"stsz"]):
                    n = struct.unpack(">I", moov[a + 8:a + 12])[0]
                    return n or None                      # 0: fragmented MP4, frames are in moof boxes
        return None
    except (OSError, struct.error):
        return None


def drop_android_extra_frame(n_decoded: int, path) -> int:
    """How many decoded frames to keep. On Android only, and only when the decoder returned exactly one frame
    more than the MP4's sample table lists, the last frame is the extra one and is dropped. Anything else (sample
    table unreadable, other differences, any other platform) keeps every frame, with a warning when it differs."""
    if not IS_ANDROID and os.environ.get("AIMIX_DROP_EXTRA_FRAME") != "1":
        return n_decoded
    n_table = mp4_sample_count(path)
    if n_table is None or n_decoded == n_table:
        return n_decoded
    if n_decoded == n_table + 1:
        return n_table
    print(f"WARNING {os.path.basename(str(path))}: decoded {n_decoded} frames, MP4 sample table lists {n_table}; "
          f"keeping every decoded frame")
    return n_decoded
