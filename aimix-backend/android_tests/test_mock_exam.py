"""End-to-end analysis on a synthetic exam (no patient data): 10 mock 1024x768 MP4 sweeps are uploaded through the
API, then /api/compute runs GA/EFW, fetal position and placenta. Checks that the analysis completes and that GA/EFW
and fetal position read only 24 frames per sweep. The numbers themselves mean nothing (the sweeps are not
ultrasound). The mock session folder is deleted afterwards.

Run from aimix-backend/ with the backend's Python environment:
    python android_tests/test_mock_exam.py
"""
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
os.chdir(BACKEND)
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("MOCK_RAG", "1")
os.environ.setdefault("RESEARCH_REPO_PATH", str(BACKEND / "ga_efw_model_cdss"))
os.environ.setdefault("EXPORT_DIR", str(BACKEND / "ga_efw_model_cdss" / "results" / "deploy" / "export"))
os.environ.setdefault("SWEEP_DEPTH_CM_10", "16")
os.environ.setdefault("SWEEP_DEPTH_CM_6", "16")

from test_sampled_input import mock_sweep, write_mp4  # noqa: E402

PID, DATE = "MOCK-0001", "2026-12-15"
PORT = int(os.environ.get("MOCK_EXAM_PORT", "18999"))
# MOCK_EXAM_BASE=http://127.0.0.1:18081 (after `adb forward tcp:18081 tcp:8081`): run the same mock exam on the
# phone's backend instead of a local one (only HTTP is used; the frame-count check is then skipped).
REMOTE = os.environ.get("MOCK_EXAM_BASE")


class Client:
    """Minimal HTTP client against the backend served by uvicorn on 127.0.0.1:PORT (as on the phone)."""
    def __init__(self):
        import json, threading, urllib.request, uuid
        self.json, self.urllib, self.uuid = json, urllib.request, uuid

    def _req(self, path, body, ctype, timeout=3600):
        r = self.urllib.Request(f"{REMOTE or f'http://127.0.0.1:{PORT}'}{path}", data=body, method="POST",
                                headers={"Content-Type": ctype})
        try:
            with self.urllib.urlopen(r, timeout=timeout) as resp:
                return resp.status, self.json.loads(resp.read() or b"null")
        except self.urllib.HTTPError as e:
            return e.code, e.read().decode(errors="replace")

    def post_json(self, path, obj):
        return self._req(path, self.json.dumps(obj).encode(), "application/json")

    def upload(self, path, fields):
        b = self.uuid.uuid4().hex
        parts = [f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
                 for k, v in fields.items()]
        parts += [f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{Path(path).name}\"\r\n"
                  f"Content-Type: video/mp4\r\n\r\n".encode(), Path(path).read_bytes(), f"\r\n--{b}--\r\n".encode()]
        return self._req("/api/upload_single", b"".join(parts), f"multipart/form-data; boundary={b}")


def serve(app):
    import threading
    import urllib.request
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning"))
    server.install_signal_handlers = lambda: None
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=2)
            return server
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("backend did not start")


def main_remote():
    tmp = Path(tempfile.mkdtemp(prefix="mock_exam_", dir=BACKEND / "android_tests"))
    try:
        client = Client()
        print("init_session:", client.post_json("/api/init_session", {"patient_id": PID, "patient_date": DATE,
                                                                       "clear": True})[0])
        for i in range(10):
            p = tmp / f"mock_{i + 1:02d}.mp4"
            write_mp4(mock_sweep(200, seed=100 + i), p)    # ~10 s at 20 fps, like a real sweep
            st, body = client.upload(p, {"patient_id": PID, "slot_index": str(i)})
            print(f"upload {p.name}: {st} {str(body)[:100]}")
        time.sleep(20)                                     # let the phone's background decode finish
        if os.environ.get("MOCK_EXAM_UPLOAD_ONLY") == "1":  # stop here (e.g. to measure memory after uploads)
            print("uploads done (MOCK_EXAM_UPLOAD_ONLY=1)")
            return 0
        t0 = time.perf_counter()
        st, body = client.post_json("/api/compute", {"patient_id": PID, "patient_date": DATE})
        print(f"\ncompute: HTTP {st} in {time.perf_counter() - t0:.1f} s")
        data = (body.get("data") or body) if isinstance(body, dict) else body
        for k in ("ga_weeks", "efw_grams", "fetal_position", "placenta_position"):
            if isinstance(data, dict) and k in data:
                print(f"  {k}: {data[k]}")
        print("\nRESULT:", "PASS" if st == 200 else "FAIL")
        return 0 if st == 200 else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    if REMOTE:
        return main_remote()
    import main as m

    calls = []                                             # every sampled read: (file, frames read, total)
    orig = m.load_sweep_sampled

    def spy(path, index_fn):
        frames, n = orig(path, index_fn)
        calls.append((os.path.basename(str(path)), len(frames), n))
        return frames, n
    m.load_sweep_sampled = spy

    tmp = Path(tempfile.mkdtemp(prefix="mock_exam_", dir=BACKEND / "android_tests"))
    session_dir = None
    try:
        serve(m.app)
        client = Client()
        st, _ = client.post_json("/api/init_session", {"patient_id": PID, "patient_date": DATE, "clear": True})
        print("init_session:", st)
        for i in range(10):
            p = tmp / f"mock_{i + 1:02d}.mp4"
            write_mp4(mock_sweep(80 + i, seed=100 + i), p)
            st, body = client.upload(p, {"patient_id": PID, "slot_index": str(i)})
            print(f"upload {p.name}: {st} {str(body)[:120]}")
        session_dir = Path(m.PATIENT_PATH_SESSION) if getattr(m, "PATIENT_PATH_SESSION", None) else None
        if hasattr(m, "_prefetch_queue"):
            m._prefetch_queue.join()                       # as on the device: decoded while the nurse scans
        t0 = time.perf_counter()
        st, body = client.post_json("/api/compute", {"patient_id": PID, "patient_date": DATE})
        dt = time.perf_counter() - t0
        data = (body.get("data") or body) if isinstance(body, dict) else body
        print(f"\ncompute: HTTP {st} in {dt:.1f} s")
        if st != 200:
            print(str(body)[:500])
        for k in ("ga_weeks", "efw_grams", "fetal_position", "placenta_position", "action"):
            if isinstance(data, dict) and k in data:
                print(f"  {k}: {data[k]}")
        ok = st == 200
        ga = [c for c in calls if c[1] <= 24]
        print(f"\nsampled reads: {len(calls)} (GA/EFW + position: 2 per sweep), frames read per call: "
              f"{sorted(set(c[1] for c in calls))}, totals: {sorted(set(c[2] for c in calls))}")
        ok &= len(calls) == 20 and len(ga) == 20
        print("\nRESULT:", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        m.load_sweep_sampled = orig
        shutil.rmtree(tmp, ignore_errors=True)
        if session_dir and session_dir.name.startswith(PID) and session_dir.exists():
            shutil.rmtree(session_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
