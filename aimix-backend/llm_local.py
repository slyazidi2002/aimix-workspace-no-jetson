"""On-device LLM without Ollama: llama.cpp's llama-server, started by this process when needed.

Ollama cannot run inside an APK, but it is a wrapper around llama.cpp and uses the same GGUF model files.
LlamaServerClient offers the part of ollama.Client that main.py uses:

    chat(model, messages, options=None, keep_alive=None) -> {"message": {"role", "content"}, ...}

* The first chat() starts llama-server as a CHILD PROCESS (it is a native executable, so this works on
  Android, unlike starting a second Python) and waits until it answers /health.
* chat(model, messages=[], keep_alive=0) - what main.unload_llm() sends to Ollama to drop the model - stops
  the process, which gives all its RAM back before the vision models run. A separate process also means
  that if Android kills it for memory, the backend survives (the chat then fails with its usual message).
* options: temperature -> temperature, num_predict -> max_tokens (as Ollama). Without num_predict the reply
  is capped at AIMIX_LLM_MAX_TOKENS (Ollama has no cap; a phone at a few tokens/s needs one).
* Thinking is turned off (Qwen3.5 templates: enable_thinking=false); any <think>...</think> left is removed.
* The `model` argument is ignored: the server serves the one GGUF it was started with.
* Every start uses a new random API key (env LLAMA_API_KEY); only this client sends it, so other apps or web
  pages on the phone that reach 127.0.0.1:<port> get HTTP 401.

Settings (environment):
  AIMIX_LLAMA_SERVER   path of the llama-server executable (on Android: <nativeLibraryDir>/libllama_server.so)
  AIMIX_LLM_MODEL      path of the .gguf file
  AIMIX_LLM_PORT       default 8091 (127.0.0.1 only)
  AIMIX_LLM_CTX        context length, default 4096
  AIMIX_LLM_THREADS    generation threads, default 4;  AIMIX_LLM_BATCH_THREADS prompt threads, default 8
  AIMIX_LLM_MAX_TOKENS default 400
  AIMIX_LLM_START_TIMEOUT_S  default 180 (loading the model from flash)"""
import json
import os
import re
import secrets
import subprocess
import threading
import time
import urllib.error
import urllib.request

_THINK = re.compile(r"<think>.*?</think>\s*", re.S)


class LlamaServerClient:
    def __init__(self, server_bin=None, model_path=None, port=None, timeout=300.0):
        self.server_bin = server_bin or os.environ.get("AIMIX_LLAMA_SERVER", "")
        self.model_path = model_path or os.environ.get("AIMIX_LLM_MODEL", "")
        self.port = int(port or os.environ.get("AIMIX_LLM_PORT", "8091"))
        self.base = f"http://127.0.0.1:{self.port}"
        self.timeout = timeout
        self.ctx = int(os.environ.get("AIMIX_LLM_CTX", "4096"))
        self.threads = int(os.environ.get("AIMIX_LLM_THREADS", "4"))
        self.batch_threads = int(os.environ.get("AIMIX_LLM_BATCH_THREADS", "8"))
        self.max_tokens = int(os.environ.get("AIMIX_LLM_MAX_TOKENS", "400"))
        self.start_timeout = float(os.environ.get("AIMIX_LLM_START_TIMEOUT_S", "180"))
        self.proc = None
        self.api_key = None               # new random key at every start, known only to this process
        self.log_path = None
        self._lock = threading.Lock()
        self.last_timings = None          # llama-server's own timings of the last reply (tokens, ms)
        self.last_start_seconds = None

    # ---------------------------------------------------------------- process
    def _command(self):
        return [self.server_bin, "-m", self.model_path, "--host", "127.0.0.1", "--port", str(self.port),
                "-c", str(self.ctx), "-t", str(self.threads), "-tb", str(self.batch_threads),
                "-np", "1", "--jinja", "--no-webui"]

    def _headers(self):
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = "Bearer " + self.api_key
        return h

    def _healthy(self):
        try:
            req = urllib.request.Request(self.base + "/health", headers=self._headers())
            with urllib.request.urlopen(req, timeout=2) as r:
                return r.status == 200
        except Exception:
            return False

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def ensure_started(self):
        with self._lock:
            if self.running():
                return
            for what, path in (("llama-server", self.server_bin), ("model", self.model_path)):
                if not path or not os.path.isfile(path):
                    raise RuntimeError(f"on-device LLM: {what} not found ({path!r})")
            bin_dir = os.path.dirname(os.path.abspath(self.server_bin))
            env = dict(os.environ)
            # The ggml libraries sit next to the executable (on Android: all in nativeLibraryDir)
            env["LD_LIBRARY_PATH"] = bin_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
            # Random API key: llama-server then answers only requests carrying it. Given through the
            # environment, not the command line, so it does not show in the process list.
            self.api_key = secrets.token_urlsafe(32)
            env["LLAMA_API_KEY"] = self.api_key
            self.log_path = os.path.join(os.environ.get("AIMIX_LLM_LOG_DIR", bin_dir if os.access(bin_dir, os.W_OK)
                                                        else os.getcwd()), "llama_server.log")
            log = open(self.log_path, "ab")
            t0 = time.perf_counter()
            print(f"-> Starting on-device LLM: {os.path.basename(self.model_path)} (port {self.port})")
            self.proc = subprocess.Popen(self._command(), cwd=bin_dir, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT)
            log.close()
            while time.perf_counter() - t0 < self.start_timeout:
                if self.proc.poll() is not None:
                    code = self.proc.returncode
                    self.proc = None
                    raise RuntimeError(f"llama-server exited with code {code} while loading (see {self.log_path})")
                if self._healthy():
                    self.last_start_seconds = time.perf_counter() - t0
                    print(f"   on-device LLM ready in {self.last_start_seconds:.1f}s")
                    return
                time.sleep(0.5)
            self._stop_locked()
            raise RuntimeError(f"llama-server not ready after {self.start_timeout:g}s (see {self.log_path})")

    def _stop_locked(self):
        p, self.proc = self.proc, None
        if p is None or p.poll() is not None:
            return
        p.terminate()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=5)

    def stop(self):
        with self._lock:
            if self.running():
                print("-> Stopping on-device LLM (frees its RAM)")
            self._stop_locked()

    # ---------------------------------------------------------------- Ollama-like API
    def chat(self, model=None, messages=None, options=None, keep_alive=None, **_ignored):
        if keep_alive == 0 and not messages:            # Ollama's "unload the model now"
            self.stop()
            return {"model": model, "message": {"role": "assistant", "content": ""}, "done": True}
        self.ensure_started()
        options = options or {}
        body = {"messages": messages, "stream": False,
                "max_tokens": int(options.get("num_predict") or self.max_tokens),
                "chat_template_kwargs": {"enable_thinking": False}}
        for k in ("temperature", "top_p", "top_k", "seed"):
            if k in options:
                body[k] = options[k]
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers=self._headers())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"llama-server HTTP {e.code}: {e.read()[:300]!r}") from None
        content = (data["choices"][0]["message"].get("content") or "")
        content = _THINK.sub("", content).strip()
        self.last_timings = data.get("timings")
        return {"model": model, "message": {"role": "assistant", "content": content}, "done": True,
                "timings": self.last_timings}
