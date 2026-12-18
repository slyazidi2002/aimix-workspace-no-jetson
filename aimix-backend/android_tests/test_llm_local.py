"""On-device LLM/RAG pieces used instead of Ollama + ChromaDB (no patient data).

Part 1 - always:
  * bert_wordpiece gives the same token ids as the HF `tokenizers` package (whole KB + edge cases)
  * kb_store.NumpyKB gives the same top results and distances as the existing ChromaDB (if chromadb is installed)
  * llm_local.LlamaServerClient against a FAKE llama-server (a tiny Python HTTP server): start + wait for
    /health, Ollama-style chat() mapping (num_predict -> max_tokens, thinking off, <think> removed),
    keep_alive=0 stops the process, clear error when the model file is missing.
Part 2 - only with a real llama-server and GGUF (skipped otherwise):
    AIMIX_TEST_LLAMA_SERVER=/path/llama-server AIMIX_TEST_LLM_MODEL=/path/model.gguf \\
        python android_tests/test_llm_local.py
  runs the backend's own overview (debug endpoint function) and a chat question through llama-server
  with the numpy KB, then checks that unload_llm() stops the server.

Run from aimix-backend/:  python android_tests/test_llm_local.py
"""
import json
import os
import socket
import sys
import tempfile
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
os.chdir(BACKEND)
sys.path.insert(0, str(BACKEND))

FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


# --------------------------------------------------------------------------------------------- part 1
def test_tokenizer():
    from bert_wordpiece import BertWordPiece
    try:
        from tokenizers import Tokenizer
    except ImportError:
        print("SKIP  tokenizer parity (tokenizers not installed)")
        return
    ref = Tokenizer.from_file("local_minilm_onnx/tokenizer.json")
    ref.enable_truncation(max_length=256)
    ref.no_padding()
    mine = BertWordPiece("local_minilm_onnx/tokenizer.json", 256)
    texts = [e["text"] for e in json.load(open("knowledge_base_v4_qwen2.5_7b.json"))]
    texts += ["Café naïve – “quotes” 胎儿 ½ x² ﬁ", "tabs\tand\nnewlines​ \x00 �", "a" * 150 + " end",
              "What does EFW < 10th centile mean? Is 1,850 g OK at 32+1 w?"]
    bad = [t for t in texts if ref.encode(t).ids != mine.encode(t)]
    check("pure-Python tokenizer == HF tokenizers", not bad, f"{len(texts)} texts, {len(bad)} different")


def test_numpy_kb():
    import hashlib
    import numpy as np
    from kb_store import NumpyKB
    from onnx_minilm import OnnxMiniLM
    raw = open("knowledge_base_v4_qwen2.5_7b.json", "rb").read()
    kb = NumpyKB.load("kb_numpy", "onnx-minilm-v1:" + hashlib.sha256(raw).hexdigest())
    check("kb_numpy/ present and matches the KB file", kb is not None and kb.count() == len(json.loads(raw)))
    if kb is None:
        return
    check("NumpyKB.load refuses another fingerprint", NumpyKB.load("kb_numpy", "other") is None)
    emb = OnnxMiniLM("./local_minilm_onnx")
    v = emb.encode("breech presentation at 36 weeks")
    r = kb.query([v], n_results=5, include=["documents", "distances"])
    d = r["distances"][0]
    check("NumpyKB query shape and order", len(r["documents"][0]) == 5 and d == sorted(d) and "metadatas" not in r)
    try:
        import chromadb
    except ImportError:
        print("SKIP  NumpyKB == ChromaDB (chromadb not installed)")
        return
    col = chromadb.PersistentClient(path="./chroma_db", settings=chromadb.Settings(anonymized_telemetry=False)) \
        .get_collection("ultrasound_guidelines")
    same = 0
    qs = ["What does EFW below the 10th centile mean?", "placenta posterior", "when should I refer for small baby",
          "Gestational age: 32.1 weeks. Estimated fetal weight: 1850 gr. Position CEPHALIC."]
    for q in qs:
        v = emb.encode(q)
        a = col.query(query_embeddings=[v.tolist()], n_results=6, include=["distances"])
        b = kb.query([v], n_results=6, include=["distances"])
        same += a["ids"][0] == b["ids"][0] and np.allclose(a["distances"][0], b["distances"][0], atol=1e-4)
    check("NumpyKB == ChromaDB (ids + distances)", same == len(qs), f"{same}/{len(qs)}")


FAKE_SERVER = r'''
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
time.sleep(1.0)                                   # "loading the model"
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404); self.end_headers(); self.wfile.write(b"{}")
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        content = "<think>hidden</think>ECHO " + json.dumps({"max_tokens": body.get("max_tokens"),
                  "temperature": body.get("temperature"), "kw": body.get("chat_template_kwargs"),
                  "n": len(body["messages"]), "args": args,
                  "key_ok": self.headers.get("Authorization") == "Bearer " + os.environ.get("LLAMA_API_KEY", "-")})
        out = json.dumps({"choices": [{"message": {"content": content}}], "timings": {"predicted_n": 3}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(out)
HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def test_client_fake():
    from llm_local import LlamaServerClient
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
        server = Path(d) / "llama-server"
        server.write_text(f"#!{sys.executable}\n{FAKE_SERVER}")
        server.chmod(0o755)
        model = Path(d) / "m.gguf"
        model.write_bytes(b"GGUF")
        saved_log_dir = os.environ.get("AIMIX_LLM_LOG_DIR")
        os.environ["AIMIX_LLM_LOG_DIR"] = d
        c = LlamaServerClient(str(server), str(model), port=free_port(), timeout=10)
        r = c.chat("ignored", [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
                   options={"temperature": 0.1, "num_predict": 180})
        txt = r["message"]["content"]
        check("client starts the server and waits for /health", c.running() and c.last_start_seconds >= 0.9,
              f"{c.last_start_seconds:.1f}s")
        check("<think> removed", txt.startswith("ECHO "), txt[:40])
        sent = json.loads(txt[5:])
        check("num_predict -> max_tokens, temperature, thinking off",
              sent["max_tokens"] == 180 and sent["temperature"] == 0.1 and sent["kw"] == {"enable_thinking": False}
              and sent["n"] == 2)
        check("server bound to 127.0.0.1 with the model", "127.0.0.1" in sent["args"] and str(model) in sent["args"])
        key1 = c.api_key
        check("random API key given by env (not on the command line) and sent",
              sent["key_ok"] and len(key1 or "") >= 40 and not any(key1 in a for a in sent["args"]))
        r2 = c.chat("x", [{"role": "user", "content": "u"}])
        check("default max_tokens cap", json.loads(r2["message"]["content"][5:])["max_tokens"] == c.max_tokens)
        pid = c.proc.pid
        c.chat("x", [], keep_alive=0)
        check("keep_alive=0 stops the server", not c.running() and not Path(f"/proc/{pid}").exists() or
              Path(f"/proc/{pid}/status").read_text().find("zombie") >= 0)
        r3 = c.chat("x", [{"role": "user", "content": "again"}])
        check("restarts on the next chat", c.running() and r3["message"]["content"].startswith("ECHO"))
        check("new API key at each start", c.api_key != key1 and json.loads(r3["message"]["content"][5:])["key_ok"])
        c.stop()
        bad = LlamaServerClient(str(server), str(Path(d) / "missing.gguf"), port=free_port())
        try:
            bad.chat("x", [{"role": "user", "content": "u"}])
            check("missing model -> clear error", False)
        except RuntimeError as e:
            check("missing model -> clear error", "model not found" in str(e), str(e)[:60])
        if saved_log_dir is None:
            os.environ.pop("AIMIX_LLM_LOG_DIR", None)
        else:
            os.environ["AIMIX_LLM_LOG_DIR"] = saved_log_dir


# --------------------------------------------------------------------------------------------- part 2
CARD = {"ga_weeks": 32.1, "ga_days": 224.7, "ga_sigma_days": 7.5, "efw_grams": 1850.0, "sga_prob": 0.12,
        "flag_refer": False, "flag_uncertain": False, "flag_sga": False}


def test_real_backend():
    server, model = os.environ.get("AIMIX_TEST_LLAMA_SERVER"), os.environ.get("AIMIX_TEST_LLM_MODEL")
    if not (server and model):
        print("SKIP  real llama-server + backend (set AIMIX_TEST_LLAMA_SERVER and AIMIX_TEST_LLM_MODEL)")
        return
    os.environ.update({"MOCK_RAG": "0", "LLM_BACKEND": "llamacpp", "KB_STORE": "numpy",
                       "AIMIX_LLAMA_SERVER": server, "AIMIX_LLM_MODEL": model, "AIMIX_DEBUG_ENDPOINTS": "1",
                       "AIMIX_LLM_PORT": str(free_port()),
                       "RESEARCH_REPO_PATH": str(BACKEND / "ga_efw_model_cdss"),
                       "EXPORT_DIR": str(BACKEND / "ga_efw_model_cdss" / "results" / "deploy" / "export")})
    os.environ.setdefault("AIMIX_LLM_LOG_DIR", tempfile.gettempdir())
    import main
    t0 = time.perf_counter()
    out = main.debug_overview(main.OverviewTestRequest(card=CARD, fetal_position="CEPHALIC",
                                                       placenta_position="POSTERIOR"))
    t_over = time.perf_counter() - t0
    tim = main.ollama_client.last_timings or {}
    print("\n--- raw overview from the model ---\n" + str(out["raw_overview"]) + "\n--- shown to the user ---\n"
          + str(out["ai_overview"]) + "\n")
    print(f"overview: {t_over:.1f}s total, server start {main.ollama_client.last_start_seconds or 0:.1f}s, "
          f"prompt {tim.get('prompt_n')} tok @ {tim.get('prompt_per_second', 0):.1f} tok/s, "
          f"reply {tim.get('predicted_n')} tok @ {tim.get('predicted_per_second', 0):.1f} tok/s")
    raw = out["raw_overview"] or ""
    check("overview generated by llama-server", bool(raw.strip()) and "<think>" not in raw)
    check("overview used the numpy KB", len(out["retrieved_docs"]) == 3)
    # Like another app / a web page on the phone: same port, no key
    import urllib.error, urllib.request
    req = urllib.request.Request(main.ollama_client.base + "/v1/chat/completions", method="POST",
                                 data=json.dumps({"messages": [{"role": "user", "content": "hi"}],
                                                  "max_tokens": 4}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=30).read()
        status = 200
    except urllib.error.HTTPError as e:
        status = e.code
    check("request without the API key refused", status == 401, f"HTTP {status}")

    ctx = {"patient_id": "MOCK-LLM", "ga_weeks": 32.1, "efw_grams": 1850, "growth_category": "AGA",
           "fetal_position": "CEPHALIC", "placenta_position": "POSTERIOR", "recommended_action": "CONTINUE_CARE",
           "action_reasons": []}
    t0 = time.perf_counter()
    r = main.chat_endpoint(main.ChatRequest(message="What does the estimated fetal weight tell me about growth?",
                                            patient_id="MOCK-LLM", context=ctx, current_screen="report"))
    tim = main.ollama_client.last_timings or {}
    print(f"\n--- chat reply ({time.perf_counter() - t0:.1f}s, prompt {tim.get('prompt_n')} tok, "
          f"reply {tim.get('predicted_n')} tok) ---\n{r}\n")
    reply = r.get("reply") if isinstance(r, dict) else None
    check("chat answered", bool(reply) and "unable to reach" not in reply, (reply or "")[:60])
    main.unload_llm()
    check("unload_llm() stops llama-server", not main.ollama_client.running())


if __name__ == "__main__":
    test_tokenizer()
    test_numpy_kb()
    test_client_fake()
    test_real_backend()
    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
