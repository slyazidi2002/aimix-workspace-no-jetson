"""Builds kb_numpy/ (the knowledge base for KB_STORE=numpy) on a laptop, so the phone does not embed the
1169 passages at first use. Run from aimix-backend/:  python3 tools/build_kb_numpy.py
The phone rebuilds it by itself if the KB file or EMBEDDER_TAG changes (the fingerprint no longer matches)."""
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)

from kb_store import NumpyKB          # noqa: E402
from onnx_minilm import OnnxMiniLM    # noqa: E402

KB_FILE = "knowledge_base_v4_qwen2.5_7b.json"     # = main.KB_FILE
EMBEDDER_TAG = "onnx-minilm-v1"                    # = main.EMBEDDER_TAG

raw = open(KB_FILE, "rb").read()
entries = json.loads(raw)
t0 = time.perf_counter()
emb = OnnxMiniLM("./local_minilm_onnx").encode([e["text"] for e in entries])
kb = NumpyKB()
kb.add(documents=[e["text"] for e in entries], embeddings=emb,
       metadatas=[{"source_name": e.get("source_name", "Unknown Book"), "section": e.get("section", "General Section"),
                   "page": str(e.get("page", "N/A")), "topic": e.get("topic", "General")} for e in entries],
       ids=[e["id"] for e in entries])
kb.save("./kb_numpy", f"{EMBEDDER_TAG}:{hashlib.sha256(raw).hexdigest()}")
print(f"kb_numpy/: {kb.count()} entries, {emb.shape}, {time.perf_counter() - t0:.1f}s")
