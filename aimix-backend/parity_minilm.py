# parity_minilm.py
import json, numpy as np
from sentence_transformers import SentenceTransformer
from onnx_minilm import OnnxMiniLM

kb = json.load(open("knowledge_base_v4_qwen2.5_7b.json"))
texts = [e["text"] for e in kb[:200]] + ["Gestational age: 34.0 weeks. Estimated fetal weight: 2100 gr. Position CEPHALIC."]
a = SentenceTransformer("./local_minilm", device="cpu").encode(texts, batch_size=32)
print("ST output norm (≈1.0 means ST normalizes):", np.linalg.norm(a, axis=1).mean())
b = OnnxMiniLM("./local_minilm_onnx").encode(texts)
an = a / np.linalg.norm(a, axis=1, keepdims=True)
cos = (an * b).sum(1)
print("cosine min/mean:", cos.min(), cos.mean())   # want > 0.999
