# retrieval_parity.py
import json, numpy as np
from sentence_transformers import SentenceTransformer
from onnx_minilm import OnnxMiniLM

kb = json.load(open("knowledge_base_v4_qwen2.5_7b.json"))
docs = [e["text"] for e in kb]
st = SentenceTransformer("./local_minilm", device="cpu")
ox = OnnxMiniLM("./local_minilm_onnx", max_length=256)

D_st = st.encode(docs, batch_size=32, normalize_embeddings=True)
D_ox = ox.encode(docs)

questions = [
    "What is the normal fetal weight at 34 weeks?",
    "When should I refer a small for gestational age baby?",
    "What does breech presentation mean at 36 weeks?",
    "How do I perform the vertical sweep?",
    "What are the signs of macrosomia?",
    "Gestational age: 34.0 weeks. Estimated fetal weight: 2100 gr. Position CEPHALIC.",
    "How is gestational age estimated from ultrasound?",
    "What should I do if the image quality is poor?",
    "When is a repeat scan indicated?",
    "What is low-lying placenta?",
]
same = 0
for q in questions:
    a = np.argsort(-(D_st @ st.encode(q, normalize_embeddings=True)))[:3]
    b = np.argsort(-(D_ox @ ox.encode(q)))[:3]
    same += list(a) == list(b)
    print(list(a), list(b), "OK" if list(a) == list(b) else "DIFF")
print(f"{same}/{len(questions)} identical top-3")
print("doc cosine min:", (D_st * D_ox).sum(1).min())
