"""Knowledge-base search without ChromaDB (Android: chromadb has no wheel for Chaquopy).

NumpyKB keeps the passages, their metadata and their embeddings in memory and searches them exactly
(1169 passages x 384 floats = 1.8 MB, a full scan is < 1 ms). It offers the part of the ChromaDB collection
API that main.py uses: count(), add(...) and query(query_embeddings, n_results, include).

Distances are the same as the ChromaDB collection of main.py: that collection is created without a
"hnsw:space" setting, so ChromaDB uses its default, SQUARED L2. With normalized embeddings this is
2 - 2*cos (0 = identical, 4 = opposite), i.e. twice the cosine distance. MAX_KB_DISTANCE is compared to it.
ChromaDB's HNSW index is approximate; this search is exact, so the top results can differ in rare ties.

The store is saved as <dir>/kb.npz (embeddings) + <dir>/kb.json (ids, documents, metadatas)."""
import json
import os

import numpy as np


class NumpyKB:
    def __init__(self, ids=None, documents=None, metadatas=None, embeddings=None):
        self.ids = list(ids or [])
        self.documents = list(documents or [])
        self.metadatas = list(metadatas or [])
        self.embeddings = (np.asarray(embeddings, dtype=np.float32).reshape(len(self.ids), -1)
                           if embeddings is not None and len(self.ids) else np.zeros((0, 0), np.float32))

    def count(self):
        return len(self.ids)

    def add(self, documents, embeddings, metadatas, ids):
        emb = np.asarray(embeddings, dtype=np.float32)
        self.embeddings = emb if self.count() == 0 else np.concatenate([self.embeddings, emb])
        self.ids += list(ids)
        self.documents += list(documents)
        self.metadatas += list(metadatas)

    def query(self, query_embeddings, n_results=10, include=("documents", "metadatas", "distances")):
        out = {k: [] for k in ("ids", "documents", "metadatas", "distances")}
        for q in np.asarray(query_embeddings, dtype=np.float32).reshape(-1, self.embeddings.shape[1] or 1):
            if self.count() == 0:
                order, d = np.zeros(0, int), np.zeros(0, np.float32)
            else:
                d = ((self.embeddings - q) ** 2).sum(axis=1)               # squared L2, as ChromaDB
                order = np.argsort(d, kind="stable")[:n_results]
            out["ids"].append([self.ids[i] for i in order])
            out["documents"].append([self.documents[i] for i in order])
            out["metadatas"].append([self.metadatas[i] for i in order])
            out["distances"].append([float(d[i]) for i in order])
        return {k: v for k, v in out.items() if k == "ids" or k in include}

    def save(self, folder, fingerprint):
        os.makedirs(folder, exist_ok=True)
        tmp = os.path.join(folder, "kb.tmp.npz")
        np.savez(tmp, embeddings=self.embeddings)
        os.replace(tmp, os.path.join(folder, "kb.npz"))
        with open(os.path.join(folder, "kb.json.tmp"), "w") as f:
            json.dump({"fingerprint": fingerprint, "ids": self.ids, "documents": self.documents,
                       "metadatas": self.metadatas}, f)
        os.replace(os.path.join(folder, "kb.json.tmp"), os.path.join(folder, "kb.json"))

    @classmethod
    def load(cls, folder, fingerprint):
        """The saved store, or None when it is missing, unreadable or was built from another KB/embedder."""
        try:
            with open(os.path.join(folder, "kb.json")) as f:
                meta = json.load(f)
            if meta.get("fingerprint") != fingerprint:
                return None
            emb = np.load(os.path.join(folder, "kb.npz"))["embeddings"]
            if emb.shape[0] != len(meta["ids"]):
                return None
            return cls(meta["ids"], meta["documents"], meta["metadatas"], emb)
        except Exception:
            return None
