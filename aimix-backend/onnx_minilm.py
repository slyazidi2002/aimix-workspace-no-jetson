"""Torch-free MiniLM sentence embedder (ONNX Runtime + HF tokenizers).
Without the `tokenizers` package (Android: no wheel for Python 3.10) it uses bert_wordpiece.BertWordPiece,
which gives the same token ids (checked on the whole knowledge base by android_tests/test_llm_local.py)."""
import os
import numpy as np
import onnxruntime as ort
try:
    from tokenizers import Tokenizer
except ImportError:
    Tokenizer = None


class OnnxMiniLM:
    def __init__(self, model_dir, providers=("CPUExecutionProvider",),
                 max_length=256, normalize=True):
        self.normalize = normalize
        if Tokenizer is not None:
            self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
            self.tok.enable_truncation(max_length=max_length)
            self.tok.enable_padding(pad_id=0, pad_token="[PAD]")   # BERT uncased vocab
            self.py_tok = None
        else:
            from bert_wordpiece import BertWordPiece
            self.tok = None
            self.py_tok = BertWordPiece(os.path.join(model_dir, "tokenizer.json"), max_length=max_length)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(os.path.join(model_dir, "model.onnx"), so,
                                         providers=list(providers))
        self.input_names = {i.name for i in self.sess.get_inputs()}

    def encode(self, texts, batch_size=32):
        single = isinstance(texts, str)
        if single:
            texts = [texts]
        out = []
        for i in range(0, len(texts), batch_size):
            if self.tok is not None:
                enc = self.tok.encode_batch(texts[i:i + batch_size])
                ids = np.array([e.ids for e in enc], dtype=np.int64)
                mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            else:
                ids, mask = self.py_tok.encode_batch(texts[i:i + batch_size])
                ids, mask = np.array(ids, dtype=np.int64), np.array(mask, dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self.sess.run(None, feed)[0]                      # (B, T, 384)
            m = mask[..., None].astype(np.float32)
            out.append((hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None))  # mean pooling
        emb = np.concatenate(out).astype(np.float32)
        if self.normalize:
            emb /= np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
        return emb[0] if single else emb

