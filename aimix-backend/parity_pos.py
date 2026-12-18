# parity_pos.py   run from v0.2:  python parity_pos.py /path/to/sweep_01.mp4
import sys, numpy as np
from pathlib import Path
from PIL import Image
from pipeline import onnx_embedding_torch as old, onnx_embedding as new

CFG, ONNX = Path("model/mobileclip2_s0_fetal.json"), Path("model/mobilefetalclip.onnx")
frames = [f for _, f, _ in new.iter_video_frames(Path(sys.argv[1]))][::10][:100]
po, pn = old.load_preprocess(CFG), new.load_preprocess(CFG)
d = max(float(np.abs(po(Image.fromarray(f)).numpy() - pn(f)).max()) for f in frames)
print("max abs diff, preprocessed tensor:", d)          # want <= ~1e-3
eo = old.encode_frames(old.OnnxEmbedder(ONNX), po, frames)
en = new.encode_frames(new.OnnxEmbedder(ONNX), pn, frames)
cos = (eo * en).sum(1)
print("embedding cosine min/mean:", cos.min(), cos.mean())   # want > 0.999
