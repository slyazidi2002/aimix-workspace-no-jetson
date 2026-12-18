"""MobileFetalCLIP image preprocessing without PyTorch (numpy + Pillow).

Reproduces the released transform exactly: Resize(256, bicubic, antialias) on the shorter side -> CenterCrop(256) ->
RGB -> /255 -> Normalize(ImageNet mean / std) -> NCHW float32. Pillow's bicubic resize is what torchvision uses for
PIL images, so the result is identical (parity gate: embedding cosine >= 0.9999).
"""

from __future__ import annotations

import numpy as np
from PIL import Image

SIZE = 256
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def preprocess_frame(gray: np.ndarray) -> np.ndarray:
    """One grayscale uint8 frame [H, W] -> float32 [3, 256, 256]."""
    img = Image.fromarray(np.ascontiguousarray(gray, dtype=np.uint8), mode="L").convert("RGB")
    w, h = img.size
    if w <= h:
        nw, nh = SIZE, int(SIZE * h / w)
    else:
        nw, nh = int(SIZE * w / h), SIZE
    img = img.resize((nw, nh), Image.BICUBIC)
    top, left = int(round((nh - SIZE) / 2.0)), int(round((nw - SIZE) / 2.0))
    x = np.asarray(img.crop((left, top, left + SIZE, top + SIZE)), np.float32).transpose(2, 0, 1) / 255.0
    return (x - MEAN) / STD


def preprocess_batch(frames: np.ndarray) -> np.ndarray:
    """Grayscale uint8 frames [N, H, W] -> float32 [N, 3, 256, 256]."""
    return np.stack([preprocess_frame(f) for f in frames])
