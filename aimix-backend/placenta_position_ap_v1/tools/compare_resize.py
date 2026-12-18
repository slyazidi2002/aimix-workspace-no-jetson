"""Selector resize: torch F.interpolate (training) vs torch-free replacements."""
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

rng = np.random.default_rng(0)

def fake_ultrasound(h, w):
    """Speckled fan on black, bright tissue edges, a white overlay text: similar statistics to a Vscan frame."""
    img = np.zeros((h, w), np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = w / 2, -0.1 * h
    r = np.hypot(xx - cx, yy - cy); ang = np.degrees(np.arctan2(xx - cx, yy - cy))
    fan = (np.abs(ang) < 38) & (r > 0.15 * h) & (r < 1.05 * h)
    tissue = 90 + 60 * np.sin(r / 23.0) + 40 * np.cos(ang / 6.0)
    speckle = rng.rayleigh(0.6, (h, w))
    img[fan] = (tissue * speckle)[fan]
    img[fan & (np.abs(r - 0.6 * h) < 6)] = 250            # bright interface
    img = np.clip(img, 0, 255).astype(np.uint8)
    cv2.putText(img, "Vscan 13cm", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 2)
    return img

def torch_resize(frames):                      # exactly selector_core.resize_batch(backend="torch")
    x = torch.from_numpy(np.stack(frames)).unsqueeze(1).float().div_(255.0)
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
    return x.contiguous().numpy()

def pil_float_resize(frames):                  # proposed replacement: Pillow on the float image (mode "F")
    out = np.empty((len(frames), 1, 224, 224), np.float32)
    for i, g in enumerate(frames):
        im = Image.fromarray(g.astype(np.float32) / 255.0)
        out[i, 0] = np.asarray(im.resize((224, 224), Image.BILINEAR), dtype=np.float32)
    return out

def pil_uint8_resize(frames):                  # variant: Pillow on uint8, then /255 (rounds to 8 bits)
    return np.stack([np.asarray(Image.fromarray(g).resize((224, 224), Image.BILINEAR), np.float32) / 255.0
                     for g in frames])[:, None]

def opencv_area_resize(frames):                # exactly selector_core.resize_batch(backend="opencv")
    a = np.stack([cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA) for im in frames])
    return np.ascontiguousarray(a[:, None].astype(np.float32) / 255.0)

for (h, w) in [(768, 896), (1080, 1440)]:
    frames = [fake_ultrasound(h, w) for _ in range(32)]
    t0 = time.perf_counter(); ref = torch_resize(frames); t_ref = time.perf_counter() - t0
    print(f"\n=== {len(frames)} frames {w}x{h} -> 224x224   (torch: {t_ref*1000:.0f} ms) ===")
    print(f"{'method':<26}{'max |diff|':>12}{'mean |diff|':>13}{'max in 0-255':>14}{'time ms':>9}")
    for name, fn in [("Pillow float (proposed)", pil_float_resize), ("Pillow uint8 then /255", pil_uint8_resize),
                     ("OpenCV INTER_AREA", opencv_area_resize)]:
        t0 = time.perf_counter(); out = fn(frames); t = time.perf_counter() - t0
        d = np.abs(out - ref)
        print(f"{name:<26}{d.max():>12.2e}{d.mean():>13.2e}{d.max()*255:>14.2f}{t*1000:>9.0f}")
