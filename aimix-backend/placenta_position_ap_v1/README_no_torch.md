# Placenta position A/P (torch-free deployment)

Patient-level **anterior / posterior** classification of the placenta. It does **not** assess low-lying placenta or previa.
The `0.5` decision threshold is the model's default rule, not a calibrated clinical threshold.

Runs with `onnxruntime`, `numpy`, `opencv-python-headless` and `Pillow`. **No torch, no torchvision, no downloads.**

## Files

| File | Used on the Jetson | What it is |
| --- | --- | --- |
| `selector_official_holdout_v1.onnx` | yes | Frame selector model (copy it here; SHA-256 must be `ccaabc40…c9ea6870`) |
| `selector_core.py` | yes | Scores every frame and picks candidates. Resize = Pillow bilinear on the float image |
| `position_core.py` | yes | `PlacentaPositionClassifier`: selector → 4 frames per sweep → ONNX encoder → NumPy head |
| `position_ap_encoder_v1.onnx` | yes | Per-frame encoder: `[N,1,224,224]` in 0–1 → `[N,576]` |
| `position_ap_head_v1.npz` | yes | LayerNorm(576) + Linear(576→1) weights |
| `position_ap_config_v1.json` | yes | Settings from the checkpoint + file hashes |
| `tools/` | **no** | Development only (need torch): export, parity check, resize comparison, original torch code + checkpoint |

## Use

```python
from selector_core import PlacentaFrameSelector
from position_core import PlacentaPositionClassifier

selector = PlacentaFrameSelector("selector_official_holdout_v1.onnx", provider="cpu", resize_backend="pil")
classifier = PlacentaPositionClassifier(selector, providers=("CPUExecutionProvider",))
result = classifier.predict_patient(sweeps)   # list or generator of uint8 [T,H,W], acquisition order
# {"predicted_class": "anterior"|"posterior", "posterior_probability": ..., "anterior_probability": ...,
#  "n_sweeps_used": ..., "n_frames_used": ..., "selection": [{"sweep_input_index": 0, "selected_frame_indices": [...]}, ...]}
```

Sweeps: OpenCV decode, BGR → gray, `uint8`, all frames, no other preprocessing.

## Regenerating / checking (development machine with torch)

```bash
cd tools
python3 export_position_onnx.py --checkpoint position_ap_deploy_v1.pt --out ..
python3 parity_check.py --selector-onnx ../selector_official_holdout_v1.onnx --patient /path/P123_2026-10-19
```

Export check on the real checkpoint: encoder features within 5e-6 of torch, posterior probability within 4e-7.
End-to-end check (stand-in selector, synthetic sweeps): same selected frames, posterior within 3e-6.

