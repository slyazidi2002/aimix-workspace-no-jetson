# fetal_position_v0.2.1

**The v0.2 model, unchanged, with two changes to how it runs:**
- **No PyTorch.** Runs on onnxruntime + numpy + OpenCV + Pillow only.
- **Numpy arrays as input.** Your code decodes the sweeps (mp4 or DICOM) and passes arrays.

Same predictions, thresholds and result JSON as v0.2.

## Install

```bash
pip install -r requirements.txt          # onnxruntime (or onnxruntime-gpu on the device), numpy, opencv-python-headless, Pillow
python predict_onnx.py --check-test-vectors   # install check: exit 0 = OK
```

## Use from Python (recommended)

```python
from fetal_position import FetalPosition

fp = FetalPosition(providers=["CUDAExecutionProvider", "CPUExecutionProvider"])   # load once
result = fp.predict(sweeps, fps=20.0)    # returns the result dict (same JSON as v0.2)
```

**`sweeps`:** a list of **10 or 6** numpy arrays, one per sweep, **in scanning order**: V1 … VK, then H1 … HK.

| Each array | |
|---|---|
| Shape | `[frames, height, width]` |
| Type | `uint8`, 0–255 grayscale (from DICOM: the luminance / Y channel, converted to 8 bit). Other types (16-bit, float) are rejected with `not_available`, never cast. |
| Size | **Original resolution, do not resize.** v0.2.1 cuts out and scales the ultrasound region itself. |
| Frames | Every decoded frame, in order. Do not subsample. |

**`fps`** (optional): one number, or one per sweep. Only used for the sweep-length warning.

`[frames, height, width, 3]` uint8 RGB arrays are also accepted and converted to grayscale, with a warning.

Sweeps are processed one at a time; only their embeddings are kept. To avoid holding a whole exam in memory, pass
them one by one: `fp.predict_stream((frames, fps) for each sweep in scanning order)`.

## Use from the command line

```bash
python predict_onnx.py --session-dir /data/session123 --output result.json   # 10 or 6 numbered .mp4 files, as v0.2
python predict_onnx.py --npz exam.npz --output result.json                  # arrays sweep_01 … sweep_NN (+ optional fps)
```

Optional, as in v0.2: `--onnx-providers`, `--batch-size`, `--timing/--no-timing`, `--patient-id`.

## Output

Identical to v0.2, except:
- `model_version` is `fetal_position_v0.2.1`;
- `input_check.warnings` is new.

```json
{
  "model_version": "fetal_position_v0.2.1",
  "prediction": {"cephalic_probability": 0.9265, "non_cephalic_probability": 0.0735, "predicted_label": "uncertain",
                 "decision_threshold": 0.018663621641138724, "non_cephalic_threshold": 0.5213708578332962,
                 "level": "check presentation"},
  "protocol": "10 sweeps (5x5)",
  "per_sweep_frame_counts": {"sweep_01": 198, "...": "..."},
  "input_check": {"frame_size": ["1080x1920"], "adapted": true, "note": "…not validated…",
                  "warnings": ["sweep_03: 4.1 s long (protocol: about 10 s)"]},
  "timing_seconds": {"model_load": 1.2, "mobilefetalclip_inference": 12.3, "feature_and_classify": 0.01, "total": 13.0}
}
```

| `predicted_label` | `level` | Meaning | Score (10 sweeps / 6 sweeps) |
|---|---|---|---|
| `non_cephalic` | non-cephalic | non-cephalic is likely | ≥ 0.521 / ≥ 0.386 |
| `uncertain` | check presentation | please check the presentation | 0.0187–0.521 / 0.196–0.386 |
| `cephalic` | cephalic | cephalic | < 0.0187 / < 0.196 |
| `not_available` | – | no prediction; see `reason` | – |

**`input_check.warnings`** never block a prediction. They flag the problems seen in the device test:
- a sweep shorter than 8 s (the protocol asks for about 10 s; needs `fps`);
- more than 30% black frames (probe lifted or no contact).

Frame size and orientation (portrait or landscape) depend on the recording device and are accepted as they are; they
are only reported in `input_check.frame_size`.

## Frame format: what is validated

The model was trained on AIMIX videos of **896 × 768**.
- **Input in that format** gives the validated result.
- **Any other size** (e.g. the Vscan Air app) is adapted exactly as in v0.2: the ultrasound fan is cut out, scaled and
  placed like in training. The result is flagged `adapted: true` with a note.

This adaptation **is not the exact AIMIX conversion**: that needs the AIMIX builder code. A reconstruction from raw and
processed pairs reached an embedding similarity of only about 0.90–0.91 (target ≥ 0.99). Treat adapted results with
caution.

## Validation of this release

- **Preprocessing without PyTorch:** pixel-identical to v0.2 (maximum difference 0), embedding cosine 1.0000 on 192
  frames from Rabai, Barcelona and Nairobi.
- **No PyTorch at runtime:** neither torch, open_clip nor mobile_fetal_clip is imported.
- **Test vectors:** all 4 match.
- **Same results as v0.2:** see `VALIDATION.md` (6 device-test exams + 6 AIMIX exams, both versions on the same input).

## Files

```
fetal_position.py        Python API (numpy arrays in, result dict out)
predict_onnx.py          CLI (mp4 folder or .npz -> the same API)
fetal_position_v2.py     scoring (numpy only), unchanged from v0.2
pipeline/preprocess.py   image preprocessing (numpy + Pillow), replaces the PyTorch transform
pipeline/encoder.py      image encoder call (onnxruntime)
pipeline/input_format.py grayscale, black frames, format adaptation, input checks
model/                   unchanged from v0.2 (encoder ONNX, weights, thresholds)
test_vectors/            4 reference exams for --check-test-vectors
```

## Changelog

- **v0.2.1 (2026-10-29):** no PyTorch; numpy-array input API; input warnings (sweep length, black frames);
  model, thresholds and output unchanged from v0.2.
