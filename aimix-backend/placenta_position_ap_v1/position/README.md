# Placenta position A/P — integration draft

This module performs **patient-level** anterior/posterior classification. It does **not** diagnose low-lying placenta or previa.

## Inputs

`predict_patient(sweeps)` accepts a list of grayscale NumPy `uint8` arrays, each with shape `(T,H,W)`, in acquisition order. Uses up to the first **10 sweeps**, and the first **4 ranked selector candidates** per sweep. At least one sweep must be provided. Outputs include posterior/anterior probabilities and selected frame indices. The `0.5` threshold is the model's current default decision rule; not a calibrated clinical threshold.

## Dependencies

Python with `numpy`, `opencv-python`, `torch`, `torchvision`, `onnxruntime` (for existing Selector). The Selector's resize backend must be `torch`.

## Example

```python
from position_core import PlacentaPositionClassifier

# existing_selector is the previously initialized PlacentaFrameSelector
# with ONNX file matching the SHA256 recorded in the checkpoint.
classifier = PlacentaPositionClassifier(
    checkpoint_path="model/position_ap_deploy_v1.pt",
    selector=existing_selector,
)
result = classifier.predict_patient([sweep1, sweep2, sweep3])
print(result)
```

Selector config is read from checkpoint: `top_k=16`, `smooth_window=5`, `min_gap=3`, `resize_backend=torch`. The model uses letterbox 224×224, gray /255, ImageNet normalization internally, frame-then-sweep masked mean aggregation.

## Validation needed before release

- Run on a real Barcelona patient using the same MP4/OpenCV decode as training.
- Compare predicted probability against the corresponding validation-cache pipeline on the **same patient and sweep order**. Investigate any mismatch.
- Verify the installed Selector's ONNX SHA256 matches the checkpoint and test runtime on the target device.
- Do not share as a clinical diagnostic model without clinical validation.
