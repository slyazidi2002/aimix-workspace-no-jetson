#!/usr/bin/env python3
"""ONE-TIME export of the placenta A/P checkpoint to torch-free files. Needs torch + torchvision;
run it on a development machine, never on the Jetson.

    python3 export_position_onnx.py --checkpoint position_ap_deploy_v1.pt --out ..

Writes into --out:
    position_ap_encoder_v1.onnx   per-frame encoder: [N,1,224,224] float 0-1 -> [N,576]
                                  (gray->3 channels, ImageNet normalization, MobileNetV3-Small features, avg pool)
    position_ap_head_v1.npz       LayerNorm(576) + Linear(576->1) weights, applied in NumPy
    position_ap_config_v1.json    model + selector settings copied from the checkpoint

Then it checks that the ONNX encoder and the NumPy head reproduce the torch model.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from position_model import PositionMobileNetV3


class FrameEncoder(torch.nn.Module):
    """The part of PositionMobileNetV3 that runs per frame. The rest (masked means + head) is tiny."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        return self.model._extract_frame_features(images)


def numpy_head(features_per_sweep, head):
    """Same maths as PositionMobileNetV3.forward after the encoder (eval mode: dropout off)."""
    patient = np.mean([f.mean(axis=0) for f in features_per_sweep], axis=0).astype(np.float64)
    z = (patient - patient.mean()) / np.sqrt(patient.var() + head["ln_eps"]) * head["ln_weight"] + head["ln_bias"]
    return float(z @ head["fc_weight"] + head["fc_bias"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="position_ap_deploy_v1.pt")
    ap.add_argument("--out", default="..")
    args = ap.parse_args()
    out = Path(args.out)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = ckpt["model_config"]
    model = PositionMobileNetV3(pretrained=False, dropout=float(cfg["dropout"]),
                                frame_chunk_size=int(cfg["frame_chunk_size"]))
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    H, W = (int(v) for v in cfg["image_size"])

    # 1. Encoder -> ONNX (dynamic number of frames)
    encoder = FrameEncoder(model).eval()
    onnx_path = out / "position_ap_encoder_v1.onnx"
    torch.onnx.export(encoder, (torch.rand(4, 1, H, W),), str(onnx_path),
                      input_names=["images"], output_names=["features"],
                      dynamic_axes={"images": {0: "n"}, "features": {0: "n"}},
                      opset_version=17, dynamo=False)

    # 2. Head -> NumPy weights
    ln, fc = model.classifier[0], model.classifier[2]
    assert isinstance(ln, torch.nn.LayerNorm) and isinstance(fc, torch.nn.Linear)
    head = dict(ln_weight=ln.weight.detach().double().numpy(), ln_bias=ln.bias.detach().double().numpy(),
                ln_eps=np.float64(ln.eps), fc_weight=fc.weight.detach().double().numpy()[0],
                fc_bias=np.float64(fc.bias.item()))
    np.savez(out / "position_ap_head_v1.npz", **head)

    # 3. Config. The selector was trained with the torch resize; the torch-free selector uses Pillow's
    #    float resize, which matches it to ~1e-5 (see compare_resize.py), so it is recorded here.
    selector_cfg = dict(ckpt["selector_config"])
    selector_cfg["training_resize_backend"] = selector_cfg.pop("resize_backend")
    selector_cfg["resize_backend"] = "pil"
    conf = {
        "model_config": cfg,
        "selector_config": selector_cfg,
        "class_mapping": {str(k): v for k, v in ckpt["class_mapping"].items()},
        "decision_threshold": 0.5,
        "source_checkpoint": Path(args.checkpoint).name,
        "source_checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
        "source_epoch": ckpt.get("source_epoch"),
        "encoder_onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
    }
    (out / "position_ap_config_v1.json").write_text(json.dumps(conf, indent=2))

    # 4. Checks against torch
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    torch.manual_seed(0)
    x = torch.rand(12, 1, H, W)
    with torch.inference_mode():
        ref = encoder(x).numpy()
    got = sess.run(None, {"images": x.numpy()})[0]
    print(f"encoder  max |diff| = {np.abs(ref - got).max():.2e}  (features in [{ref.min():.2f}, {ref.max():.2f}])")

    worst = 0.0
    for trial in range(5):                    # full model, uneven frames per sweep, padded like position_core
        n_sweeps = 1 + trial * 2
        counts = [1 + (s * 3 + trial) % int(cfg["frames_per_sweep"]) for s in range(n_sweeps)]
        F = int(cfg["frames_per_sweep"])
        images = torch.zeros(1, n_sweeps, F, 1, H, W)
        fmask = torch.zeros(1, n_sweeps, F, dtype=torch.bool)
        per_sweep = []
        for s, c in enumerate(counts):
            imgs = torch.rand(c, 1, H, W)
            images[0, s, :c] = imgs
            fmask[0, s, :c] = True
            per_sweep.append(sess.run(None, {"images": imgs.numpy()})[0])
        with torch.inference_mode():
            p_torch = torch.sigmoid(model(images, fmask, torch.ones(1, n_sweeps, dtype=torch.bool)))[0].item()
        p_np = 1 / (1 + np.exp(-numpy_head(per_sweep, head)))
        worst = max(worst, abs(p_torch - p_np))
        print(f"patient  sweeps={n_sweeps:<2} frames={counts}  torch={p_torch:.6f}  onnx+numpy={p_np:.6f}")
    print(f"max |posterior difference| = {worst:.2e}")


if __name__ == "__main__":
    main()
