# export_position_onnx.py
import json, numpy as np, torch
from position_model import PositionMobileNetV3

ckpt = torch.load("model/position_ap_deploy_v1.pt", map_location="cpu", weights_only=True)
cfg = ckpt["model_config"]
model = PositionMobileNetV3(pretrained=False, dropout=float(cfg["dropout"]),
                            frame_chunk_size=int(cfg["frame_chunk_size"]))
model.load_state_dict(ckpt["model_state_dict"], strict=True)
model.eval()

class FrameEncoder(torch.nn.Module):          # [N,1,224,224] in 0-1  ->  [N,576]
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, images):
        return self.m._extract_frame_features(images)

enc = FrameEncoder(model).eval()
dummy = torch.rand(4, 1, *cfg["image_size"])
torch.onnx.export(enc, (dummy,), "position_ap_encoder_v1.onnx",
                  input_names=["images"], output_names=["features"],
                  dynamic_axes={"images": {0: "n"}, "features": {0: "n"}},
                  opset_version=17, dynamo=False)

ln, lin = model.classifier[0], model.classifier[2]       # LayerNorm, (Dropout), Linear
np.savez("position_ap_head_v1.npz",
         ln_weight=ln.weight.detach().numpy(), ln_bias=ln.bias.detach().numpy(), ln_eps=np.float64(ln.eps),
         fc_weight=lin.weight.detach().numpy()[0], fc_bias=np.float64(lin.bias.item()))
json.dump({"model_config": cfg, "selector_config": ckpt["selector_config"],
           "class_mapping": ckpt["class_mapping"]}, open("position_ap_config_v1.json", "w"), indent=2)

# check the ONNX file gives the same features as torch
import onnxruntime as ort
x = torch.rand(8, 1, *cfg["image_size"])
ref = enc(x).detach().numpy()
out = ort.InferenceSession("position_ap_encoder_v1.onnx", providers=["CPUExecutionProvider"]).run(None, {"images": x.numpy()})[0]
print("max |diff| features:", np.abs(ref - out).max())   # expect around 1e-5
