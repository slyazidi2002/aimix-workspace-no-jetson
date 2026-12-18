import numpy as np, onnxruntime as ort
d = np.load("parity_reference_io.npz")
sess = ort.InferenceSession("ga_efw_sweep_head_v2.0.onnx")
out = sess.run(None, {sess.get_inputs()[0].name: d["input"]})[0]
err = np.abs(out - d["expected_output"]).max()
print(f"max abs err = {err:.2e}  ({'PASS' if err < d['atol'] else 'FAIL'})")
