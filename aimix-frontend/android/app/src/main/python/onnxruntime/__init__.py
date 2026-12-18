"""Minimal `onnxruntime` Python API for the Android app, backed by Microsoft's onnxruntime-android (Java).

There is no onnxruntime wheel for Android in Chaquopy's package index, so this package takes its place: the
backend's `import onnxruntime as ort` code runs unchanged. Only the subset AIMIX uses is implemented:
  InferenceSession(path, sess_options=None, providers=None)  .run(output_names, feed)  .get_inputs()
  .get_outputs()  .get_providers()   get_available_providers()   SessionOptions   GraphOptimizationLevel
Tensors cross the Python <-> Java boundary as raw bytes (OrtBridge.java), never element by element.
"""
import os
from collections import namedtuple

import numpy as np
from java import jclass

__version__ = "1.32.0-android-shim"
_Bridge = jclass("com.aimix.app.OrtBridge")

# Only the CPU provider is offered (phase 1). The code asks for CUDA first and falls back to CPU, as on any
# machine without a GPU.
_PROVIDERS = ["CPUExecutionProvider"]
# Intra-op threads per session (Galaxy A21s / Exynos 850: 8 identical Cortex-A55 cores).
_THREADS = int(os.environ.get("AIMIX_ORT_THREADS", "4"))
# Per-model override by file name, e.g. "sv3_sweep_sv3.1.onnx=4,other.onnx=2" (a model whose memory peak grows with
# the thread count can be kept lower than the rest).
_THREADS_BY_MODEL = {k.strip(): int(v) for k, v in (item.split("=", 1) for item in
                     os.environ.get("AIMIX_ORT_THREADS_BY_MODEL", "").split(",") if "=" in item)}
# XNNPACK (optimized ARM kernels) for every session when AIMIX_ORT_XNNPACK=1, or for one session when its
# providers list names "XnnpackExecutionProvider".
_XNNPACK = os.environ.get("AIMIX_ORT_XNNPACK", "0") == "1"

_SUPPORTED = {"float32", "float64", "int64", "int32", "int8", "uint8", "bool"}

NodeArg = namedtuple("NodeArg", "name type shape")


def get_available_providers():
    return list(_PROVIDERS)


def get_device():
    return "CPU"


class GraphOptimizationLevel:
    ORT_DISABLE_ALL = 0
    ORT_ENABLE_BASIC = 1
    ORT_ENABLE_EXTENDED = 2
    ORT_ENABLE_ALL = 99


class SessionOptions:
    def __init__(self):
        self.graph_optimization_level = GraphOptimizationLevel.ORT_ENABLE_ALL
        self.intra_op_num_threads = 0
        self.inter_op_num_threads = 0
        self.log_severity_level = 2


def _parse(rows):
    out = []
    for row in rows:
        name, typ, dims = str(row).split("\t")
        shape = [] if not dims else [None if int(d) < 0 else int(d) for d in dims.split(",")]
        out.append(NodeArg(name, typ, shape))
    return out


class InferenceSession:
    def __init__(self, path_or_bytes, sess_options=None, providers=None, provider_options=None, **kwargs):
        if not isinstance(path_or_bytes, (str, os.PathLike)):
            raise TypeError("the Android onnxruntime shim only loads models from a file path")
        path = os.fspath(path_or_bytes)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        opts = sess_options or SessionOptions()
        threads = opts.intra_op_num_threads or _THREADS_BY_MODEL.get(os.path.basename(path)) or _THREADS
        full = opts.graph_optimization_level >= GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        names = [p[0] if isinstance(p, (tuple, list)) else p for p in (providers or [])]
        xnnpack = _XNNPACK or "XnnpackExecutionProvider" in names
        self._session = _Bridge.open(path, int(threads), bool(full), bool(xnnpack))
        self._inputs = _parse(_Bridge.describe(self._session, False))
        self._outputs = _parse(_Bridge.describe(self._session, True))
        self._path = path

    def get_inputs(self):
        return list(self._inputs)

    def get_outputs(self):
        return list(self._outputs)

    def get_providers(self):
        return list(_PROVIDERS)

    def get_modelmeta(self):
        return None

    def run(self, output_names, input_feed, run_options=None):
        # One input at a time: its bytes are copied into a native tensor and dropped right away, so a large input
        # (the GA/EFW sweep is 64 MB) is never held three times over (numpy + Python bytes + Java array).
        names, tensors = [], []
        try:
            for name, value in input_feed.items():
                arr = np.ascontiguousarray(value)
                dt = "bool" if arr.dtype == np.bool_ else arr.dtype.name
                if dt not in _SUPPORTED:
                    raise TypeError(f"input {name!r}: dtype {arr.dtype} not supported by the Android shim")
                if arr.dtype.byteorder == ">":
                    arr = arr.byteswap().newbyteorder()
                data = arr.tobytes()
                tensors.append(_Bridge.makeTensor(data, dt, [int(d) for d in arr.shape]))
                del data
                names.append(name)
            res = _Bridge.run(self._session, names, tensors,
                              None if output_names is None else [str(n) for n in output_names])
        finally:
            for t in tensors:
                t.close()
        out_data, out_dtypes, out_shapes = res[0], res[1], res[2]
        outputs = []
        for i in range(len(out_data)):
            dt = np.bool_ if str(out_dtypes[i]) == "bool" else np.dtype(str(out_dtypes[i]))
            shape = tuple(int(d) for d in out_shapes[i])
            outputs.append(np.frombuffer(bytes(out_data[i]), dtype=dt).reshape(shape).copy())
        return outputs

    def close(self):
        if getattr(self, "_session", None) is not None:
            self._session.close()
            self._session = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
