"""
src/deploy/export.py

Per `coding_requirements.md` §9: export the GA+EFW model (encoder + heads;
aggregation math is numpy on host) to TorchScript, ONNX (for Jetson/TensorRT),
and CoreML (for iPhone/Android via converters). Keep the exported forward free
of training-only deps.

WHAT gets exported, and why it's not the whole `JointModel`:
`JointModel.forward` does two things -- (1) run encoder+heads on each of the K
frames, (2) inverse-variance-pool the K per-frame (mu, var) pairs into one
sweep-level prediction. Only (1) is a neural network; (2) is a handful of
numpy-friendly arithmetic ops that the spec explicitly says stay "numpy on
host" (and that `inference/aggregate.py` already does at the sweep->subject
level). So this module exports a thin `PerFrameHead` wrapper -- encoder ->
shared_fc -> 4 heads, returning per-frame (mu_ga, logvar_ga, mu_efw,
logvar_efw) in NORMALIZED space -- and the on-device runner does the pooling +
denormalization in plain array math. This keeps the exported graph:
    - free of the masking / control-flow / dict-return that trip up ONNX,
    - free of the Kendall task-weight params (training-only).

`aggregation ∈ {inverse_variance, waa}` need two DIFFERENT exported graphs,
not one: WAA pools *features* before the heads (the attention softmax needs
all K frames in one forward call), so it cannot reuse `PerFrameHead`'s
per-frame-then-host-pool split. `PerFrameHead` handles the inverse-variance
path only, and raises a clear error if handed a WAA model rather than
silently exporting a wrong graph; `WAASweepHead` (below) handles the WAA path
-- its exported graph takes a whole sweep's K frames at once and returns the
already-pooled sweep-level prediction, so the on-device runner does
denormalization only for that path, no host-side pooling. `export_model`
picks whichever wrapper matches the model's `aggregation_cfg`, and records
which one it used as `graph_type` in the companion stats JSON.

Denormalization stats (ga_mean/std, efw_mean/std) are NOT baked into the
exported graph -- they're written to a small companion JSON so the on-device
runner denormalizes in host arithmetic. This keeps the exported net a pure
frames->normalized-prediction function (portable, stats-agnostic) and means
re-training with new normalization stats doesn't require re-exporting a graph
just to change four scalars.

coremltools / onnx are imported LAZILY inside each exporter (per §1: they live
in deploy/ only), so importing this module -- and running its TorchScript path
-- works even in an environment where those two aren't installed.

Run the synthetic smoke test:  ``python -m src.deploy.export``
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Dict, Optional

import torch
import torch.nn as nn

from src.models.aggregation import AggregationConfig
from src.models.joint_model import JointModel, TargetStats


class PerFrameHead(nn.Module):
    """The on-device network: [B, 3, H, W] frames -> per-frame normalized
    (mu_ga, logvar_ga, mu_efw, logvar_efw), stacked as [B, 4]. No pooling, no
    denormalization, no task weights, no dict return, no masking -- a clean
    static graph for TorchScript/ONNX/CoreML. Reuses the trained model's OWN
    encoder/shared_fc/head submodules by reference (not copies), so an exported
    graph reflects exactly the trained weights."""

    def __init__(self, model: JointModel):
        super().__init__()
        if model.aggregation_cfg.use_waa:
            raise NotImplementedError(
                "PerFrameHead exports the inverse-variance path (per-frame heads). "
                "A WAA model pools features before the heads, so its exportable graph differs -- "
                "handle WAA export separately rather than exporting a wrong graph."
            )
        self.encoder = model.encoder
        self.shared_fc = model.shared_fc
        self.mu_ga_head = model.mu_ga_head
        self.logvar_ga_head = model.logvar_ga_head
        self.mu_efw_head = model.mu_efw_head
        self.logvar_efw_head = model.logvar_efw_head

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """frames [B, 3, H, W] -> [B, 4] = (mu_ga_norm, logvar_ga_norm,
        mu_efw_norm, logvar_efw_norm) per frame."""
        h = self.shared_fc(self.encoder(frames))
        return torch.cat([
            self.mu_ga_head(h), self.logvar_ga_head(h),
            self.mu_efw_head(h), self.logvar_efw_head(h),
        ], dim=-1)


class WAASweepHead(nn.Module):
    """The on-device network for a WAA-aggregation model: one sweep's K
    frames -> ONE pooled (mu_ga, logvar_ga, mu_efw, logvar_efw), normalized
    space. Mirrors `JointModel.forward`'s `waa` branch exactly (encoder ->
    per-frame features -> WAA attention-pool -> heads directly, no trunk),
    reusing the trained model's own submodules by reference -- same rationale
    as `PerFrameHead` above.

    Input convention is deliberately [B, K, 3, H, W] (matching JointModel's
    own forward signature), NOT PerFrameHead's [K, 3, H, W] -- WAA's attention
    pooling needs every one of a sweep's K frames in the SAME forward call
    (softmax over K), so unlike the inverse-variance path there is no way to
    run frames independently and combine afterward on the host. This is why
    it needs its own exported graph rather than reusing PerFrameHead: the
    output is already the fully-pooled sweep-level prediction, so the
    on-device runner does denormalization only, no host-side pooling.

    No masking support: the K representative frames are always fully
    populated in production today (measured k_effective == 16 for all 1314
    cached videos -- see results/selection_cache), so a masked variant isn't
    needed for the current deployment target.
    """

    def __init__(self, model: JointModel):
        super().__init__()
        if not model.aggregation_cfg.use_waa:
            raise ValueError(
                "WAASweepHead is for a WAA-aggregation model (aggregation_cfg.use_waa=True); "
                "use PerFrameHead for the inverse-variance path instead."
            )
        self.encoder = model.encoder
        self.waa = model.waa
        self.mu_ga_head = model.mu_ga_head
        self.logvar_ga_head = model.logvar_ga_head
        self.mu_efw_head = model.mu_efw_head
        self.logvar_efw_head = model.logvar_efw_head

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """frames [B, K, 3, H, W] -> [B, 4] = (mu_ga_norm, logvar_ga_norm,
        mu_efw_norm, logvar_efw_norm), one row per SWEEP -- already pooled
        across the K frames, nothing left for the host to combine."""
        B, K = frames.shape[0], frames.shape[1]
        feats = self.encoder(frames.reshape(B * K, *frames.shape[2:]))
        feats = feats.reshape(B, K, -1)
        pooled, _attn_weights = self.waa(feats)
        return torch.cat([
            self.mu_ga_head(pooled), self.logvar_ga_head(pooled),
            self.mu_efw_head(pooled), self.logvar_efw_head(pooled),
        ], dim=-1)


@dataclass
class ExportConfig:
    output_dir: str
    example_h: int = 256           # example canvas for tracing; the conv encoder is size-agnostic at run time
    example_w: int = 192
    k: int = 16                     # K frames per sweep -- only shapes the WAA (sweep_pooled) example input
    opset: int = 18                 # ONNX opset (Jetson/TensorRT-friendly; 18 matches current torch exporter)
    formats: tuple = ("torchscript", "onnx", "coreml", "tflite")
    # Identify WHICH model this is and which revision, in every artifact's
    # filename AND inside normalization_stats.json's content -- so a device
    # with multiple on-device models (e.g. a separate fetal-presentation
    # classifier) never has an ambiguous "sweep_head.onnx" sitting next to
    # some other model's export, and re-sends after a data/K change are
    # unambiguous about which run produced which file even if copied out of
    # its directory. `version` is a free-form label ("v1", "v1.1", "v2", or
    # a date/commit if preferred) -- bump it any time you send a new export.
    model_name: str = "ga_efw"
    version: str = "v1"

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)


def _normalization_stats(model: JointModel, cfg: "ExportConfig") -> Dict[str, object]:
    """The four denormalization scalars, pulled from the model's registered
    buffers, plus `graph_type`, `model_name`, and `version` -- written
    alongside every export so the host runner knows how to interpret the
    exported graph's output, and so the file self-identifies which model and
    revision it is even if renamed or copied out of its export directory.

    `graph_type`:
        "per_frame"    -- inverse-variance path (`PerFrameHead`): output is
                          [K, 4], one row per frame; host must
                          inverse-variance-pool across the K rows.
        "sweep_pooled" -- WAA path (`WAASweepHead`): output is [1, 4],
                          already pooled across the K frames; host only
                          denormalizes.
    """
    return {
        "model_name": cfg.model_name, "version": cfg.version,
        "ga_mean": float(model.ga_mean), "ga_std": float(model.ga_std),
        "efw_mean": float(model.efw_mean), "efw_std": float(model.efw_std),
        "graph_type": "sweep_pooled" if model.aggregation_cfg.use_waa else "per_frame",
    }


def export_model(model: JointModel, cfg: ExportConfig) -> Dict[str, str]:
    """Export `model`'s per-frame network to each requested format. Returns
    {format: path} for everything that succeeded. Formats whose converter
    isn't installed are SKIPPED with a printed note (not a hard failure) --
    TorchScript always works (torch is a core dep); ONNX/CoreML depend on
    optional converters that live only in the deploy environment."""
    model = model.eval()
    is_waa = model.aggregation_cfg.use_waa
    graph_kind = "sweep_head" if is_waa else "perframe_head"
    # e.g. "ga_efw_sweep_head_v1" -- model + what it does + revision, all in
    # one glance, so it's unambiguous next to a differently-named model's
    # files (e.g. a fetal-presentation classifier) on the same device.
    base_name = f"{cfg.model_name}_{graph_kind}_{cfg.version}"
    if is_waa:
        net = WAASweepHead(model).eval()
        example = torch.rand(1, cfg.k, 3, cfg.example_h, cfg.example_w)
        frames_dynamic_axes = {0: "batch", 1: "k_frames", 3: "height", 4: "width"}
    else:
        net = PerFrameHead(model).eval()
        example = torch.rand(1, 3, cfg.example_h, cfg.example_w)
        frames_dynamic_axes = {0: "batch", 2: "height", 3: "width"}

    # companion stats JSON, always written
    stats_path = os.path.join(cfg.output_dir, f"{base_name}_normalization_stats.json")
    with open(stats_path, "w") as f:
        json.dump(_normalization_stats(model, cfg), f, indent=2)

    written: Dict[str, str] = {"normalization_stats": stats_path}

    formats = cfg.formats
    if is_waa and "tflite" in formats:
        # WAA needs every one of a sweep's K frames in ONE forward call (the
        # attention softmax is over K); the Android on-device runner's TFLite
        # backend only supports the per-frame-loop convention (see
        # ondevice_runner.py::TFLiteRuntime), so a WAA .tflite would be an
        # artifact that fails the moment it's actually run. Skip it here
        # (like an absent converter) rather than ship something that breaks
        # on-device.
        print("  [tflite] SKIPPED (WAA sweep-pooled export needs all K frames in one call; "
              "the Android TFLite runner only supports per-frame inference -- use "
              "onnx/torchscript/coreml for a WAA-exported model instead)")
        formats = tuple(f for f in formats if f != "tflite")

    if "torchscript" in formats:
        with torch.no_grad():
            ts = torch.jit.trace(net, example)
        ts_path = os.path.join(cfg.output_dir, f"{base_name}.ts")
        ts.save(ts_path)
        written["torchscript"] = ts_path
        print(f"  [torchscript] traced + saved -> {ts_path}")

    if "onnx" in formats:
        try:
            onnx_path = os.path.join(cfg.output_dir, f"{base_name}.onnx")
            torch.onnx.export(
                net, example, onnx_path,
                input_names=["frames"], output_names=["prediction"],
                dynamic_axes={"frames": frames_dynamic_axes,
                              "prediction": {0: "batch"}},
                opset_version=cfg.opset,
            )
            written["onnx"] = onnx_path
            print(f"  [onnx] exported (opset {cfg.opset}) -> {onnx_path}")
        except Exception as e:   # noqa: BLE001 -- report and skip, don't abort the whole export
            print(f"  [onnx] SKIPPED ({type(e).__name__}: {e})")

    if "coreml" in formats:
        try:
            import coremltools as ct   # lazy, deploy-only
            with torch.no_grad():
                ts_for_ct = torch.jit.trace(net, example)
            if is_waa:
                ct_shape = (1, cfg.k, 3, ct.RangeDim(64, 2048), ct.RangeDim(64, 2048))
            else:
                ct_shape = (1, 3, ct.RangeDim(64, 2048), ct.RangeDim(64, 2048))
            mlmodel = ct.convert(
                ts_for_ct,
                inputs=[ct.TensorType(name="frames", shape=ct_shape)],
            )
            coreml_path = os.path.join(cfg.output_dir, f"{base_name}.mlpackage")
            mlmodel.save(coreml_path)
            written["coreml"] = coreml_path
            print(f"  [coreml] converted -> {coreml_path}")
        except ImportError:
            print("  [coreml] SKIPPED (coremltools not installed -- expected outside a macOS deploy env)")
        except Exception as e:   # noqa: BLE001
            print(f"  [coreml] SKIPPED ({type(e).__name__}: {e})")

    if "tflite" in formats:
        # Android target for the PER_FRAME (inverse-variance) path only --
        # WAA's Android path is ONNX Runtime Mobile instead (see the skip
        # message above), since a 5D sweep_pooled tensor through onnx2tf's
        # conversion chain is untested and native TFLite's per-frame loop
        # can't run WAA's attention pooling anyway.
        # Route: torch -> ONNX -> TF (onnx2tf / onnx-tf) -> TFLite. This is
        # the cleanest native-Android path (NNAPI/GPU delegate support) for a
        # per_frame model. Skips cleanly (no fabrication) if the converter
        # chain isn't installed.
        try:
            import onnx  # noqa: F401
            from onnx2tf import convert as onnx2tf_convert   # lazy, deploy-only

            onnx_path = written.get("onnx")
            if onnx_path is None:   # tflite needs the onnx intermediate; make one if the caller didn't ask for onnx
                onnx_path = os.path.join(cfg.output_dir, f"_{base_name}_for_tflite.onnx")
                torch.onnx.export(net, example, onnx_path, input_names=["frames"],
                                  output_names=["prediction"], opset_version=cfg.opset)
            # onnx2tf writes .tflite files (float32 + float16 variants) directly into the output folder.
            tf_dir = os.path.join(cfg.output_dir, "_tflite_build")
            onnx2tf_convert(input_onnx_file_path=onnx_path, output_folder_path=tf_dir, non_verbose=True)
            # prefer the full-precision variant as the primary Android artifact; float16 is a smaller option
            src_tflite = None
            for candidate in os.listdir(tf_dir):
                if candidate.endswith("_float32.tflite"):
                    src_tflite = os.path.join(tf_dir, candidate)
                    break
            if src_tflite is None:   # fall back to any .tflite onnx2tf produced
                tflites = [c for c in os.listdir(tf_dir) if c.endswith(".tflite")]
                src_tflite = os.path.join(tf_dir, tflites[0]) if tflites else None
            if src_tflite is None:
                raise RuntimeError("onnx2tf ran but produced no .tflite file")
            tflite_path = os.path.join(cfg.output_dir, f"{base_name}.tflite")
            import shutil as _sh
            _sh.copy(src_tflite, tflite_path)
            written["tflite"] = tflite_path
            print(f"  [tflite] converted (Android) -> {tflite_path}")
        except ImportError:
            print("  [tflite] SKIPPED (onnx2tf / tensorflow not installed -- install in the Android deploy env)")
        except Exception as e:   # noqa: BLE001
            print(f"  [tflite] SKIPPED ({type(e).__name__}: {e})")

    return written


def verify_torchscript_matches(
    model: JointModel, ts_path: str, n_frames: int = 5, atol: float = 1e-4, k: int = 16
) -> bool:
    """Load the exported TorchScript and confirm its output matches the live
    model's own export-path submodules on random input -- an actual numerical
    equivalence check, so a silently-wrong export is caught here rather than
    on-device. Branches on aggregation method since the two paths have
    different input/output shapes (per-frame [K,3,H,W]->[K,4] vs sweep-pooled
    [1,K,3,H,W]->[1,4])."""
    ts = torch.jit.load(ts_path).eval()
    if model.aggregation_cfg.use_waa:
        net = WAASweepHead(model).eval()
        x = torch.rand(1, k, 3, 128, 96)
    else:
        net = PerFrameHead(model).eval()
        x = torch.rand(n_frames, 3, 128, 96)
    with torch.no_grad():
        ref = net(x)
        got = ts(x)
    return bool(torch.allclose(ref, got, atol=atol))


# --------------------------------------------------------------------------- #
# Export manifest: sha256 + size for every artifact in an export directory      #
# --------------------------------------------------------------------------- #
def write_export_manifest(export_dir: str, out_path: Optional[str] = None) -> Dict:
    """Hash + size every file directly under `export_dir` (the model export
    from `export_model` AND the operator bundle from
    `deploy/operator_pipeline.py::export_operator_bundle` land in the SAME
    directory in `run_final_deployment.sh` -- see Stage E/E2) into one
    `export_manifest.json`. The deployment engineer's single source of truth
    for "did every file arrive intact" (compare sha256 after transfer) and
    "what exactly is in this bundle" (one file to read, not a directory
    listing) -- see docs/deployment_integration_guide.md.

    Deliberately NOT recursive (only direct children of `export_dir`) --
    `export_operator_bundle` and `export_model` both write flat into their
    output dir, and staying flat keeps this a plain manifest, not a full
    directory-tree walker nobody asked for.
    """
    out_path = out_path or os.path.join(export_dir, "export_manifest.json")
    files = {}
    for name in sorted(os.listdir(export_dir)):
        path = os.path.join(export_dir, name)
        if not os.path.isfile(path) or name == "export_manifest.json":
            continue
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        files[name] = {"sha256": digest, "size_bytes": os.path.getsize(path)}

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "export_dir": os.path.abspath(export_dir),
        "n_files": len(files),
        "files": files,
    }
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


# --------------------------------------------------------------------------- #
# Synthetic-data smoke test                                                     #
# --------------------------------------------------------------------------- #
def _smoke_test() -> None:
    import shutil
    import tempfile

    from src.models.encoders import build_encoder

    tmp = tempfile.mkdtemp(prefix="export_smoke_")
    stats = TargetStats(ga_mean=196.0, ga_std=28.0, efw_mean=1800.0, efw_std=700.0)
    enc = build_encoder("mobilenetv3-small", pretrained=False)
    model = JointModel(enc, stats, AggregationConfig(method="inverse_variance"))

    # --- 1. PerFrameHead produces [B, 4], finite, and reuses the model's own weights ---
    net = PerFrameHead(model).eval()
    x = torch.rand(3, 3, 128, 96)
    with torch.no_grad():
        out = net(x)
    assert out.shape == (3, 4) and torch.isfinite(out).all()
    print(f"[1/9] PerFrameHead OK: [B,3,H,W]->[B,4] per-frame (mu_ga,logvar_ga,mu_efw,logvar_efw), shape={tuple(out.shape)}")

    # --- 2. export writes TorchScript + stats JSON; ONNX attempted; CoreML gracefully skipped;
    #        filenames and stats content both carry model_name/version for on-device disambiguation ---
    cfg = ExportConfig(output_dir=tmp, formats=("torchscript", "onnx", "coreml", "tflite"),
                       model_name="ga_efw", version="v1")
    written = export_model(model, cfg)
    assert "torchscript" in written and os.path.exists(written["torchscript"])
    assert "normalization_stats" in written and os.path.exists(written["normalization_stats"])
    assert os.path.basename(written["torchscript"]) == "ga_efw_perframe_head_v1.ts"
    assert os.path.basename(written["normalization_stats"]) == "ga_efw_perframe_head_v1_normalization_stats.json"
    # tflite (Android) either exports or skips cleanly -- never fabricates. Not asserting presence
    # since the converter chain isn't installed in this env; asserting it didn't crash the export.
    with open(written["normalization_stats"]) as f:
        loaded_stats = json.load(f)
    assert loaded_stats["ga_mean"] == 196.0 and loaded_stats["efw_std"] == 700.0
    assert loaded_stats["model_name"] == "ga_efw" and loaded_stats["version"] == "v1"
    print(f"[2/9] export_model OK: wrote {sorted(written)}; filenames carry model_name/version "
          f"({os.path.basename(written['torchscript'])}); stats JSON round-trips and self-identifies "
          f"(ga_mean={loaded_stats['ga_mean']}, efw_std={loaded_stats['efw_std']}); tflite/coreml skip cleanly if absent")

    # --- 3. exported TorchScript is numerically equivalent to the live per-frame net ---
    assert verify_torchscript_matches(model, written["torchscript"]), \
        "exported TorchScript must match the live model's per-frame output"
    print("[3/9] TorchScript numerical-equivalence OK: exported graph matches live model on random input")

    # --- 4. size-agnostic: the traced net runs at a DIFFERENT canvas size than it was traced at ---
    ts = torch.jit.load(written["torchscript"]).eval()
    with torch.no_grad():
        out_other_size = ts(torch.rand(2, 3, 256, 320))   # traced at 256x192, run at 256x320
    assert out_other_size.shape == (2, 4) and torch.isfinite(out_other_size).all()
    print(f"[4/9] size-agnostic export OK: traced at 256x192, runs at 256x320 -> shape {tuple(out_other_size.shape)}")

    # --- 5. PerFrameHead still correctly refuses a WAA model (wrong graph for that path) ---
    waa_model = JointModel(build_encoder("mobilenetv3-small", pretrained=False), stats, AggregationConfig(method="waa"))
    try:
        PerFrameHead(waa_model)
        raise AssertionError("expected NotImplementedError for a WAA model")
    except NotImplementedError as e:
        print(f"[5/9] PerFrameHead WAA guard OK: still refuses rather than exporting a wrong graph ({str(e)[:60]}...)")

    # --- 6. WAASweepHead: real correctness check against the live model's own waa forward path ---
    waa_model.eval()
    K = 16
    x_sweep = torch.rand(2, K, 3, 128, 96)   # 2 sweeps, batched
    with torch.no_grad():
        live_out = waa_model(x_sweep)
        sweep_net = WAASweepHead(waa_model).eval()
        exported_out = sweep_net(x_sweep)
    expected = torch.stack([live_out["mu_ga_norm"], live_out["logvar_ga_norm"],
                            live_out["mu_efw_norm"], live_out["logvar_efw_norm"]], dim=-1)
    assert torch.allclose(exported_out, expected, atol=1e-5), \
        "WAASweepHead must match JointModel's own waa-branch output exactly"
    print(f"[6/9] WAASweepHead OK: matches JointModel's live waa-branch output exactly, "
          f"shape={tuple(exported_out.shape)}")

    # --- 7. export_model on a WAA model: torchscript/onnx/coreml attempted, tflite explicitly
    #        skipped (not silently produced-then-broken), stats record graph_type ---
    waa_cfg = ExportConfig(output_dir=tmp, formats=("torchscript", "onnx", "coreml", "tflite"), k=K,
                          model_name="ga_efw", version="v1.1")
    waa_written = export_model(waa_model, waa_cfg)
    assert "torchscript" in waa_written and os.path.exists(waa_written["torchscript"])
    assert "tflite" not in waa_written, \
        "WAA export must not silently produce a .tflite the device runner can't actually run"
    assert os.path.basename(waa_written["torchscript"]) == "ga_efw_sweep_head_v1.1.ts"
    with open(waa_written["normalization_stats"]) as f:
        waa_stats = json.load(f)
    assert waa_stats["graph_type"] == "sweep_pooled"
    assert waa_stats["model_name"] == "ga_efw" and waa_stats["version"] == "v1.1"
    print(f"[7/9] WAA export_model OK: wrote {sorted(waa_written)} ({os.path.basename(waa_written['torchscript'])}); "
          f"tflite explicitly skipped; normalization_stats records graph_type='sweep_pooled', version='v1.1'")

    # --- 8. exported WAA TorchScript is numerically equivalent to the live sweep-pooled net ---
    assert verify_torchscript_matches(waa_model, waa_written["torchscript"], k=K), \
        "exported WAA TorchScript must match the live sweep-pooled model"
    print("[8/9] WAA TorchScript numerical-equivalence OK")

    # --- 9. write_export_manifest: hashes every real file in the export dir, sha256
    #        round-trips against a fresh hash of the same file, manifest excludes itself ---
    manifest = write_export_manifest(tmp)
    assert manifest["n_files"] == len(manifest["files"])
    assert "export_manifest.json" not in manifest["files"], "the manifest must not list itself"
    sample_name = os.path.basename(written["torchscript"])
    assert sample_name in manifest["files"]
    real_hash = hashlib.sha256(open(written["torchscript"], "rb").read()).hexdigest()
    assert manifest["files"][sample_name]["sha256"] == real_hash
    assert manifest["files"][sample_name]["size_bytes"] == os.path.getsize(written["torchscript"])
    assert os.path.exists(os.path.join(tmp, "export_manifest.json"))
    print(f"[9/9] write_export_manifest OK: {manifest['n_files']} files hashed, "
          f"sha256 for {sample_name} matches a fresh independent hash exactly")

    shutil.rmtree(tmp, ignore_errors=True)
    print("\n[smoke] export.py OK")


# --------------------------------------------------------------------------- #
# CLI: export a REAL trained checkpoint (vs. the smoke test's dummy model)      #
# --------------------------------------------------------------------------- #
def _cli() -> None:
    import argparse

    from src.models.joint_model import load_joint_checkpoint

    ap = argparse.ArgumentParser(description="Export a trained JointModel checkpoint for on-device deployment")
    ap.add_argument("--checkpoint", required=True, help="path to a trainer.py-produced .pt checkpoint")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cpu",
                    help="where the checkpoint loads before tracing (export itself is device-independent)")
    ap.add_argument("--example-h", type=int, default=256)
    ap.add_argument("--example-w", type=int, default=192)
    ap.add_argument("--k", type=int, default=16, help="K frames per sweep (only shapes the WAA sweep_pooled path)")
    ap.add_argument("--formats", nargs="+", default=["torchscript", "onnx", "coreml", "tflite"])
    ap.add_argument("--model-name", default="ga_efw",
                    help="prefix baked into every artifact filename and into normalization_stats.json "
                         "(disambiguates this model from others that might sit on the same device)")
    ap.add_argument("--version", default="v1",
                    help="revision label baked into every artifact filename and stats JSON content "
                         "(e.g. v1, v1.1, v2) -- bump this for every export you send after retraining "
                         "on more data / a different K / a different architecture")
    args = ap.parse_args()

    device = torch.device(args.device)
    model, _target_stats = load_joint_checkpoint(args.checkpoint, device)
    cfg = ExportConfig(output_dir=args.out_dir, example_h=args.example_h, example_w=args.example_w,
                      k=args.k, formats=tuple(args.formats),
                      model_name=args.model_name, version=args.version)
    written = export_model(model, cfg)
    print(f"[export] wrote: {written}")

    if "torchscript" in written:
        ok = verify_torchscript_matches(model, written["torchscript"], k=args.k)
        print(f"[export] TorchScript numerical-equivalence check: {'PASS' if ok else 'FAIL'}")
        if not ok:
            raise SystemExit("TorchScript export does not match the live model -- do not ship this artifact")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        _cli()
    else:
        _smoke_test()
