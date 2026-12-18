# GA + EFW + growth blind-sweep model with calibrated uncertainty: on-device test bundle (sv3.0)

This bundle replaces v2.0 (`ga_efw_sweep_head_v2.0`, MobileNetV3-Small). The model is new: MobileNetV3-Large, multitask (GA, EFW, growth), with stage-2 uncertainty heads. The interface and outputs differ from v2.0, so do not reuse the v2.0 runner.

Devices: **Samsung A21** (Android 12, 3 GB RAM) and **NVIDIA Jetson Nano** (8 GB).

## Contents

| File | What it is |
|---|---|
| `sv3_sweep_sv3.0.onnx` | The model, ONNX opset 18. **One call per sweep** (24 frames in, attention pooling inside the graph). |
| `sv3_heads_only_sv3.0.onnx` | Prediction heads only. Used **only** to time the MC-dropout comparison; not part of the product. |
| `sv3_normalization_stats.json` | Denormalisation constants, per-site interval multipliers, referral rules. Ship it with the model; never hard-code these values. |
| `parity_reference_io.npz` | One real sweep plus the exact expected outputs. **Run this first on every device and runtime.** |
| `ondevice_runner_sv3.py` | Reference host pipeline (numpy + onnxruntime): preprocessing, exam aggregation, intervals, flags. Port this logic to the app. |
| `bench_sv3.py` | The latency and memory benchmark used for the paper. |
| `export_manifest.json` | sha256 and size of every file. Verify after transfer. |

## Model contract

Inputs:
- `frames`: float32 `[1, 24, 3, 384, 576]`, values in [0, 1].
- `mask`: bool `[1, 24]`. True for real frames, False for zero padding when a sweep has fewer than 24 frames.

Outputs: nine float32 `[1]` values, in normalised space:

`z_ga, aleatoric_ga, within_ga, z_efw, aleatoric_efw, within_efw, growth_z, logvar_growth, ord_score`

## Preprocessing (must match training exactly)

See `preprocess_sweep(..., mode="as_trained")` in the runner. The steps:

1. **Frames:** take 24 frames evenly spaced in time. If the sweep has 24 frames or fewer, take all of them. Otherwise take indices `floor(i*T/24)` for i = 0..23.
2. **Letterbox:** fit the frame into 384×576 without cropping, and centre it on zero padding. Use `INTER_AREA` when shrinking.
3. **Scale to 0.60 mm per pixel:** resize the letterboxed frames by `(native_mm_per_px / letterbox_scale) / 0.60`, then centre-crop or zero-pad back to 384×576.
   - `native_mm_per_px` is the probe's pixel spacing for the frames **before** letterboxing; `letterbox_scale` is the factor used in step 2.
   - This reproduces training exactly. The training frames were all 768×896 and were brought to 0.60 mm/px.
   - The device's pixel spacing must be correct. A wrong spacing changes the apparent fetal size and biases GA.
4. **Channels:** divide by 255 and copy the grey image into 3 channels.

The parity file's `frames_uint8` is the output of steps 1–3 for one real sweep.

## Exam result (host arithmetic, `aggregate_exam`)

One exam is all sweeps of one visit (usually 6–10).

- **GA (days):** the mean of the sweep GAs. Each sweep GA is `z_ga * ga_std + ga_mean`.
- **EFW (g):** `exp(mean of the sweep log-EFW)`. Each sweep log-EFW is `z_efw * efw_logstd + efw_logmean`.
- **Uncertainty σ_T:**

  `σ_T² = mean(aleatoric) + mean(within) + variance of the sweep predictions`

  For GA, multiply `aleatoric` and `within` by `ga_std²` first. For EFW, multiply them by `efw_logstd² × EFW²` first. The variance term is 0 for a single sweep.
- **95% interval:** point ± multiplier × σ_T. Take the multiplier from `conformal_multiplier_95[site]`. Use `pooled` for any site other than Barcelona or Rabai.
- **SGA probability:** `sga_prob = Φ((−1.2816 − growth_z) / sqrt(exp(logvar_growth)))`, with both terms averaged over the exam's sweeps.
- **Flags:**
  - `flag_uncertain`: σ_T(GA) is above the site cutoff (`referral_rules.ga_sigma_cutoff_days`, the top 20% of development scans).
  - `flag_sga`: GA is at least 22 weeks and `sga_prob` is above the site threshold.
  - `flag_refer`: either of the above. No SGA threshold exists yet for new sites. LGA is not flagged; its detection was too weak.
- **GA confidence:** `ga_confidence` is `"low"` when `flag_uncertain` is set, otherwise `"high"`. It is based on GA only.
- **EDD:** pass the scan date and the runner returns `edd = scan date + (280 − GA) days` and `edd_range95`, which follows the 95% GA interval.
- These display rules are provisional; the parity check and benchmark do not depend on them.

## Step 1: verify correctness (before any benchmark)

```bash
python ondevice_runner_sv3.py --onnx sv3_sweep_sv3.0.onnx --stats sv3_normalization_stats.json --parity parity_reference_io.npz
```

The first line must read `PASS`. On the training host the error is 3.9e-6, against a tolerance of 1e-3.

If it says FAIL, stop. Report the error value and the runtime version; latency numbers from a wrong graph are worthless. Do the same check through every runtime you time: TensorRT, NNAPI and fp16 relax the tolerance, so report the error you see.

## Step 2: benchmark

```bash
python bench_sv3.py --onnx sv3_sweep_sv3.0.onnx --heads sv3_heads_only_sv3.0.onnx --threads 4 --label jetson_nano_8gb --out edge_bench_sv3.jsonl
# on the phone: --label samsung_a21_android12
```

- Use the CPU execution provider first, with 4 threads.
- **Jetson:** install the aarch64 onnxruntime wheel for your JetPack. A TensorRT fp16 run is optional; label it `jetson_nano_8gb_trt_fp16`.
- **Android:** use ONNX Runtime Mobile (AAR) on the CPU execution provider with 4 threads. NNAPI is optional; label it separately.
- On Android the Python script won't run as-is. Time the same three things in the app: the sweep graph, the heads graph, and peak memory.

**Memory warning.**
- One call processes all 24 frames at once and peaked at **1.56 GB** in a 3 GB container.
- **The 5-model ensemble comparison is killed for running out of memory at 3 GB.** That result is expected; please report it rather than work around it.
- If even one model doesn't fit on the A21, tell us. We can export a split graph (the encoder on chunks of frames, then pooling), which cuts peak memory.

## Reference proxy numbers (not device results)

These come from containers limited to 4 CPUs on an x86 server (`run_proxy.sh`). That limits cores and memory, not the processor type, so the real devices will be slower.

| Proxy | ms per sweep (median) | Peak memory, 1 model | Peak memory, 5 models |
|---|---|---|---|
| Samsung A21 (3 GB) | 340 | 1.56 GB | killed (out of memory) |
| Jetson Nano (8 GB) | 360 | — | 4.6 GB |

Heads-only pass: 0.7 ms.

## What to send back

- the `edge_bench_sv3.jsonl` lines, or the same numbers by hand;
- the Step 1 parity result for each device and runtime;
- the runtime name and version;
- any out-of-memory event.

Frame acquisition and conversion to grey are app code and are not timed here. Note any cost they add.
