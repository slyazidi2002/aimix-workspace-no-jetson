# GA + EFW + growth blind-sweep model with calibrated uncertainty: on-device test bundle (sv3.1)

## What changed in sv3.1 (revised 2026-11-09)

- **Referral uses the GA uncertainty only.** `flag_refer` now equals `flag_uncertain`, and SGA never triggers a referral. In sv3.0, `flag_refer` was set by either flag.
- **Growth (SGA) part retrained.** The SGA labels now use the INTERGROWTH-21st standard for Hadlock's fetal-weight estimate (Stirnemann 2020), from 18 weeks. Only the growth layers were retrained. **GA, EFW and their uncertainties are identical to sv3.0**, and the model structure is the same, so your timings carry over. Your end-to-end GA and EFW results do not carry over, because they used the wrong pixel size; please re-run them (Step 3).
- **SGA rule.** The SGA flag needs a predicted GA of at least **126 days (18+0 weeks)**, the `sga_gate_min_pred_ga_days` field, and new site thresholds. The runner reads both from `sv3_normalization_stats.json`; nothing is hard-coded.
- **SGA is research-only.** On our test data the SGA output detected few SGA fetuses (AUROC 0.66–0.76). `flag_sga` is still computed so that it can be logged for research. Show it, if at all, as "research output, not validated", and do not base clinical decisions on it.
- **New file:** `intergrowth21_hadlock_efw_standard.csv`, the growth standard per day (see "Growth standard" below).
- **Preprocessing:** step 0 is new. Crop to the ultrasound image and never use a default pixel size.
  - In the end-to-end test of 2026-10-21, a default of 0.12 mm/px dated a 35-week pregnancy at 21 weeks.
  - The uncertainty did **not** flag that error.


This bundle replaces sv3.0 (`sv3_bundle_2026-10-07_r2.zip`). Delete the sv3.0 ONNX, stats and runner files, because the growth outputs and thresholds differ and must not be mixed. The model is MobileNetV3-Large, multitask (GA, EFW, growth), with stage-2 uncertainty heads.

Devices: **Samsung A21** (Android 12, 3 GB RAM) and **NVIDIA Jetson Orin Nano Super** (8 GB).

## Contents

| File | What it is |
|---|---|
| `sv3_sweep_sv3.1.onnx` | The model, ONNX opset 18. **One call per sweep** (24 frames in, attention pooling inside the graph). |
| `sv3_heads_only_sv3.1.onnx` | Prediction heads only. Used **only** to time the MC-dropout comparison; not part of the product. |
| `sv3_normalization_stats.json` | Denormalisation constants, per-site interval multipliers, referral rules. Ship it with the model; never hard-code these values. |
| `parity_reference_io.npz` | One real sweep plus the exact expected outputs. **Run this first on every device and runtime.** |
| `ondevice_runner_sv3.py` | Reference host pipeline (numpy + onnxruntime): preprocessing, exam aggregation, intervals, flags. Port this logic to the app. |
| `bench_sv3.py` | The latency and memory benchmark used for the paper. |
| `intergrowth21_hadlock_efw_standard.csv` | INTERGROWTH-21st standard for Hadlock EFW, one row per day from 18+0 to 41+0 weeks: LMS parameters and the 3rd–97th centiles in grams. |
| `export_manifest.json` | sha256 and size of every file. Verify after transfer. |

## Model contract

Inputs:
- `frames`: float32 `[1, 24, 3, 384, 576]`, values in [0, 1].
- `mask`: bool `[1, 24]`. True for real frames, False for zero padding when a sweep has fewer than 24 frames.

Outputs: nine float32 `[1]` values, in normalised space:

`z_ga, aleatoric_ga, within_ga, z_efw, aleatoric_efw, within_efw, growth_z, logvar_growth, ord_score`

## Preprocessing (must match training exactly)

See `preprocess_sweep(raw, native_mm_per_px)` in the runner (leave `target_mm_per_px` at its default, 0.60). The steps:

0. **Ultrasound image only, in grey.** Crop each frame to the ultrasound image region, the bounding box of the scan sector, removing the app interface, text, depth scale and any border. The training frames were cut this way. Convert to 8-bit grey. A full-screen recording such as a 720×1280 MP4 must be cropped first.
1. **Frames:** take 24 frames evenly spaced in time. If the sweep has 24 frames or fewer, take all of them. Otherwise take indices `floor(i*T/24)` for i = 0..23.
2. **Letterbox:** fit the frame into 384×576 without cropping, and centre it on zero padding. Use `INTER_AREA` when shrinking.
3. **Scale to 0.60 mm per pixel:** resize the letterboxed frames by `(native_mm_per_px / letterbox_scale) / 0.60`, then centre-crop or zero-pad back to 384×576.
   - `native_mm_per_px` is the probe's pixel spacing for the frames **before** letterboxing; `letterbox_scale` is the factor used in step 2.
   - This reproduces training exactly. The training frames were all 768×896 and were brought to 0.60 mm/px.
   - The device's pixel spacing must be correct. A wrong spacing changes the apparent fetal size and biases GA by weeks.
   - **Never fall back to a default.** If the spacing of a sweep is unknown, do not run the model on it; report it as an error.
   - `native_mm_per_px` refers to the cropped frame of step 0.
   - Sanity check: the visible sector depth in mm (sector height in pixels × `native_mm_per_px`) should match the depth setting shown on the scanner within a few millimetres.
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
  - `flag_refer`: **the same as `flag_uncertain`. Referral uses the GA uncertainty only.**
  - `flag_sga`: predicted GA ≥ `referral_rules.sga_gate_min_pred_ga_days` (126 d = 18+0 weeks) **and** `sga_prob` is above the site threshold (`referral_rules.sga_threshold`). Research-only: log it, but it never triggers a referral. No SGA threshold exists yet for new sites, so it is always false there.
  - LGA is not flagged; its detection was too weak.
- **Site:** pass `site="rabai"` or `site="barcelona"` only for those sites. Any other site uses the `pooled` cutoff, which is not calibrated for that site: at Nairobi it referred 57% of scans instead of the planned 20%. Treat `flag_refer` at a new site as provisional until the cutoff has been set on that site's own scans.
- **GA confidence:** `ga_confidence` is `"low"` when `flag_uncertain` is set, otherwise `"high"`. It is based on GA only.
- **EDD:** pass the scan date and the runner returns `edd = scan date + (280 − GA) days` and `edd_range95`, which follows the 95% GA interval.
- These display rules are provisional; the parity check and benchmark do not depend on them.

## Step 1: verify correctness (before any benchmark)

```bash
python ondevice_runner_sv3.py --onnx sv3_sweep_sv3.1.onnx --stats sv3_normalization_stats.json --parity parity_reference_io.npz
```

The first line must read `PASS`. On the training host the error is 1.6e-5 (sv3.1), against a tolerance of 1e-3.

If it says FAIL, stop. Report the error value and the runtime version; latency numbers from a wrong graph are worthless. Do the same check through every runtime you time: TensorRT, NNAPI and fp16 relax the tolerance, so report the error you see.

## Step 2: benchmark (new device or runtime only)

sv3.1 has the same structure as sv3.0, so your existing timings stand. Run this only on a device or runtime you have not timed yet.

```bash
python bench_sv3.py --onnx sv3_sweep_sv3.1.onnx --heads sv3_heads_only_sv3.1.onnx --threads 4 --label jetson_orin_nano_super --out edge_bench_sv3.jsonl
# on the phone: --label samsung_a21_android12
```

- Use the CPU execution provider first, with 4 threads.
- **Jetson:** install the aarch64 onnxruntime wheel for your JetPack. A TensorRT fp16 run is optional; label it `jetson_orin_nano_super_trt_fp16`.
- **Android:** use ONNX Runtime Mobile (AAR) on the CPU execution provider. On the A21 the full pipeline ran only with 1 thread; 2 threads crashed for lack of memory. NNAPI was slower than the CPU on the A21, which has no NPU, and need not be repeated.
- On Android the Python script won't run as-is. Time the same three things in the app: the sweep graph, the heads graph, and peak memory.

**Memory warning.**
- One call processes all 24 frames at once and peaked at **1.56 GB** in a 3 GB container.
- **The 5-model ensemble comparison is killed for running out of memory at 3 GB.** That result is expected; please report it rather than work around it.
- If even one model doesn't fit on the A21, tell us. We can export a split graph (the encoder on chunks of frames, then pooling), which cuts peak memory.

## Step 3: re-run your end-to-end exam

This is the main check for this version. Re-run exam `KE-0065279_2025-08-05` from your 2026-10-21 test with `site="rabai"`, the crop of preprocessing step 0, and the real pixel spacing of your frames, with no default.

| | Expected (our processed frames, this bundle) | Your 2026-10-21 run (default 0.12 mm/px) |
|---|---|---|
| GA | 238.6 d (about 34 weeks) | 147 d |
| σ_T (GA) | 14.0 d | 13.4 d |
| EFW | 2,045 g | 406 g |
| `flag_refer` | false | false |

The reference values for this exam are 245 d and 2,279 g. The exam was in the model's training data, so this checks your pipeline, not the model's accuracy.

A small difference from the expected values is normal, because your MP4 frames are not the same as our processed frames. A difference of weeks means the crop or the pixel spacing is wrong.

## Reference proxy numbers (not device results)

These come from containers limited to 4 CPUs on an x86 server (`run_proxy.sh`). That limits cores and memory, not the processor type, so the real devices will be slower.

| Proxy | ms per sweep (median) | Peak memory, 1 model | Peak memory, 5 models |
|---|---|---|---|
| Samsung A21 (3 GB) | 340 | 1.56 GB | killed (out of memory) |
| Jetson Orin Nano Super (8 GB) | 360 | — | 4.6 GB |

Heads-only pass: 0.7 ms.

## FAQ

**Does `target_mm_per_px` depend on the scanning device?** No. Keep it at **0.60** on every device. It is a property of the model: every training frame was brought to 0.60 mm/px, so every input must be too. The value in `sv3_normalization_stats.json` is in the same units (0.60). Bundles before sv3.1 wrote 0.3 there, the training value in a different pixel grid; never pass that to `preprocess_sweep`.

What depends on the device, and on its settings, is **`native_mm_per_px`**: the physical size of one pixel in the frame you pass to `preprocess_sweep`.
- **How to get it:** from the probe SDK or the DICOM pixel spacing if available. Otherwise use the imaging depth in mm divided by the height in pixels of that depth range in the frame.
- **When it changes:** it changes with the depth setting and with any resizing or cropping the app applies. Take it from the frames exactly as passed in, and per sweep if the depth can change between sweeps.
- **Why it matters:** a wrong value makes the fetus look bigger or smaller and shifts the GA estimate by days to weeks. Please check it carefully on each device.

In the training data, spacing came from the DICOM header where available, and otherwise from the on-screen depth scale read off the image.

## What to send back

- the Step 3 result: GA, σ_T, EFW, `flag_refer`, the `native_mm_per_px` you used and how you got it;
- the Step 1 parity result for each device and runtime;
- the `edge_bench_sv3.jsonl` lines, or the same numbers by hand, if you ran Step 2;
- the runtime name and version;
- any out-of-memory event.

Frame acquisition and conversion to grey are app code and are not timed here. Note any cost they add.

## Growth standard (`intergrowth21_hadlock_efw_standard.csv`)

- **Columns:** `ga_days`, `ga_weeks` (weeks+days), `lambda`, `mu`, `sigma` (LMS parameters of the natural log of EFW in grams), and `p3_g` … `p97_g`, the EFW centiles in grams.
- **z-score of a weight W (g) at day d:** `z = ((ln(W) / mu) ** lambda - 1) / (sigma * lambda)`, using the row for d. SGA is z < −1.2816 (below the 10th centile); LGA is z > 1.2816. The table is valid from 18+0 to 41+0 weeks.
- **Checks:**
  - day 154: p10/p50/p90 = 405 / 454 / 513 g;
  - day 210: 1252 / 1435 / 1649 g;
  - day 280: 2888 / 3409 / 3999 g, and z(3409 g, day 280) ≈ 0.
- **Why it's here:**
  - to time a table lookup on the device, if you want;
  - to compare the model's `sga_prob` with a simple rule: the model's EFW placed on this table at a known GA, for example from an earlier dating scan.
- **Not used by the model:** the model's `growth_z` is predicted directly and does not use this table.
