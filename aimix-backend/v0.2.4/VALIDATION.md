# v0.2.1 validation (2026-10-29)

Both versions on the same input, CPU, `predict_onnx.py --session-dir` (v0.2.1 decodes to grayscale and calls the numpy API).

## AIMIX exams (training format 896 x 768): identical results

| Exam | Sweeps | v0.2 P(non-cephalic) | v0.2.1 | Difference |
|---|---|---|---|---|
| Rabai KE-0050019 | 10 | 0.0006 cephalic | 0.0006 cephalic | 0.0000 |
| Rabai KE-0050045 | 10 | 0.0012 cephalic | 0.0012 cephalic | 0.0000 |
| Barcelona 00e5d046 | 10 | 0.0005 cephalic | 0.0005 cephalic | 0.0000 |
| Barcelona 02192b20 | 10 | 0.0034 cephalic | 0.0034 cephalic | 0.0000 |
| Barcelona 0044bbca | 6 | 0.0129 cephalic | 0.0129 cephalic | 0.0000 |
| Barcelona 00847651 | 6 | 0.9173 non-cephalic | 0.9173 non-cephalic | 0.0000 |

## Device test, Vscan Air via the app (720 x 1472 portrait, adapted, not validated): small differences

| Exam (all cephalic) | Sweeps | v0.2 | v0.2.1 | Difference |
|---|---|---|---|---|
| Test1 | 10 | 0.0299 check presentation | 0.0739 check presentation | 0.044 |
| Test2 | 10 | 0.0469 check presentation | 0.1171 check presentation | 0.070 |
| Test3 | 6 | 0.0461 cephalic | 0.1092 cephalic | 0.063 |
| Test4 | 6 | 0.0315 cephalic | 0.0353 cephalic | 0.004 |
| Test5 | 6 | 0.0049 cephalic | 0.0128 cephalic | 0.008 |
| Test6 | 10 | 0.0121 cephalic | 0.0207 check presentation | 0.009 |

Cause: the app frames contain coloured on-screen elements, and the fan detection takes the whole portrait frame
(0-720 x 0-1471), so they end up in the adapted picture. v0.2 passes them to the encoder in colour (channel spread up
to 63); v0.2.1 passes grayscale, like the training videos (pure gray). One frame per exam can also flip the black-frame
flag (mean on grayscale vs on the three channels). On the device the input will be grayscale arrays, so v0.2.1's
behaviour is the intended one. Neither version handles this frame format in a validated way; that needs the exact AIMIX
conversion (builder code).

## Other checks
- Preprocessing: pixel-identical to v0.2's PyTorch transform, embedding cosine 1.0000 (192 frames, three sites).
- No torch, open_clip or mobile_fetal_clip imported.
- `--check-test-vectors`: 4 / 4 OK.
- Runtime (CPU): v0.2.1 about 3 s faster per exam than v0.2 (no PyTorch transform).
- Warnings fire as intended: Vscan exams (sweeps 6-8 s), Barcelona exams (sweeps 2.5-8 s, black frames); Rabai exams
  none. (A portrait-frame warning was removed on 2026-10-30: orientation is set by the recording device.)

## Review fixes (2026-10-30, PR #4 review)

| Issue | Fix | Check |
|---|---|---|
| Non-uint8 input was silently cast (16-bit data wrapped modulo 256) | other dtypes are rejected (`not_available` with the dtype in the reason) | uint16 and float32 sweeps rejected; uint8 still scored |
| `.npz` sweep keys were not checked for gaps | keys `sweep_<n>` must run 1..N (N = 10 or 6), any zero padding | 01, 02, 04-07 rejected; `sweep_1`..`sweep_10` accepted; `sweep_V1` rejected |
| The mp4 CLI held every decoded sweep at once | sweeps are decoded, encoded and released one at a time (`predict_stream`); only embeddings are kept | peak RAM, 10-sweep exam: AIMIX 896 x 768 2.33 -> 1.35 GB; Vscan 720 x 1472 2.29 -> 1.51 GB |
| CLI timing differed from v0.2 | `video_decode` restored; `total` is end to end again (model load + decoding + prediction) | keys as v0.2 |

All 12 exams above rerun after the fixes: identical scores, labels and frame counts (maximum difference 0). Test vectors 4 / 4.

# v0.2.2 validation (2026-11-20)

**Bug (reported by the device team, Lumify):** v0.2.1 judged black frames (mean intensity < 10) on the whole screen
before cutting out the ultrasound fan. The Lumify screen has a wide black border: on the device team's screenshot
(1851 x 1051) the fan box covers 20% of the screen, whole-screen mean 5.0, inside the fan box 19.6. So every frame
counted as black and the exam returned `not_available` ("0 non-black frames").

**Fix:** for 896 x 768 input nothing changes (whole frame, as in training). For any other size, black frames are judged
inside the located ultrasound region (fan box). A first attempt (judging after scaling onto the 896 x 768 canvas) was
rejected by the Vscan check below: the tall Vscan picture fills only part of the canvas, which turned 4 of 6 exams into
`not_available`.

| Check (same input, CPU) | v0.2.1 | v0.2.2 |
|---|---|---|
| Test vectors | 4 / 4 | 4 / 4 |
| 6 AIMIX exams (896 x 768) | as above | identical (scores, labels, frame counts, warnings) |
| 6 Vscan device tests (720 x 1472) | as above | identical except Test6: one more non-black frame, 0.0207 -> 0.0202, same label |

**Simulated Lumify screen:** each frame of the 6 AIMIX exams cut to its fan, scaled into the fan box of the screenshot
(x 556, y 255, 724 x 532) on a 1851 x 1051 black screen that keeps the screenshot's on-screen text and depth scale.

| Exam | Original video (v0.2.1 = v0.2.2) | Lumify layout, v0.2.1 | Lumify layout, v0.2.2 |
|---|---|---|---|
| Rabai KE-0050019 (10) | 0.0006 cephalic | not_available | 0.0007 cephalic |
| Rabai KE-0050045 (10) | 0.0012 cephalic | not_available | 0.0014 cephalic |
| Barcelona 00e5d046 (10) | 0.0005 cephalic | not_available | 0.0012 cephalic |
| Barcelona 02192b20 (10) | 0.0034 cephalic | not_available | 0.0031 cephalic |
| Barcelona 0044bbca (6) | 0.0129 cephalic | 0.0676 cephalic | 0.0676 cephalic |
| Barcelona 00847651 (6) | 0.9173 non-cephalic | 0.9395 non-cephalic | 0.9395 non-cephalic |

The remaining differences to the original videos come from cutting out, shrinking and rescaling the picture (the same
adaptation as in v0.2), not from the fix. Limits: simulated screens, not real Lumify recordings; the real device may
differ in resolution, gain, depth and on-screen elements. Adapted input stays flagged `adapted: true`.

# v0.2.3 validation (2026-12-01)

**Bug (device team, real Lumify recording, 2026-11-20):** v0.2.2 still returned `not_available`. The fan box was
found over almost the whole 1280 x 720 screen (x 1-1193, y 5-546) instead of the ultrasound image (x 467-873, y
208-546): the box enclosed every pixel that is bright on average and changes over the sweep, and in a compressed video
the edges of on-screen text (clock, patient ID, depth scale) flicker enough to count. Inside that box the screen is
mostly black (whole-screen mean 4.9; ultrasound box 24.1). The v0.2.2 test had missed this because its simulated
screen had fixed, unchanging text.

**Fix:** `fan_box` closes small gaps (15 x 15) and keeps only connected pieces of at least 10% of the largest piece
(the fan); text and scale are small separate pieces. The box is reported per sweep in `input_check.fan_box`.

**Realistic Lumify test:** the 6 AIMIX exams pasted into the ultrasound box of the real Lumify screenshot (drawn boxes
removed, the screen's own text kept), the time of day redrawn every frame, each sweep written as an mp4 (mp4v) and
decoded again.

| Exam | Original video | v0.2.2: box found | v0.2.2 | v0.2.3: box found | v0.2.3 |
|---|---|---|---|---|---|
| Rabai KE-0050019 (10) | 0.0006 cephalic | x 0-1279 | not_available | x 479-872, y 209-498 | 0.0004 cephalic |
| Rabai KE-0050045 (10) | 0.0012 cephalic | x 0-1279 | not_available | x 469-872, y 209-497 | 0.0009 cephalic |
| Barcelona 00e5d046 (10) | 0.0005 cephalic | x 5-1279 | not_available | x 469-873, y 209-523 | 0.0008 cephalic |
| Barcelona 02192b20 (10) | 0.0034 cephalic | x 0-1279 | not_available | x 470-872, y 209-546 | 0.0026 cephalic |
| Barcelona 0044bbca (6) | 0.0129 cephalic | x 0-1279 | 0.0292 cephalic | x 471-867, y 209-546 | 0.0427 cephalic |
| Barcelona 00847651 (6) | 0.9173 non-cephalic | x 0-1279 | **0.0670 cephalic (wrong)** | x 478-873, y 209-538 | 0.9074 non-cephalic |

v0.2.2 reproduces the device failure (box over the whole screen, as the device team saw), and in one 6-sweep exam it
gives a wrong label because the fan is shrunk to a small part of the picture. v0.2.3 finds the ultrasound box in all 6
and gives the same labels as the original videos.

| Regression check (same input as before) | v0.2.2 | v0.2.3 |
|---|---|---|
| Test vectors | 4 / 4 | 4 / 4 |
| 6 AIMIX exams (896 x 768) | as above | identical |
| 6 Vscan device tests (720 x 1472) | as above | same labels; scores within 0.008 (Test1 0.0739 -> 0.0714, Test2 0.1171 -> 0.1167, Test3 0.1092 -> 0.1165, Test4 0.0353 -> 0.0362, Test5 0.0128 -> 0.0108, Test6 0.0202 -> 0.0236) |
| Earlier simulated Lumify screen (v0.2.2 test) | 6 / 6 scored | 6 / 6 scored, same labels |

On the Vscan exams the box is still the whole portrait screen (the app's on-screen elements form one large connected
area with the image), as in v0.2.1 / v0.2.2; that adaptation remains unvalidated. Limits: simulated screens, not real
Lumify recordings. Adapted input stays flagged `adapted: true`; `input_check.fan_box` lets the device team check the
box on real exams without sending images.

# v0.2.4 validation (2026-12-02)

**Bug (GitHub code review on PR #7; present since v0.2.1):** `predict_onnx.py --npz` paired sweeps with `fps`
values via `zip`, so a 10-sweep `.npz` with 6 `fps` values was cut to 6 sweeps and scored as a 6-sweep exam (V1-V5 +
H1 read as V1-V3 + H1-H3). A 1-element `fps` array was also taken as "1 sweep" and rejected. The Python API was not
affected (`predict` already checks the count).

| `.npz` (10 synthetic sweeps) | v0.2.3 | v0.2.4 |
|---|---|---|
| no `fps` | 10 sweeps, scored | 10 sweeps, scored |
| `fps` scalar | 10 sweeps, scored | 10 sweeps, scored |
| `fps` = [20] | not_available ("got 1") | 10 sweeps, scored |
| `fps` = 10 values | 10 sweeps, scored | 10 sweeps, scored |
| `fps` = 6 values | **6 sweeps (3x3), scored** | not_available: "got 6 fps values for 10 sweeps" |

Test vectors 4 / 4. No other file changed except version strings and documentation.
