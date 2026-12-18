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
