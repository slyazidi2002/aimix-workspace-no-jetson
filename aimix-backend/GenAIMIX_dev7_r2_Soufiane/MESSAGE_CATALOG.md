# Dev7 messages and retained actions

All eight rows below are **Experimental QC** research cards. They are visible in the notebook/preview renderer and remain separate from `nurse_review.flags`. Each card displays its actual affected intervals. No card recommends repeating.

| Check | Exact message | Unchanged dev6 research rule |
|---|---|---|
| darkness | Some images look very dark. Please check image visibility and settings. | Mean ≤20 and P95 ≤80 for ≥1 s; OR mean ≤35, P95 ≤120, near-black ≥0.5 and brightness z ≤−3 for ≥0.2 s. Exact native black observations are separate. |
| brightness | Some images look very bright. Please check image visibility and settings. | Mean ≥200 and P5 ≥80 for ≥1 s; OR mean ≥160, P5 ≥40 and brightness z ≥3 for ≥0.2 s. |
| contrast | Image contrast may be low. Please check that the required view is visible. | Within-recording contrast z ≤−3 AND |brightness z| <3, for ≥0.2 s. |
| detail | Image detail may be unclear. Please review image clarity. | Gradient z ≤−3 AND gradient/contrast z ≤−3 for ≥0.2 s; not proof of blur. |
| texture | Some images have little texture. Please check that the required view is visible. | Variance z ≤−3 for ≥0.2 s. |
| low_change | Little image change was detected. Please check playback and sweep completeness. | Exact native repeats OR matched-lag change z ≤−3 for ≥0.2 s. Native equality remains an objective observation. |
| rapid_change | The image changes quickly. Please review this section for clarity. | Matched-lag change z ≥3 AND gradient/contrast z ≤−3 for ≥0.2 s; not measured probe speed. |
| irregular_change | The image changes unevenly. Please check recording continuity. | Absolute consecutive change of matched-lag values z ≥3 AND matched-lag change z ≥3 for ≥0.2 s. |

Brightness z uses median and max(1.4826×MAD,5). Other z scores use median and 1.4826×MAD; an unavailable/zero spread reference is explicit uncertainty. The engine rejects invalid timing, excludes an estimated final tail when proving persistence, and uses all frames. Temporal events describe pair endpoints, not proof of continuous probe motion. Near-black is intensity ≤5; near-white ≥250 is retained descriptively. These are decoded 0–255 engineering cutoffs, not validated clinical thresholds.

The automatic mask never authorizes a nurse warning. Unavailable masks cause a clearly labelled full-frame research fallback; missing timing/unsupported endpoint definitions withhold these candidates. No candidate detected is not PASS.

Retained recording messages/actions are supplied verbatim in `objective_recording_flags`, `recording_assessment_notices`, `nurse_review.flags` and `.notices`. Their dev6 catalog is included as `DEV6_MESSAGE_CATALOG.json`; no objective flag or repeat safeguard was changed. Existing opt-in authorized appearance rules still require a source-bound reviewed mask. Do not display archived baseline appearance flags as a gate bypass.

## Recording and availability messages

These exact strings come from the retained `genaimix_qc.nurse.recording_decision` function. Consume the returned channels, not this table as a new decision implementation. `DEV6_MESSAGE_CATALOG.json` is historical appearance-catalog reference; its old internal function/report references are not integration entry points.

| Reason code | Exact message | Output/action |
|---|---|---|
| VIDEO_DECODING_FAILED | Video decoding failed. Please check the recording. | Flag: RECORDING_PROBLEM; no automatic repeat. |
| QC_UNAVAILABLE | Automatic QC unavailable. Please check the recording. | Flag: QC_UNAVAILABLE; not confirmed corruption. |
| BLANK_IMAGES_DETECTED | Blank images were detected. Please review this section. | Flag: REVIEW_RECORDING; affected intervals supplied. |
| REPEATED_IMAGES_DETECTED | Repeated images were detected. Please check playback. | Flag: REVIEW_RECORDING; affected intervals supplied. |
| NATIVE_PIXEL_CHECK_UNAVAILABLE | Some image checks are unavailable. | Noninterruptive notice. |
| IMAGE_REGION_UNAVAILABLE | Imaging region could not be verified. Check the saved video and contact technical support if needed. | Noninterruptive notice, not failed acquisition. |
| APPEARANCE_REVIEW_UNAVAILABLE | Some image checks are unavailable. | Notice for opted-in assessment; disabled by default. |
| DURATION_UNAVAILABLE | Recording duration could not be verified. Please check the recording. | REVIEW_RECORDING when an explicit protocol applies and processing completed. |
| RECORDING_TOO_SHORT | Recording is too short (minimum 10 seconds). Please repeat the sweep. | Explicit applicable protocol and reliable duration <10 s only; repeat_recommended true, automatic_repeat_sweep false. |

`RECORDING_READ_COMPLETED`, `MINIMUM_DURATION_MET` and duration-protocol applicability entries are check records, not default warning flags. They do not establish clinical adequacy. Multiple unavailable notices may be merged by the package; retain their supplied technical evidence.

The research low-change card can use the exact de-duplicating wording **"Repeated images are also reported by the recording checks; review playback once."** when an objective repeated-images flag is present. Always render the actual card message.
