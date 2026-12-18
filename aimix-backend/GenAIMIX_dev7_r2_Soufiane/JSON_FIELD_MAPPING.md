# JSON 1.2 integration mapping

Use supplied messages verbatim. Do not derive new clinical decisions from numerical values. Returned objects contain measurements, not proof of anatomical or clinical adequacy.

| Field | Read/display |
|---|---|
| `schema_version` | Must be `1.2`; strict old-schema consumers need updating. |
| `baseline.status` | Processing status. `MEASURED` means computation completed, not good image quality. |
| `baseline.historical_baseline.metrics` | Five historical full-frame metrics. Descriptive comparison. |
| `baseline.recording_integrity` | Decoded count, timing, duration and inconsistencies. |
| `cone_assessment.status`, `.reliability`, `.review_status` | Automatic experimental geometry is unreviewed; not mask approval. |
| `region_measurements.status`, `.metrics`, `.frame_measurements` | Fixed-region metrics when available; unavailable is not a pass. |
| `objective_recording_flags[]` | `reason_code`, `message`, `action`, `interval`/`intervals`, `technical_evidence`, `repeat_recommended`. Preserve supplied action. |
| `nurse_review.flags[]` | Separate gated appearance-review channel; empty by default. Software eligibility is not clinical validation. |
| `recording_assessment_notices[]`, `nurse_review.notices[]` | Availability/information messages; display noninterruptively. |
| `experimental_preview.cards[]` | `label`, `message`, `time_label`, `intervals`, `display_role`, `measurement_region`, `region_reliability`. Display all cards in a supervised research panel, separate from flags. |
| `experimental_preview.findings[]` | Underlying `reason_code`, `interval`, `supporting_measurements`, `thresholds`, region and uncertainty. |
| `experimental_preview.findings[i].interval.start_s` | Inclusive event start, seconds from recording start. |
| `experimental_preview.findings[i].interval.end_s_exclusive` | First time outside event. Display rounding does not change this boundary. |
| `experimental_preview.cards[i].time_label` | Already formatted `mm:ss.s – mm:ss.s`; multiple intervals may be separated by semicolons. |
| `experimental_preview.assessments[]` | Every detector's status, including unavailable checks with no card. |
| `automatic_repeat_sweep`, `clinical_pass_fail_enabled` | Both false; never trigger automatic retakes or clinical PASS/FAIL. |
| `clinical_status` | Does not establish clinical adequacy. |

The existing renderer `genaimix_qc_dev5.preview.render_html(result)` escapes text and shows the experimental panel. It does not send messages to a nurse or modify an acquisition application.

Worker envelope: read `job_status`, `sweep_id`, `error`, `input_unchanged` and `result`. If status is not COMPLETED **or result is null**, show QC unavailable, retain the recording and log the failure. Do not access nested report fields before this check. Retry QC processing according to application policy; do not infer a need to repeat acquisition.
