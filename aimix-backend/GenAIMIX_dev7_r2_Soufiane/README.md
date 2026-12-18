# GenAIMIX dev7 r2 — Soufiane integration handoff

Supervised software testing only. QC runs **after a recording has been saved and closed**. This handoff uses the existing dev7 r2 executable code and thresholds; no detector or cone algorithm was changed. Schema is **1.2**.

## Install in a separate environment

Tested dependency bundle: **Python 3.10, Linux x86-64**. ARM/Jetson, other Python versions and hospital hardware are not verified. Do not install over the working dev6 environment. The ZIP includes offline dependencies and a patient-free synthetic MP4.

From the extracted `GenAIMIX_dev7_r2_Soufiane` directory:

```bash
sha256sum -c SHA256SUMS
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index --no-cache-dir --find-links wheelhouse -r requirements.txt
python -m pip check
python integration_smoke.py
python -m ipykernel install --prefix "$VIRTUAL_ENV" --name genaimix-dev7 --display-name "GenAIMIX dev7"
python -m jupyter lab example_qc.ipynb
```

Select the **GenAIMIX dev7** kernel. The notebook has six short executable cells: input, QC, cone display, metrics, messages and complete JSON. Replace only `MP4_PATH = Path("synthetic_demo.mp4")` with a local completed MP4 path. Keep real images, executed patient notebooks and outputs on your server.

Synthetic results demonstrate software behavior, not clinical accuracy. The synthetic bright segment at 6–8 seconds is a known missed appearance candidate because the approximate mask includes dark border pixels. No candidate is not a PASS.

## API and command line

The public import and CLI names are intentionally retained:

```python
from genaimix_qc_dev5 import analyze

result = analyze("synthetic_demo.mp4")
assert result["schema_version"] == "1.2"
print(result["baseline"]["historical_baseline"]["metrics"])
print(result["region_measurements"].get("metrics"))

for flag in result["objective_recording_flags"]:
    print(flag["message"], flag["action"])
for flag in result["nurse_review"]["flags"]:
    print(flag["message"], flag.get("action"))
for notice in result["recording_assessment_notices"] + result["nurse_review"]["notices"]:
    print("Notice:", notice["message"])
for card in result["experimental_preview"]["cards"]:
    print(card["label"], card["time_label"], card["message"])
```

All MP4s use the same `analyze(path)` entry point. Optional `acquisition={"device":"Lumify"}` records caller-provided provenance; it does not establish the device from MP4 metadata or validate a detector. Native DICOM is accepted only by the existing supported decoder profiles; use MP4 for this integration smoke test.

```bash
genaimix-qc-dev5 synthetic_demo.mp4 --json result-dev7.json
python examples/dev7_after_save.py synthetic_demo.mp4 worker-results
```

CLI output files must be new: existing JSON is not overwritten. Code version remains `0.2.3.dev7`; use this handoff's checksums to distinguish r2. The unchanged core dependency is named `genaimix-level1-qc==0.2.3.dev4`; this is expected.

## After-save integration and failures

```python
from genaimix_qc_dev5.worker import run_saved_sweep

job = run_saved_sweep(
    "synthetic_demo.mp4", "worker-results",
    sweep_id="your-opaque-sweep-id", completed=True, timeout=120,
)
if job["job_status"] != "COMPLETED" or job.get("result") is None:
    print("Automatic QC unavailable. Please check the recording.")
    # Keep the saved recording. Log job['error'] for technical support.
    # Do not dereference result:null, infer poor acquisition, or trigger a repeat.
else:
    result = job["result"]
    # Associate output with job['sweep_id']; display the channels below separately.
```

`run_saved_sweep` is synchronous; call it outside the UI thread or use the existing `AfterSaveQueue`. Give each sweep its own stable ID. Only set `completed=True` after the producer closes the file. Worker timeouts, queue-full conditions and failures can return `QC_UNAVAILABLE` and `result: null`; unsuccessful jobs may also contain a diagnostic result. Treat any non-COMPLETED job as unavailable. The child timeout excludes input hashing and output I/O. Keep patient paths out of user-facing technical logs.

## Display channels and safeguards

- `objective_recording_flags`: retained recording observations/problems. Display the supplied message/action; exact black/repeated pixels do not prove their cause.
- `nurse_review.flags`: authorized by the retained software gate, **not clinically validated**. Empty with default configuration. Automatic masks cannot authorize these appearance flags.
- `recording_assessment_notices` and `nurse_review.notices`: informational/unavailable assessments. Show as notices, not recording failures.
- `experimental_preview.cards`: show **message + time_label**, labelled **Experimental QC**, in a separate noninterruptive research panel. Never turn a card into an authorized warning or mandatory repeat. `time_label` uses `mm:ss.s – mm:ss.s`; exact event seconds remain in JSON.
- `experimental_preview.assessments`: includes all eight checks, including UNAVAILABLE. No candidate detected, UNKNOWN and UNAVAILABLE are not clinical PASS/FAIL.
- Strict JSON consumers must accept **schema 1.2** and validate with `report.schema.json`. The worker job envelope has its own `job_schema_version=1.0`; validate `job['result']` against report schema only when it is non-null.

Automatic cone masks remain unreviewed. Appearance thresholds are provisional. Unavailable cone assessment may produce an explicitly labelled full-frame research fallback that includes borders. Relative metrics can miss whole-recording degradation. See `MESSAGE_CATALOG.md` and `JSON_FIELD_MAPPING.md`.

No Experimental QC preview card recommends repeat; no experimental finding authorizes automatic repeat. The retained opt-in authorized appearance channel may contain conditional review/repeat wording, but is disabled by default. `automatic_repeat_sweep` remains false. Preserve any explicit objective `repeat_recommended` policy: the existing 10-second minimum applies **only** with caller-confirmed protocol applicability and reliable duration, never inferred from a device or app clip setting. Do not enable it without that protocol.

## Package integrity and rollback

`PACKAGE_PROVENANCE.json` records the original verified r2 ZIP checksum. The only dependency-wheel change is privacy redaction of four unused historical source-path strings in `provenance.json`, with wheel RECORD regenerated. All executable code, detector data and configurations are byte-identical to r2. Source provenance hashes are retained. No private recordings, paths, evaluation manifests or screenshots are distributed.

`VERIFICATION.json` describes this handoff's tests. Hardware acceptance remains open for the actual acquisition computer. Keep the dev6 archive/environment; rollback by selecting that environment, not modifying saved recordings. No hospital deployment is performed by these instructions.
