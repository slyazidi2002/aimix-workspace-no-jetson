# Dev7 r2 synthetic verification supplement

These 14 small MP4s contain generated patterns only. They are software tests, not patient recordings or clinically labelled poor scans. They are **additional files**, not part of the original Soufiane ZIP. The existing release and thresholds are unchanged.

Activate the environment installed from the dev7 r2 handoff, then run:

```bash
python verify_examples.py
python verify_examples.py --only blackout.mp4 exact_repeat.mp4
genaimix-qc-dev5 blackout.mp4 --json blackout-result.json
genaimix-qc-dev5 persistent_bright.mp4 --json bright-result.json
```

JSON output names must be new. In the existing notebook, replace `MP4_PATH` with the absolute path to one of these files and run the cells. The public API remains `from genaimix_qc_dev5 import analyze; result = analyze(path)`.

`expected_outputs.json` records file SHA-256, objective flags, research cards, exact messages/times, notices and unavailable states. The checker compares actual output on the distributed bytes; changing codecs or regenerating files on another platform can change results. Reproducibility was tested using the handoff's runtime versions on Linux x86-64.

Most patterns deliberately fill the whole canvas. The automatic cone is often unavailable, and appearance cards use the explicit full-frame research fallback. This tests detector/JSON plumbing, not cone accuracy. `persistent_dark.mp4` and `persistent_bright.mp4` produce 0–12 s cards; short variants produce 2–2.4 s cards. `blackout.mp4` has an objective blank interval 2.066667–4 s; `exact_repeat.mp4` has exact repeated images 0–12 s. See expected outputs for every additional finding, including codec-induced repeats and transition candidates.

All duration fixtures analyse by default without short-duration flags. To test the existing optional 10-second rule only:

```bash
genaimix-qc-dev5 duration_9s.mp4 --baseline-config protocol_10s_test_only.json --json short-protocol-result.json
```

That explicit test produces RECORDING_TOO_SHORT. It is not permission to apply this protocol to real scans. `protocol_10s_test_only.json` changes caller configuration only for this test; it does not change package thresholds. No automatic repeat is enabled.

`whole_recording_blur.mp4` intentionally demonstrates a missed relative-detail candidate. No finding does not mean a good scan. `generate_examples.py` documents the deterministic source patterns, but regenerated encoded bytes are not guaranteed identical across codec versions. For integration verification, use the supplied files rather than regenerating them.
