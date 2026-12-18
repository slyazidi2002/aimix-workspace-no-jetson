"""Recording workflow decisions with separately opted-in experimental visibility review.

The 10 s minimum is the user's protocol (2026-11-09), not a learned threshold.
Existing research duration/metrics are preserved. No automatic acquisition action.
"""
import math

MINIMUM_SECONDS = 10.0
PROTOCOL = {"id": "GENAIMIX_MINIMUM_10S", "minimum_duration_s": MINIMUM_SECONDS,
            "source": "User-specified acquisition protocol, 2026-11-09"}


def _number(x):
    try:
        v = float(x)
        return v if math.isfinite(v) and v > 0 else None
    except (ValueError, TypeError):
        return None


def _straddles_protocol(left, right):
    # Only remove floating arithmetic noise; clock precision must not turn a
    # disagreement across the protocol boundary into a repeat instruction.
    a, b = round(left, 9), round(right, 9)
    return (a < MINIMUM_SECONDS) != (b < MINIMUM_SECONDS)


def duration_evidence(report):
    """Require ordered timing, complete decode, and agreeing available sources.

    A final-frame estimate is not an observed endpoint. Stream duration may
    supply the endpoint when it falls within the observed interval envelope.
    Without an endpoint, the same envelope is used only if the 10 s decision
    is identical at both ends. Container duration alone is never substituted
    for video timing (it can include other tracks).
    """
    r = report.get("recording_integrity", {})
    meta = report.get("metadata", {})
    probe = meta.get("container", {})
    stream = probe.get("stream", {})
    estimate = _number(r.get("duration_s"))
    stream_s = _number(stream.get("duration"))
    container_s = _number(probe.get("container_duration"))
    evidence = {"research_duration_s": estimate, "video_stream_duration_s": stream_s,
                "container_duration_s": container_s,
                "timestamp_source": r.get("timestamp_source"),
                "timestamp_status": r.get("timestamp_status"),
                "final_frame_duration_estimated": r.get("final_frame_duration_estimated"),
                "declared_frames": r.get("declared_frames"), "decoded_frames": r.get("decoded_frames"),
                "issues": r.get("issues", []), "duration_s": None, "decision_bounds_s": None,
                "reliable_for_decision": False, "reason": None}
    if (report.get("status") != "MEASURED" or r.get("timestamp_status") != "ORDERED"
            or estimate is None or r.get("issues")):
        evidence["reason"] = "Complete decoding and consistent ordered timing required; no FPS fallback."
        return evidence
    tail = _number(r.get("final_frame_duration_s"))
    lo = _number(r.get("frame_interval_min_s"))
    hi = _number(r.get("frame_interval_max_s"))
    if tail is None or lo is None or hi is None:
        evidence["reason"] = "Final-frame timing evidence missing."
        return evidence
    declared = meta.get("playback_duration_evidence", {})
    evidence["mp4_timing"] = declared
    if declared.get("status") == "AVAILABLE":
        if declared.get("sample_count") != r.get("decoded_frames"):
            evidence["reason"] = "MP4 timing-table sample count disagrees with decoded count."
            return evidence
        d = _number(declared.get("video_duration_s"))
        precision = _number(declared.get("time_base_s")) or 1e-6
        if d is not None and stream_s is not None and _straddles_protocol(d, stream_s):
            evidence["reason"] = "MP4 duration sources straddle the protocol minimum; clock precision cannot justify a repeat."
            evidence["protocol_boundary_conflict"] = True
            return evidence
        if d is None or (stream_s is not None and abs(d-stream_s)>precision):
            evidence["reason"] = "MP4 sample-table duration disagrees with video stream duration."
            return evidence
        stream_s = d
        evidence["video_stream_duration_s"] = d
        if container_s is None: container_s = _number(declared.get("movie_duration_s"))
        evidence["container_duration_s"] = container_s
    # Timing precision allowance only, not a clinical or duration tolerance.
    tick = 0.0
    try:
        a, b = str(stream.get("time_base", "0/1")).split("/")
        tick = float(a) / float(b)
        if not math.isfinite(tick) or tick < 0: tick = 0.0
    except (ValueError, ZeroDivisionError):
        pass
    precision = max(1e-6, tick, _number(declared.get("time_base_s")) or 0.0)
    evidence["source_comparison_precision_s"] = precision
    last_start = estimate - tail
    lower, upper = (last_start + lo, last_start + hi) if r.get("final_frame_duration_estimated") else (estimate, estimate)
    if stream_s is not None:
        if (not r.get("final_frame_duration_estimated") and _straddles_protocol(estimate, stream_s)):
            evidence["reason"] = "Explicit decoded endpoint and stream duration straddle the protocol minimum; duration decision withheld."
            evidence["protocol_boundary_conflict"] = True
            return evidence
        if not lower - precision <= stream_s <= upper + precision:
            evidence["reason"] = "Video stream duration conflicts with decoded timestamp endpoint evidence."
            return evidence
        lower = upper = stream_s
        chosen = stream_s
        source = "video_stream_duration_cross_checked_against_decoded_timestamps"
    else:
        chosen = estimate
        source = "declared_final_frame_interval" if not r.get("final_frame_duration_estimated") else "estimated_final_frame_interval_envelope"
    if container_s is not None and stream_s is not None and _straddles_protocol(container_s, stream_s):
        evidence["reason"] = "Container and video-stream duration straddle the protocol minimum; duration decision withheld."
        evidence["protocol_boundary_conflict"] = True
        return evidence
    if container_s is not None and not lower - precision <= container_s <= upper + precision:
        evidence["reason"] = "Container duration disagrees with video timing; other tracks or metadata may explain it."
        return evidence
    # Round numerical arithmetic noise only; never round a measured short clip up.
    lower, upper, chosen = (round(v, 9) for v in (lower, upper, chosen))
    evidence.update(duration_s=chosen, decision_bounds_s=[lower, upper], source=source)
    if r.get("final_frame_duration_estimated") and stream_s is None:
        # Constant observed intervals cannot prove the last display interval.
        # Use last known frame start as a conservative lower bound.
        lower = round(last_start, 9)
        evidence["decision_bounds_s"] = [lower, upper]
        evidence["limitation"] = "Final-frame duration inferred; upper bound assumes no final hold longer than observed intervals."
        # Short classification needs an explicit endpoint: no repeat from inference.
        if lower < MINIMUM_SECONDS:
            evidence["reason"] = "Missing explicit playback endpoint near/below protocol minimum; cannot justify a repeat."
            return evidence
    evidence.update(reliable_for_decision=True, reason="Timing supports the protocol-duration decision.")
    return evidence


def _interval(event, start=None, end=None, rows=None):
    """Keep frame evidence even when timestamps cannot be verified."""
    a = event.get("start_frame") if start is None else start
    b = event.get("end_frame_inclusive") if end is None else end
    rows = rows or []
    t0 = event.get("start_s") if a == event.get("start_frame") else (rows[a].get("start_s") if 0 <= a < len(rows) else None)
    t1 = event.get("end_s_exclusive") if b == event.get("end_frame_inclusive") else (rows[b].get("end_s_exclusive") if 0 <= b < len(rows) else None)
    return {"start_frame": a, "end_frame_inclusive": b, "start_s": t0,
            "end_s_exclusive": t1, "duration_s": t1-t0 if t0 is not None and t1 is not None else None}


def _merge_frame_intervals(intervals, *, adjacent=True):
    """Union overlapping frame intervals; do not double count measurement scopes."""
    out = []
    for value in sorted(intervals, key=lambda e: (e["start_frame"], e["end_frame_inclusive"])):
        current = dict(value)
        if out and current["start_frame"] <= out[-1]["end_frame_inclusive"] + int(adjacent):
            previous = out[-1]
            if current["end_frame_inclusive"] > previous["end_frame_inclusive"]:
                previous["end_frame_inclusive"] = current["end_frame_inclusive"]
                previous["end_s_exclusive"] = current["end_s_exclusive"]
            previous["duration_s"] = previous["end_s_exclusive"]-previous["start_s"] if previous["start_s"] is not None and previous["end_s_exclusive"] is not None else None
        else:
            out.append(current)
    return out


def _runs(indices):
    out = []
    for i in sorted(set(indices)):
        if out and i == out[-1][-1]+1:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def _pixel_observations(report):
    """Use original decoded channel evidence, never colour-derived grayscale alone."""
    metadata = report.get("metadata", {})
    native = metadata.get("native_pixel_observations", {})
    count = report.get("recording_integrity", {}).get("decoded_frames")
    rows = report.get("frame_measurements", {}).get("full_frame", [])
    native_valid = (native.get("status") == "MEASURED" and isinstance(count,int) and count > 0
                    and all(isinstance(native.get(k),list) and len(native[k]) == count
                            and all(type(v) is bool for v in native[k]) for k in ("all_black", "exact_duplicate"))
                    and native["exact_duplicate"][0] is False)
    grayscale = metadata.get("format") == "ARRAY" or metadata.get("decoder_profile") == "generic_8bit_MONOCHROME2"
    accepted_scopes = {"full_frame"} if grayscale else set()
    if grayscale and report.get("measurement_region", {}).get("status") == "REVIEWED":
        accepted_scopes.add("reviewed_region")
    black = []
    duplicates = []
    if native_valid:
        for key,kind,pair in (("all_black","all_black_frames",False),("exact_duplicate","exact_duplicate_sequence",True)):
            for run in _runs(i for i,v in enumerate(native[key]) if v):
                a,b = run[0]-int(pair),run[-1]
                t0 = rows[a].get("start_s") if 0 <= a < len(rows) else None
                t1 = rows[b].get("end_s_exclusive") if 0 <= b < len(rows) else None
                e = {"type":kind,"start_frame":a,"end_frame_inclusive":b,"start_s":t0,
                     "end_s_exclusive":t1,"duration_s":t1-t0 if t0 is not None and t1 is not None else None,
                     "validation_status":"OBJECTIVE_PIXEL_OBSERVATION", "method":native.get("pixel_definition")}
                if pair:duplicates.append(e)
                else:black.append({"scope":"full_native_frame","event":e})
    else:
        for scope, temporal in report.get("temporal_quality", {}).items():
            for e in temporal.get("events", []):
                if e.get("validation_status") != "OBJECTIVE_PIXEL_OBSERVATION":
                    continue
                if not isinstance(e.get("start_frame"), int) or not isinstance(e.get("end_frame_inclusive"), int):
                    continue
                if e.get("type") == "all_black_frames" and scope in accepted_scopes:
                    black.append({"scope": scope, "event": e})
                elif e.get("type") == "exact_duplicate_sequence" and scope == "full_frame" and grayscale:
                    duplicates.append(e)
    blank_intervals = _merge_frame_intervals([_interval(x["event"]) for x in black])
    # Remove a duplicate pair only if both frames already belong to a blank run.
    covered_pairs = set()
    for interval in blank_intervals:
        covered_pairs.update(range(interval["start_frame"]+1, interval["end_frame_inclusive"]+1))
    remaining = []
    for e in duplicates:
        pairs = [i for i in range(e["start_frame"]+1, e["end_frame_inclusive"]+1) if i not in covered_pairs]
        for run in _runs(pairs):
            remaining.append(_interval(e,run[0]-1,run[-1],rows))
    return black, blank_intervals, duplicates, _merge_frame_intervals(remaining, adjacent=False), native_valid or grayscale


def research_preview(report):
    """Unvalidated appearance events are grouped, never counted as votes."""
    records = []
    persistent = []
    messages = {
        "relative_darkness": "Part of the recording appears very dark. Please review this section.",
        "near_black_frames": "Part of the recording appears very dark. Please review this section.",
        "sustained_darkness_candidate": "Part of the recording appears very dark. Please review this section.",
        "relative_brightness": "Part of the recording appears too bright. Please review this section.",
        "near_white_frames": "Part of the recording appears too bright. Please review this section.",
        "relative_contrast_loss": "Image contrast may be low. Please review.",
        "relative_detail_loss": "Image detail may be unclear. Please review.",
    }
    metadata = report.get("metadata", {})
    colour_derived = metadata.get("format") != "ARRAY" and metadata.get("decoder_profile") != "generic_8bit_MONOCHROME2"
    for scope, temporal in report.get("temporal_quality", {}).items():
        for e in temporal.get("events", []):
            if (e.get("validation_status") == "EXPERIMENTAL_UNVALIDATED" or scope == "unapproved_region"
                    or e.get("type") == "all_white_frames"
                    or colour_derived and e.get("type") in ("all_black_frames","exact_duplicate_sequence")):
                records.append({"scope": scope, "type": e.get("type"), "interval": _interval(e),
                                "proposed_message": messages.get(e.get("type")),
                                "source": f"temporal_quality.{scope}.events",
                                "supporting_measurements": e.get("supporting_measurements", {}),
                                "validation_status": e.get("validation_status")})
        for key in ("darkness_persistence", "brightness_persistence"):
            profile = temporal.get(key)
            if profile:
                persistent.append({"scope": scope, "type": key, "status": profile.get("status"),
                                   "source": f"temporal_quality.{scope}.{key}",
                                   "interpretation": "Describes sustained appearance even without a relative event; no defect-duration cutoff selected."})
    grouped = []
    valid = [e for e in records if isinstance(e["interval"]["start_frame"], int) and isinstance(e["interval"]["end_frame_inclusive"], int)]
    for e in sorted(valid, key=lambda x: (x["interval"]["start_frame"], x["interval"]["end_frame_inclusive"])):
        a, b = e["interval"]["start_frame"], e["interval"]["end_frame_inclusive"]
        if grouped and a <= grouped[-1]["interval"]["end_frame_inclusive"]:
            g = grouped[-1]
            g["evidence"].append(e)
            if b > g["interval"]["end_frame_inclusive"]:
                g["interval"]["end_frame_inclusive"] = b
                g["interval"]["end_s_exclusive"] = e["interval"]["end_s_exclusive"]
            i = g["interval"]
            i["duration_s"] = i["end_s_exclusive"]-i["start_s"] if i["start_s"] is not None and i["end_s_exclusive"] is not None else None
        else:
            grouped.append({"reason_code": "APPEARANCE_RESEARCH_CANDIDATE", "interval": dict(e["interval"]),
                            "evidence": [e], "nurse_alert_enabled": False})
    return {"schema_version": "1.0", "nurse_alerts_enabled": False, "grouped_events": grouped,
            "persistence_profiles": persistent,
            "limitations": ["Correlated and overlapping measurements are grouped, not independent votes.",
                            "Uniformly poor recordings can escape relative detectors; persistence profiles remain descriptive.",
                            "Unreviewed regions, anatomy, gain, compression and sampling affect appearance measurements.",
                            "No clinical label, cause, mandatory repeat or validated appearance threshold is established."]}


def recording_decision(report=None, *, protocol_applies=None, processing_failure=None):
    """Stable workflow API; the 10-second protocol requires explicit applicability.

    None resolves to effective_research_settings.recording_protocol_applies, then
    UNKNOWN. False means duration is descriptive only. Neither False nor UNKNOWN
    can emit a short-recording repeat. Explicit caller values must be bool/None.
    """
    report = report or {}
    if protocol_applies is None:
        protocol_applies = report.get("effective_research_settings", {}).get("recording_protocol_applies")
    invalid_protocol = protocol_applies is not None and type(protocol_applies) is not bool
    if invalid_protocol:
        processing_failure = {"type": "ValueError", "message": "recording_protocol_applies must be true, false or null"}
        protocol_applies = None
    checks, flags, notices = [], [], []
    def add(code, message, action, completed, value, evidence, interval=None, alert=True,
            intervals=None, limitations=None, notice=False, repeat=False):
        item = {"reason_code": code, "message": message, "action": action,
                "check_completed": completed, "measured_value": value,
                "interval": interval, "intervals": intervals or ([interval] if interval else []),
                "technical_evidence": evidence, "repeat_recommended": repeat,
                "limitations": limitations or ["Does not establish clinical adequacy, defect cause or anatomical completeness."]}
        checks.append(item)
        if notice: notices.append(item)
        elif alert: flags.append(item)
    error = report.get("error")
    issues = report.get("recording_integrity", {}).get("issues", [])
    confirmed = (error or {}).get("type") == "DecodingFailure" or any(
        i.get("kind") == "DECODE_ERROR" and i.get("evidence", {}).get("type") == "DecodingFailure" for i in issues)
    unavailable = processing_failure is not None or error is not None or report.get("status") in (None, "ERROR", "PARTIAL", "UNSUPPORTED")
    if confirmed and processing_failure is None:
        add("VIDEO_DECODING_FAILED", "Video decoding failed. Please check the recording.",
            "RECORDING_PROBLEM", True, None, {"error": error, "issues": issues},
            limitations=["Explicit decoder failure, not proof of corruption or a requirement to repeat."])
    elif unavailable:
        failure_type = (processing_failure or error or {}).get("type") if isinstance(processing_failure or error or {}, dict) else None
        failure_kind = ("TIMEOUT" if failure_type in ("TimeoutExpired", "TimeoutError") else
                        "UNSUPPORTED_INPUT" if report.get("status") == "UNSUPPORTED" else
                        "UNCONFIRMED_READ_FAILURE" if (error or {}).get("stage") == "read_decode" else
                        "PROCESSING_FAILURE")
        add("QC_UNAVAILABLE", "Automatic QC unavailable. Please check the recording.",
            "QC_UNAVAILABLE", False, None,
            {"failure_kind": failure_kind, "processing_failure": processing_failure, "error": error, "issues": issues},
            limitations=["Unsupported codec, software failure or ambiguous read termination is not confirmed corruption."])
    else:
        add("RECORDING_READ_COMPLETED", "Recording read successfully.", "NO_ACTIONABLE_ISSUE_DETECTED", True,
            report.get("recording_integrity", {}).get("decoded_frames"),
            {"timestamp_status": report.get("recording_integrity", {}).get("timestamp_status")}, alert=False)
    if not unavailable and not confirmed:
        black, blank_intervals, duplicate_sources, duplicate_intervals, native_supported = _pixel_observations(report)
        if blank_intervals:
            add("BLANK_IMAGES_DETECTED", "Blank images were detected. Please review this section.",
                "REVIEW_RECORDING", True, sum(e["end_frame_inclusive"]-e["start_frame"]+1 for e in blank_intervals),
                {"definition": "Every native decoded pixel is zero; reviewed-region observations require genuine grayscale input.",
                 "measurement_scopes": sorted({e["scope"] for e in black}), "source_events": black,
                 "units": "unique affected frames"},
                interval=blank_intervals[0] if len(blank_intervals)==1 else None, intervals=blank_intervals,
                limitations=["Pixel observation only; does not establish signal-loss cause or need to repeat.",
                             "Overlays or a nonzero black level can hide a blank imaging field; unreviewed masks cannot trigger this flag."])
        if duplicate_intervals:
            add("REPEATED_IMAGES_DETECTED", "Repeated images were detected. Please check playback.",
                "REVIEW_RECORDING", True, sum(e["end_frame_inclusive"]-e["start_frame"] for e in duplicate_intervals),
                {"definition": "Exact equality of consecutive full native decoded frames or caller-declared grayscale arrays.", "source_events": duplicate_sources,
                 "blank_overlap_suppressed": bool(blank_intervals), "units": "duplicate pairs outside blank intervals"},
                interval=duplicate_intervals[0] if len(duplicate_intervals)==1 else None, intervals=duplicate_intervals,
                limitations=["Does not distinguish acquisition freezing from encoding/export repetition.",
                             "Low motion alone never triggers this flag; changing overlays can hide a frozen imaging field."])
        if not native_supported:
            add("NATIVE_PIXEL_CHECK_UNAVAILABLE", "Some image checks are unavailable.", "QC_UNAVAILABLE", False,
                None, {"decoder_profile": report.get("metadata",{}).get("decoder_profile"),
                       "native_pixel_evidence_status":report.get("metadata",{}).get("native_pixel_observations",{}).get("status","ABSENT")},
                alert=False, notice=True,
                limitations=["Colour-derived grayscale cannot establish exact native black or duplicate frames.",
                             "Grayscale observations remain research evidence; no conversion-induced nurse flag is emitted."])
        region = report.get("measurement_region", {})
        if region.get("status") != "REVIEWED":
            add("IMAGE_REGION_UNAVAILABLE", "Imaging region could not be verified. Check the saved video and contact technical support if needed.", "QC_UNAVAILABLE", False,
                None, {"region_status": region.get("status", "UNKNOWN"), "region_evidence": region},
                alert=False, notice=True,
                limitations=["Noninterruptive availability notice, not a failed recording.",
                             "Full-frame checks remain available; unreviewed geometry cannot justify appearance alerts."])
    appearance_enabled = report.get('effective_research_settings', {}).get('appearance_review_enabled') is True and not unavailable and not confirmed
    if appearance_enabled:
        from .appearance import findings
        appearance_flags, assessment = findings(report)
        flags.extend(appearance_flags); checks.extend(appearance_flags)
        if assessment.get('status') == 'UNAVAILABLE':
            add('APPEARANCE_REVIEW_UNAVAILABLE', 'Some image checks are unavailable.', 'QC_UNAVAILABLE', False,
                None, {'reason':assessment.get('reason'),'region':assessment.get('region')}, alert=False, notice=True,
                limitations=['Opted-in appearance assessment unavailable; this is not a failed recording.'])
    evidence = duration_evidence(report)
    if unavailable or confirmed:
        evidence["reliable_for_decision"] = False
        evidence["reason"] = "Duration decision withheld because recording processing did not complete."
    if protocol_applies is not True:
        add("DURATION_PROTOCOL_NOT_APPLICABLE" if protocol_applies is False else "DURATION_PROTOCOL_UNSPECIFIED",
            "Duration measured without an applicable minimum-duration rule." if protocol_applies is False else "Minimum-duration protocol applicability is unknown.",
            "NO_ACTIONABLE_ISSUE_DETECTED", False, evidence.get("duration_s") or evidence.get("research_duration_s"),
            evidence, alert=False,
            limitations=["No short-recording alert is permitted without explicit protocol applicability.",
                         "Duration measurement and anatomical completeness remain separate assessments."])
    elif not evidence["reliable_for_decision"]:
        add("DURATION_UNAVAILABLE", "Recording duration could not be verified. Please check the recording.",
            "REVIEW_RECORDING", False, evidence.get("duration_s"), evidence, alert=not (unavailable or confirmed))
    elif evidence["duration_s"] < MINIMUM_SECONDS:
        duration = evidence["duration_s"]
        add("RECORDING_TOO_SHORT", "Recording is too short (minimum 10 seconds). Please repeat the sweep.",
            "RECORDING_PROBLEM", True, duration, evidence,
            {"start_frame":0,"end_frame_inclusive":report.get("recording_integrity",{}).get("decoded_frames",1)-1,
             "start_s": 0.0, "end_s_exclusive": duration, "duration_s":duration}, repeat=True,
            limitations=["Repeat recommendation derives only from the explicitly applicable 10-second acquisition protocol.",
                         "Does not assess required probe movement, clinical quality or anatomical completeness."])
    else:
        add("MINIMUM_DURATION_MET", "Recording meets the 10-second duration requirement.",
            "NO_ACTIONABLE_ISSUE_DETECTED", True, evidence["duration_s"], evidence, alert=False)
    if len(notices)>1:
        combined = dict(next((entry for entry in notices if entry['reason_code']=='IMAGE_REGION_UNAVAILABLE'),notices[0]))
        combined["technical_evidence"] = {"unavailable_checks":[{"reason_code":e["reason_code"],"evidence":e["technical_evidence"]} for e in notices]}
        combined["limitations"] = list(dict.fromkeys(x for e in notices for x in e["limitations"]))
        notices = [combined]
    priority = {"RECORDING_PROBLEM":0,"QC_UNAVAILABLE":1,"REVIEW_RECORDING":2,"NO_ACTIONABLE_ISSUE_DETECTED":3}
    flags.sort(key=lambda e:priority[e["action"]])
    status = flags[0]["action"] if flags else "NO_ACTIONABLE_ISSUE_DETECTED"
    return {"schema_version": "2.1" if appearance_enabled else "2.0", "status": status,
            "protocol": {**PROTOCOL,"applies":protocol_applies,"applicability_source":"explicit caller or QCConfig; never inferred from device/site"},
            "flags": flags, "notices":notices, "checks": checks, "appearance_alerts_enabled": appearance_enabled,
            "repeat_recommended": any(e["repeat_recommended"] for e in flags),
            "automatic_repeat_sweep": False, "clinical_adequacy": "NOT_ASSESSED",
            "interpretation": "Technical workflow only. No actionable issue is not proof of adequacy. Experimental appearance review requires explicit opt-in. No automatic retake."}
