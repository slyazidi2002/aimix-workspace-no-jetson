import React, { useState, useEffect } from 'react';
import { Info, Check, Upload, Loader2, Sparkles, X, ArrowLeft, ArrowRight, Trash2, Layers, AlertCircle, AlertTriangle, RefreshCw, Ruler, HelpCircle } from 'lucide-react';
import { FilePicker } from '@capawesome/capacitor-file-picker';
import { uploadSingleSweepToJetson, deleteSweepFromJetson, initPatientSessionOnJetson, checkJetsonConnection } from '../services/apiService';
import { readDicomOrderKey, sortByDicomOrder, fetchHeaderBytes } from '../services/dicomOrder';
import Chatbot from '../components/Chatbot';

import { Capacitor } from '@capacitor/core';
import { Filesystem, Directory } from '@capacitor/filesystem'; // Added Directory import

// Local copies of shared scans go to: Documents/AIMIX_Saved_Scans/<patientId>_<scanDate>/
const SCANS_ROOT = 'AIMIX_Saved_Scans';

// "Don't show again" for the batch upload message: lasts until the app session ends
const BATCH_INFO_HIDDEN_KEY = 'aimix_hide_batch_info';
const isBatchInfoHidden = () => {
  try { return sessionStorage.getItem(BATCH_INFO_HIDDEN_KEY) === '1'; } catch (e) { return false; }
};
const hideBatchInfoForSession = () => {
  try { sessionStorage.setItem(BATCH_INFO_HIDDEN_KEY, '1'); } catch (e) { /* ignore */ }
};

// Probe depth the nurse must set on the scanner before recording: 13 cm for the 6-sweep protocol, 15 cm for 10 sweeps.
// (The pixel size the AI assumes depends on this depth.)
const DEPTH_CM_BY_SWEEP_COUNT = { 6: 16, 10: 16 };

// A scan can be accepted although the quality check could not evaluate it (qc_uncertain). Shown in grey.
const isQcUncertain = (uploadResult, qualityOk, qcMessage) =>
  uploadResult?.qc_uncertain ?? (qualityOk && !!qcMessage);

// What a slot keeps from the upload response. `qc` is the dev7 recording check (state, badge, tone, messages,
// notices); null with the previous QC, which only sends quality_ok / qc_message / qc_uncertain.
const qcFieldsFrom = (uploadResult) => {
  const qualityOk = uploadResult?.quality_ok !== false;
  const qcMessage = uploadResult?.qc_message || null;
  return { qualityOk, qcMessage, qcUncertain: isQcUncertain(uploadResult, qualityOk, qcMessage), qc: uploadResult?.qc || null };
};

// Colour group of a saved slot: ok (soft green) / review (amber) / problem (red) / unavailable (grey)
export const qcToneOf = (fileData) => {
  if (!fileData) return null;
  if (fileData.qc?.tone) return fileData.qc.tone;
  if (fileData.qualityOk === false) return 'problem';
  if (fileData.qcUncertain) return 'unavailable';
  return 'ok';
};

// "Details" under a checked slot: the notices (what the check could not verify). Information only: not a
// warning or a reason to record again.
function QcDetails({ qc, isDarkMode, theme }) {
  const [open, setOpen] = useState(false);
  const notices = qc?.notices || [];
  if (notices.length === 0) return null;
  return (
    <div className="w-full mt-3" onClick={(e) => e.stopPropagation()}>
      <button
        type="button"
        onClick={(e) => { e.stopPropagation(); setOpen((v) => !v); }}
        className={`inline-flex items-center gap-1 text-xs font-bold ${theme.textSub}`}
      >
        <Info size={13} /> {open ? 'Hide details' : 'Details'}
      </button>
      {open && (
        <div className={`mt-2 text-left text-xs rounded-xl p-3 space-y-2 ${isDarkMode ? 'bg-gray-800/70 text-gray-300' : 'bg-white/80 text-gray-600'}`}>
          {notices.map((n, i) => (
            <p key={`n${i}`} className="leading-snug">{n}</p>
          ))}
        </div>
      )}
    </div>
  );
}

// One banner line for a set of just-added scans (counts per colour group)
const qcBannerNotes = (counts, what = 'scan(s)') => {
  const notes = [];
  if (counts.problem > 0) notes.push(`${counts.problem} ${what} need to be recorded again or replaced — tap to replace.`);
  if (counts.review > 0) notes.push(`${counts.review} ${what} need a check: please watch the video.`);
  if (counts.unavailable > 0) notes.push(`${counts.unavailable} ${what} could not be checked automatically. Please watch the video.`);
  return notes;
};

const blobToBase64 = (blob) => new Promise((resolve, reject) => {
  const reader = new FileReader();
  reader.onloadend = () => {
    const result = String(reader.result);
    resolve(result.slice(result.indexOf(',') + 1));
  };
  reader.onerror = reject;
  reader.readAsDataURL(blob);
});

export default function SweepScreen({
  theme,
  P,
  isDarkMode,
  selectedFiles,
  setSelectedFiles,
  sweepProgress,
  setSweepProgress,
  onCompute,
  onBack,
  sweepCount,
  setSweepCount,
  showError,
  patientId,
  scanDate,
  pendingShare,
  clearPendingShare
}) {
  const [isUploading, setIsUploading] = useState(false);
  // Slot whose upload + check is running now. null: none, or an operation not tied to one slot (the slot on
  // screen shows the spinner, as before); -1: a batch between two files (no spinner). Only the busy slot shows
  // the spinner, so a finished slot shows its result even while the batch goes on.
  const [busySlot, setBusySlot] = useState(null);
  const [batchProgress, setBatchProgress] = useState(null);   // { current, total, slot } during a (shared) batch
  const [activeSlot, setActiveSlot] = useState(0);
  const [showSweepHelp, setShowSweepHelp] = useState(false);
  const [banner, setBanner] = useState(null);
  const [isChatOpen, setIsChatOpen] = useState(false);
  const [showBatchInfo, setShowBatchInfo] = useState(false);
  const [dontShowBatchInfo, setDontShowBatchInfo] = useState(false);
  const depthCm = DEPTH_CM_BY_SWEEP_COUNT[sweepCount] ?? null;
  const [showDepthAlert, setShowDepthAlert] = useState(true); // shown every time this screen opens

  useEffect(() => {
    const recoveredCount = selectedFiles.filter((f) => f?.isRecovered).length;
    if (recoveredCount > 0) {
      const slotsWith = (tone) => selectedFiles.map((f, i) => (f?.isRecovered && qcToneOf(f) === tone ? i : -1)).filter((i) => i !== -1);
      const badSlots = slotsWith('problem');
      const reviewSlots = slotsWith('review');
      if (badSlots.length > 0 || reviewSlots.length > 0) {
        // Check results are recognised again after a restart: say so and jump to the first slot that needs action
        const parts = [];
        if (badSlots.length > 0) parts.push(`${badSlots.length} to record again or replace`);
        if (reviewSlots.length > 0) parts.push(`${reviewSlots.length} to check`);
        setBanner({ tone: 'warning', text: `We found ${recoveredCount} scans already saved on the AI device: ${parts.join(', ')}.` });
        setActiveSlot((badSlots.length > 0 ? badSlots : reviewSlots)[0]);
      } else {
        setBanner({ tone: 'info', text: `We found ${recoveredCount} scans already saved on the AI device.` });
        const firstEmpty = selectedFiles.findIndex((f) => f === null);
        if (firstEmpty !== -1) setActiveSlot(firstEmpty);
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const isValidScanFile = (name) => {
    const lower = name.toLowerCase();
    return lower.endsWith('.dcm') || lower.endsWith('.mp4') || lower.endsWith('.npz') || lower.endsWith('.npy');
  };

  const getExt = (name) => {
    const lower = (name || '').toLowerCase();
    return lower.includes('.') ? lower.split('.').pop() : '';
  };

  // All scans for one patient must be the same file type (all .mp4, or all .dcm, etc.).
  // excludeIndex = a slot that is being replaced, so it doesn't count as "existing".
  const matchesExistingFormat = (newName, excludeIndex = -1, files = selectedFiles) => {
    const firstExistingFile = files.find((f, i) => f && i !== excludeIndex);
    if (!firstExistingFile) return true;
    return getExt(firstExistingFile.name) === getExt(newName);
  };

  // Always work on an array of exactly sweepCount entries (null = empty slot)
  const padFiles = (files) => {
    const padded = [...files];
    while (padded.length < sweepCount) padded.push(null);
    return padded;
  };

  // Indexes of the slots that still need a scan, in order (e.g. [2, 3, 4] when scans 1 and 2 exist)
  const getEmptySlots = (files = selectedFiles) =>
    padFiles(files).map((f, i) => (f === null ? i : -1)).filter((i) => i !== -1);

  // Short label for a slot: V1..Vn for vertical, H1..Hn for horizontal
  const slotShortLabel = (slot) => {
    const half = Math.ceil(sweepCount / 2);
    return slot + 1 <= half ? `V${slot + 1}` : `H${slot + 1 - half}`;
  };

  // vscan names look like "video_000002_1790754871806.mp4": the 13-digit number is the
  // recording time in epoch milliseconds. Returns null if the name has no such timestamp.
  const getTimeFromName = (name) => {
    const m = (name || '').match(/(?:^|\D)(\d{13})(?:\D|$)/);
    const t = m ? Number(m[1]) : null;
    return t && t > 1e12 && t < 4e12 ? t : null;
  };

  // Android adds " (2)", " (3)"... when a file with the same name already exists.
  const COPY_SUFFIX = /\s\((\d+)\)(?=\.[^.]+$|$)/;
  const stripCopySuffix = (name) => (name || '').replace(COPY_SUFFIX, '');
  const getCopyNumber = (name) => {
    const m = (name || '').match(COPY_SUFFIX);
    return m ? Number(m[1]) : 0;
  };

  // Oldest first. Order of trust: timestamp inside the file name (vscan), then the file's
  // modified date, then the file name (numeric-aware, so "video_000002" < "video_000010").
  // On a tie, "name.mp4" goes before its copies "name (2).mp4", "name (3).mp4"...
  const sortChronologically = (items, getName, getTime) =>
    [...items].sort((a, b) => {
      const ta = getTime ? getTime(a) : null;
      const tb = getTime ? getTime(b) : null;
      if (ta && tb && ta !== tb) return ta - tb;
      const byName = stripCopySuffix(getName(a)).localeCompare(stripCopySuffix(getName(b)), undefined, { numeric: true, sensitivity: 'base' });
      if (byName !== 0) return byName;
      return getCopyNumber(getName(a)) - getCopyNumber(getName(b));
    });

  // Name order used as the last resort (numeric-aware; "name.dcm" before its copies "name (2).dcm")
  const compareNames = (a, b) => {
    const byName = stripCopySuffix(a).localeCompare(stripCopySuffix(b), undefined, { numeric: true, sensitivity: 'base' });
    return byName !== 0 ? byName : getCopyNumber(a) - getCopyNumber(b);
  };

  // DICOM batches: the file name says nothing reliable about the recording time, so the order comes from the
  // DICOM header (recording time, then InstanceNumber, then the file's modified date, then the name).
  // items: [{ item, name, getBlob, modifiedAt }] -> { sorted: [item...], basis: 'dicom' | 'file date' | 'name' }
  const orderDicomBatch = async (items) => {
    const entries = [];
    for (const it of items) {            // one file at a time: only the first MB of each is kept
      let key = {};
      try {
        key = await readDicomOrderKey(await it.getBlob());
      } catch (e) {
        console.warn(`DICOM order: could not read the header of ${it.name}:`, e);   // weaker criteria decide
      }
      entries.push({ ...it, key });
    }
    const { sorted, basis } = sortByDicomOrder(entries, compareNames);
    console.info('DICOM batch order (' + basis + '):', sorted.map((e) =>
      `${e.name} [${e.key.timeSource || 'no time'} ${e.key.time ?? '-'}, instance ${e.key.instanceNumber ?? '-'}]`));
    return { sorted: sorted.map((e) => e.item), basis };
  };

  // Shown when the DICOM headers could not decide the order of every scan
  const orderWarning = (basis) =>
    basis === 'file date'
      ? "The recording time inside these DICOM files couldn't tell some scans apart, so they were placed by file date. Please check that each step has the right scan."
      : basis === 'name'
        ? "The recording time inside these DICOM files couldn't tell some scans apart, so they were placed by file name. Please check that each step has the right scan."
        : null;

  // Only the START of a file (the DICOM header is in the first KB), for ordering a batch. Reading the whole
  // 40-60 MB scan just to sort it made batch ordering slow on the tablet; the upload reads the full file anyway.
  const headerBlobOf = async (fileData) => {
    if (fileData.blob) return fileData.blob.slice(0, 1 << 20);   // web: slicing a Blob reads nothing yet
    if (fileData.slice) return fileData.slice(0, 1 << 20);
    const nativePath = fileData.path || fileData.uri || fileData.webPath;
    if (!nativePath) throw new Error(`no path for ${fileData.name}`);
    const url = Capacitor.isNativePlatform() ? Capacitor.convertFileSrc(nativePath) : nativePath;
    const { blob, method } = await fetchHeaderBytes(url);
    console.info(`DICOM order: read the header of ${fileData.name} (${method}, ${blob.size} bytes)`);
    return blob;
  };

  // Same for a file shared from another app: try the start only, else read it the usual way
  const sharedHeaderBlob = async (uri, title) => {
    try {
      const { blob, method } = await fetchHeaderBytes(Capacitor.convertFileSrc(uri));
      console.info(`DICOM order: read the header of ${guessSharedName(uri, title)} (${method}, ${blob.size} bytes)`);
      return blob;
    } catch (e) {
      return await readSharedFile(uri, title);                 // e.g. content:// URIs the file server can't open
    }
  };

  // Checks a whole batch BEFORE uploading anything, so a bad file can't leave a half-uploaded batch.
  // Returns null if OK, or { title, message, detail } for showError.
  const checkBatchFiles = (names, files = selectedFiles) => {
    const invalid = names.find((n) => !isValidScanFile(n));
    if (invalid) {
      return { title: "That file doesn't look right", message: "Please choose only scan files from the Lumify app.", detail: `Rejected file: ${invalid}` };
    }
    if (new Set(names.map(getExt)).size > 1) {
      return { title: "Different file types", message: "All the scans you select must be the same type of file.", detail: `Types selected: ${[...new Set(names.map(getExt))].join(', ')}` };
    }
    if (!matchesExistingFormat(names[0], -1, files)) {
      return { title: "Different file type", message: "These files don't match your other scans. Please use the same type of file.", detail: `Format mismatch: ${names[0]}` };
    }
    return null;
  };

  // ---------- Resilience: AI device (Jetson) disconnects / restarts ----------
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const getErrorStatus = (e) => e?.response?.status ?? e?.status ?? null;
  const getErrorText = (e) => {
    let data = '';
    try { data = JSON.stringify(e?.response?.data ?? ''); } catch (_) { /* ignore */ }
    return `${e?.message || ''} ${e?.userMessage || ''} ${data}`;
  };
  // The device restarted and forgot which patient is active (backend answers 409 SESSION_*)
  const isSessionLostError = (e) =>
    /SESSION_(LOST|MISMATCH)/.test(getErrorText(e)) ||
    (getErrorStatus(e) === 409 && !/ALREADY_RUNNING/.test(getErrorText(e)));
  // No answer from the device, or it failed internally: worth trying again in a moment.
  // Only errors of the request to the device count (apiService marks them `fromDevice`); an error on the
  // tablet itself (reading the file, a plugin) has no HTTP status either, but is not a connection problem.
  const isNoAnswerError = (e) => !!e?.fromDevice && !e?.isLocal && [null, 0].includes(getErrorStatus(e));
  const isRetryableError = (e) => {
    if (!e?.fromDevice || e?.isLocal) return false;   // tablet-side problem: retrying won't help
    const status = getErrorStatus(e);
    return status === null || status === 0 || status >= 500;
  };
  const LOST_CONNECTION_MSG = "The on-device AI did not answer. Wait a few seconds and try again. If it keeps happening, close the app completely and open it again.";
  const DEVICE_FAILED_MSG = "The AI device had a problem saving this scan. Please wait a moment and try again.";
  const connectionMessage = (e) => {
    if (isSessionLostError(e) || isNoAnswerError(e)) return LOST_CONNECTION_MSG;
    if (isRetryableError(e)) return DEVICE_FAILED_MSG;            // the device answered with 5xx
    return null;
  };
  const tabletMessage = (fileName) =>
    `The tablet couldn't prepare ${fileName ? `"${fileName}"` : 'this scan'} for sending. Please try again. If it happens again, contact support.`;

  // The file picker reads each video's length and size on Android. A damaged or incomplete video (e.g. a copy that
  // was cut short) has none, and the picker fails with "Cannot parse null string" before the app gets any file.
  const pickScanFiles = async (multiple) => {
    try {
      return await FilePicker.pickFiles({ multiple, readData: false });
    } catch (error) {
      if (!String(error?.message || '').toLowerCase().includes('cancel')) {
        error.isLocal = true;
        error.pickFailed = true;
        error.multiple = multiple;
      }
      throw error;
    }
  };
  const pickFailedMessage = (e) => (e?.multiple
    ? "One of the selected videos is damaged or incomplete, so the tablet can't open it. No scans were added. Select the videos again without it, and export or record that scan again."
    : "This video is damaged or incomplete, so the tablet can't open it. Export or record the scan again.");

  // Nurse-facing text for an upload error, checked against reality: before saying "connection lost",
  // ask the device if it is reachable. If it answers, the problem was elsewhere (not the cable).
  const describeUploadError = async (e, fileName) => {
    const rejection = rejectionMessage(e, fileName);
    if (rejection) return rejection;
    if (e?.pickFailed) return pickFailedMessage(e);
    if (!e?.fromDevice) return tabletMessage(fileName);
    if (isNoAnswerError(e) && await checkJetsonConnection()) {
      return "The AI device is connected, but the scan couldn't be sent to it. Please try again. If it happens again, contact support.";
    }
    return connectionMessage(e) || "The AI device couldn't save this scan. Please try again.";
  };
  // "Technical details, for support": where the error came from, the HTTP status and the raw message
  const errorDetail = (e) =>
    `${e?.fromDevice ? 'AI device request' : 'Tablet (before sending)'} | HTTP ${getErrorStatus(e) ?? 'none'} | ${e?.name || 'Error'}: ${e?.message || String(e)}`;

  // The AI device refused a DICOM it cannot read (HTTP 422 "DICOM_UNREADABLE: <reason>"): a single image,
  // an unsupported pixel format, or a compression it has no decoder for. Retrying the same file won't help.
  const dicomReason = (e) => {
    const text = String(e?.detail || e?.response?.data?.detail || e?.message || '');
    const m = text.match(/DICOM_UNREADABLE:\s*(.*)/);
    return m ? m[1].trim() : null;
  };
  // HTTP 415 "UNSUPPORTED_FORMAT": a video container the phone cannot convert (only MP4 and DICOM are accepted)
  const isUnsupportedFormat = (e) =>
    /UNSUPPORTED_FORMAT/.test(String(e?.detail || e?.response?.data?.detail || e?.message || ''));
  const rejectionMessage = (e, fileName) => {
    if (isUnsupportedFormat(e)) {
      return `${fileName ? `"${fileName}"` : 'This file'} can't be used: only MP4 videos and DICOM recordings are accepted. Export the recording again as MP4.`;
    }
    const reason = dicomReason(e);
    if (reason === null) return null;
    const what = /single image/.test(reason)
      ? "it holds a single picture, not a scan recording"
      : "the AI device can't read this DICOM format";
    return `${fileName ? `"${fileName}"` : 'This file'} can't be used: ${what}. Export the recording again from the probe app (as a video recording), or record the scan again.`;
  };

  const mimeFor = (name, fallback) =>
    getExt(name) === 'dcm' ? 'application/dicom' : (fallback || 'video/mp4');

  // Upload one scan; if the device drops out or restarts, wait, re-register the patient session
  // (never clears anything) and try again. Safe to repeat: re-uploading a slot just overwrites it.
  const uploadSweepSafely = async (file, slot) => {
    const waits = [1500, 3000, 6000, 10000];
    for (let attempt = 0; ; attempt++) {
      try {
        return await uploadSingleSweepToJetson(file, patientId, slot);
      } catch (error) {
        const lost = isSessionLostError(error);
        if ((!lost && !isRetryableError(error)) || attempt >= waits.length) throw error;
        await sleep(waits[attempt]);
        try { await initPatientSessionOnJetson(patientId, scanDate, false); } catch (_) { /* still offline: next attempt */ }
      }
    }
  };

  const handleUploadSweep = async () => {
      try {
        setIsUploading(true);
        const result = await pickScanFiles(false);

        if (result.files[0]) {
          let newFile = result.files[0];

          if (newFile.webPath && !newFile.slice) {
            const response = await fetch(newFile.webPath);
            const blob = await response.blob();
            newFile = new File([blob], newFile.name, { type: mimeFor(newFile.name, newFile.mimeType) });
          }

          if (!isValidScanFile(newFile.name)) {
            showError("That file doesn't look right", "Please choose a scan video or scan file from the Lumify app.", `Rejected file: ${newFile.name}`);
            return;
          }

          if (!matchesExistingFormat(newFile.name, activeSlot)) {
            showError("Different file type", "This file doesn't match your other scans. Please use the same type of file.", `Format mismatch: ${newFile.name}`);
            return;
          }

          setBusySlot(activeSlot);
          const uploadResult = await uploadSweepSafely(newFile, activeSlot);
          const fields = qcFieldsFrom(uploadResult);

          const updatedFiles = [...selectedFiles];
          while (updatedFiles.length < sweepCount) updatedFiles.push(null);
          updatedFiles[activeSlot] = { name: newFile.name, ...fields };

          setSelectedFiles(updatedFiles);
          setSweepProgress(updatedFiles.filter(Boolean).length);

          // The slot itself shows the result; the banner only repeats what needs action
          const tone = qcToneOf(updatedFiles[activeSlot]);
          if (tone === 'problem') {
            setBanner({ tone: 'warning', text: `This scan needs to be recorded again or replaced. Tap it to replace.` });
          } else if (tone === 'review') {
            setBanner({ tone: 'warning', text: `Please watch this video before continuing.` });
          } else if (tone === 'unavailable') {
            setBanner({ tone: 'neutral', text: `This scan could not be checked automatically. Please watch the video.` });
          }
        }
      } catch (error) {
          if (!error.message?.toLowerCase().includes("cancel")) {
            showError(
              error.pickFailed ? "Video can't be opened" : dicomReason(error) !== null ? "This DICOM file can't be used" : "Couldn't add that scan",
              await describeUploadError(error),
              errorDetail(error)
            );
          }
      } finally {
          setIsUploading(false);
          setBusySlot(null);
      }
  };

  // Opens the "how batch upload works" message first; the picker opens when the user continues.
  const openBatchInfo = () => {
    if (isUploading) return;
    if (getEmptySlots().length === 0) return;
    if (isBatchInfoHidden()) {
      handleBatchUpload();
      return;
    }
    setDontShowBatchInfo(false);
    setShowBatchInfo(true);
  };

  // Partial batches allowed: the selected scans fill the NEXT empty steps, oldest scan first.
  const handleBatchUpload = async () => {
    setShowBatchInfo(false);
    const emptySlots = getEmptySlots();
    if (emptySlots.length === 0) return;

    let savedCount = 0;
    let totalCount = 0;
    let currentName = null;   // file being uploaded when an error happens (named in the message)
    try {
      setIsUploading(true);
      setBanner(null);
      const result = await pickScanFiles(true);
      if (!result.files || result.files.length === 0) return;

      // Never upload more scans than there are steps left
      if (result.files.length > emptySlots.length) {
        showError(
          "Too many scans selected",
          `Only ${emptySlots.length} scan${emptySlots.length > 1 ? 's are' : ' is'} still needed. Please select ${emptySlots.length} or fewer.`,
          `You selected ${result.files.length} files, but only ${emptySlots.length} slot(s) are empty.`
        );
        return;
      }

      const formatProblem = checkBatchFiles(result.files.map((f) => f.name || ''));
      if (formatProblem) {
        showError(formatProblem.title, formatProblem.message, formatProblem.detail);
        return;
      }

      totalCount = result.files.length;
      let sortedFiles;
      let orderNote = null;
      if (getExt(result.files[0].name) === 'dcm' && result.files.length > 1) {
        const { sorted, basis } = await orderDicomBatch(result.files.map((f) => ({
          item: f, name: f.name || '', modifiedAt: f.modifiedAt || null, getBlob: () => headerBlobOf(f),
        })));
        sortedFiles = sorted;
        orderNote = orderWarning(basis);
      } else {
        // Videos: timestamp in the file name (Vscan), else the file's modified date, else the name
        sortedFiles = sortChronologically(result.files, (f) => f.name || '', (f) => getTimeFromName(f.name) || f.modifiedAt);
      }
      let currentFiles = padFiles(selectedFiles);
      const counts = { problem: 0, review: 0, unavailable: 0, ok: 0 };

      let position = 0;
      for (const fileData of sortedFiles) {
        const targetIndex = currentFiles.findIndex((f) => f === null);
        if (targetIndex === -1) break;

        // Go to the step being filled now: it shows the spinner until its check is done
        position += 1;
        setBusySlot(targetIndex);
        setBatchProgress({ current: position, total: sortedFiles.length, slot: targetIndex });
        setActiveSlot(targetIndex);

        let actualFile = fileData;
        currentName = fileData.name;   // named in the message if reading it on the tablet fails
        if (fileData.webPath && !fileData.slice) {
          const response = await fetch(fileData.webPath);
          const blob = await response.blob();
          actualFile = new File([blob], fileData.name, { type: mimeFor(fileData.name, fileData.mimeType) });
        }

        currentName = actualFile.name;
        const uploadResult = await uploadSweepSafely(actualFile, targetIndex);
        if (!uploadResult || uploadResult.error) throw new Error(`Failed to save "${actualFile.name}".`);

        currentFiles[targetIndex] = { name: actualFile.name, ...qcFieldsFrom(uploadResult) };
        counts[qcToneOf(currentFiles[targetIndex])] += 1;
        savedCount += 1;
        setSelectedFiles([...currentFiles]);
        setSweepProgress(currentFiles.filter(Boolean).length);

        // Its check is done: no spinner on it any more (its dot takes its colour) until the next file starts
        setBusySlot(-1);
      }
      // Batch finished: go to the next empty step, or stay on the last scan when every step is filled
      const nextEmptyAfter = currentFiles.findIndex((f) => f === null);
      if (nextEmptyAfter !== -1 && savedCount > 0) setActiveSlot(nextEmptyAfter);
      const notes = qcBannerNotes(counts);
      if (orderNote) notes.push(orderNote);
      if (notes.length) setBanner({ tone: counts.problem > 0 || counts.review > 0 || orderNote ? 'warning' : 'neutral', text: notes.join(' ') });
    } catch (error) {
      if (!error.message?.toLowerCase().includes("cancel")) {
        const progressNote = totalCount > 0
          ? (savedCount > 0
              ? `${savedCount} of ${totalCount} scans were saved. Once the connection is back, run Batch Upload again for the rest.`
              : "No scans were saved.")
          : "";
        showError(
          error.pickFailed ? "Video can't be opened" : dicomReason(error) !== null ? "A DICOM file can't be used" : "Batch interrupted",
          `${await describeUploadError(error, currentName)} ${progressNote}`.trim(),
          errorDetail(error)
        );
      }
    } finally {
      setIsUploading(false);
      setBusySlot(null);
      setBatchProgress(null);
    }
  };

  const handleUndoSweep = async (e) => {
    e.stopPropagation();
    if (isUploading) return;   // a batch may still be running: finished slots are visible but not removable yet
    const fileToRemove = selectedFiles[activeSlot];
    if (!fileToRemove) return;

    try {
        setIsUploading(true);
        try {
          await deleteSweepFromJetson(patientId, fileToRemove.name, activeSlot);
        } catch (deleteError) {
          if (isSessionLostError(deleteError)) {
            // The device forgot the active patient (it restarted) but the scan may still be on its disk:
            // re-register the session (clear = false, nothing is wiped) and delete it for real.
            await initPatientSessionOnJetson(patientId, scanDate, false);
            try {
              await deleteSweepFromJetson(patientId, fileToRemove.name, activeSlot);
            } catch (retryError) {
              // 404 = the device has no record of this slot any more: nothing left to delete
              if (getErrorStatus(retryError) !== 404) throw retryError;
            }
          } else if (getErrorStatus(deleteError) !== 404) {
            throw deleteError;   // no connection / other error: keep the slot and tell the user
          }
          // 404 on the first try also means "the device doesn't have it": just empty the slot here
        }

        const updatedFiles = [...selectedFiles];
        updatedFiles[activeSlot] = null;
        setSelectedFiles(updatedFiles);
        setSweepProgress(updatedFiles.filter(Boolean).length);
    } catch (error) {
        showError("Couldn't remove that scan", connectionMessage(error) || "Please try again.", errorDetail(error));
    } finally {
        setIsUploading(false);
    }
  };

  // --- HARD CANCEL LOGIC (Wipes the server & local cache completely) ---
  const handleCancelAndBack = async () => {
    if (isUploading) return;

    if (sweepProgress > 0) {
      const confirmed = window.confirm("This will permanently delete all uploaded scans for this patient. Are you sure you want to cancel?");
      if (!confirmed) return;

      try {
        setIsUploading(true);
        // Explicitly pass true to wipe the backend folder
        await initPatientSessionOnJetson(patientId, scanDate, true);
      } catch (err) {
        console.error("Failed to clear backend session", err);
        const leaveAnyway = window.confirm("Couldn't reach the AI device to delete the uploaded scans. Leave anyway? (The scans may stay on the device until this patient is started again.)");
        if (!leaveAnyway) { setIsUploading(false); return; }
      } finally {
        setIsUploading(false);
      }
    }

    setSelectedFiles([]);
    setSweepProgress(0);
    setActiveSlot(0);

    // Clear the recovery cache
    localStorage.removeItem('activePatientId');
    localStorage.removeItem('activeScanDate');
    localStorage.removeItem('activeSweepCount');

    if (onBack) onBack();
  };

  // Name we expect for a shared file (used for sorting before reading, and for the File name)
  const guessSharedName = (uri, title) => {
    const fromUri = decodeURIComponent(uri).split('/').pop().split('?')[0];
    const guessed = title && isValidScanFile(title) ? title : fromUri;
    return isValidScanFile(guessed) ? guessed : `shared_scan_${Date.now()}.mp4`;
  };

  const readSharedFile = async (uri, title) => {
    let blob;
    try {
      const res = await fetch(Capacitor.convertFileSrc(uri));
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      blob = await res.blob();
    } catch (e) {
      const { data } = await Filesystem.readFile({ path: uri });
      blob = await (await fetch(`data:video/mp4;base64,${data}`)).blob();
    }
    const name = guessSharedName(uri, title);
    return new File([blob], name, { type: getExt(name) === 'dcm' ? 'application/dicom' : (blob.type || 'video/mp4') });
  };

  // Folder name = patient ID + scan date, e.g. "P123_2026-10-05"
  const getScanFolder = () => `${patientId}_${scanDate}`.replace(/[^a-zA-Z0-9\-_]/g, '_');

  // Saves a permanent copy of a shared scan on the tablet.
  // Tries Documents first, then the app's external folder (no storage permission needed).
  // Returns true if a copy was saved.
  const saveCopyOnTablet = async (file, sourceUri, slotIndex) => {
    const folderPath = `${SCANS_ROOT}/${getScanFolder()}`;
    const safeName = file.name.replace(/[^a-zA-Z0-9.\-_]/g, '_');
    const filePath = `${folderPath}/slot${slotIndex + 1}_${safeName}`;

    for (const directory of [Directory.Documents, Directory.External]) {
      try {
        await Filesystem.mkdir({ path: folderPath, directory, recursive: true }).catch(() => {});

        // Cheap native copy first (no big base64 string in JS memory)
        try {
          await Filesystem.copy({ from: sourceUri, to: filePath, toDirectory: directory });
          return true;
        } catch (copyErr) { /* fall back to writing the bytes we already hold */ }

        await Filesystem.writeFile({
          path: filePath,
          data: await blobToBase64(file),
          directory,
          recursive: true,
        });
        return true;
      } catch (e) {
        console.warn(`Local save failed in ${directory}:`, e);
      }
    }
    return false;
  };

  // Dynamic slot finder: Prioritizes the active slot if it's empty or bad,
  // then finds the first empty slot, then finds the first bad slot.
  const getTargetSlot = (files) => {
    const currentFiles = padFiles(files);
    if (!currentFiles[activeSlot] || currentFiles[activeSlot].qualityOk === false) return activeSlot;
    const emptyIdx = currentFiles.findIndex((f) => f === null);
    if (emptyIdx !== -1) return emptyIdx;
    return currentFiles.findIndex((f) => f && f.qualityOk === false);
  };

  const isFull = getTargetSlot(selectedFiles) === -1;

  // Shared scans: one file behaves as before (fills the active/empty slot or replaces a bad scan).
  // Several files = a batch: they fill the next empty steps in chronological order.
  const emptySlots = getEmptySlots(selectedFiles);
  const shareCount = pendingShare ? pendingShare.length : 0;
  const isShareBatch = shareCount > 1;
  const shareTooMany = isShareBatch ? shareCount > emptySlots.length : isFull;

  const handleConfirmShare = async () => {
    if (!pendingShare || pendingShare.length === 0 || isUploading) return;
    const itemsToProcess = [...pendingShare];
    const isBatchShare = itemsToProcess.length > 1;

    // Never add more scans than there are steps left (checked before anything is uploaded)
    if (isBatchShare && itemsToProcess.length > getEmptySlots(selectedFiles).length) {
      clearPendingShare();
      showError(
        "Too many scans shared",
        `Only ${getEmptySlots(selectedFiles).length} scan(s) are still needed. Please share ${getEmptySlots(selectedFiles).length} or fewer.`,
        `You shared ${itemsToProcess.length} files.`
      );
      return;
    }
    clearPendingShare();

    const savedSourceUris = []; // temp files that are safe to delete (we have a local copy)
    let currentFiles = padFiles(selectedFiles);
    const counts = { problem: 0, review: 0, unavailable: 0, ok: 0 };
    let localSaveFailed = 0;
    let currentName = null;

    try {
      setIsUploading(true);
      setBanner(null);

      // Sort chronologically BEFORE uploading, then read one file at a time (only one scan in memory at once).
      // Videos: by the timestamp in the file name. DICOM: by the recording time inside each file (each file is
      // read once here for its header and dropped, then read again for the upload).
      let sorted;
      let orderNote = null;
      if (isBatchShare && getExt(guessSharedName(itemsToProcess[0].uri, itemsToProcess[0].title)) === 'dcm') {
        const res = await orderDicomBatch(itemsToProcess.map((x) => ({
          item: x, name: guessSharedName(x.uri, x.title), modifiedAt: null,
          getBlob: () => sharedHeaderBlob(x.uri, x.title),
        })));
        sorted = res.sorted;
        orderNote = orderWarning(res.basis);
      } else {
        sorted = sortChronologically(itemsToProcess, (x) => guessSharedName(x.uri, x.title), (x) => getTimeFromName(guessSharedName(x.uri, x.title)));
      }

      if (isBatchShare) {
        const formatProblem = checkBatchFiles(sorted.map((x) => guessSharedName(x.uri, x.title)), currentFiles);
        if (formatProblem) {
          showError(formatProblem.title, formatProblem.message, formatProblem.detail);
          return;
        }
      }

      let position = 0;
      let doneCount = 0;
      for (const share of sorted) {
        const targetIndex = isBatchShare ? currentFiles.findIndex((f) => f === null) : getTargetSlot(currentFiles);
        if (isBatchShare && targetIndex !== -1) {
          // As in Batch Upload: go to the step being filled; the spinner is only on it
          position += 1;
          setBusySlot(targetIndex);
          setBatchProgress({ current: position, total: sorted.length, slot: targetIndex });
          setActiveSlot(targetIndex);
        }
        if (targetIndex === -1) {
          showError("Not enough space", "All slots are filled with good scans. Remove some to add more.", "");
          break;
        }

        const fileObj = await readSharedFile(share.uri, share.title);

        if (!isValidScanFile(fileObj.name)) {
          const err = new Error(`Invalid scan file: ${fileObj.name}`);
          err.userMessage = "That file doesn't look like a scan. Please share a scan file from the Lumify app.";
          throw err;
        }
        if (!matchesExistingFormat(fileObj.name, targetIndex, currentFiles)) {
          const err = new Error(`File format mismatch for: ${fileObj.name}`);
          err.userMessage = "This file doesn't match your other scans. Please use the same type of file for every scan.";
          throw err;
        }

        // 1. Save a copy on the tablet FIRST, so the file is never lost if the upload fails
        const saved = await saveCopyOnTablet(fileObj, share.uri, targetIndex);
        if (saved) savedSourceUris.push(share.uri); else localSaveFailed += 1;

        // 2. Upload to Jetson
        currentName = fileObj.name;
        const uploadResult = await uploadSweepSafely(fileObj, targetIndex);
        const fields = qcFieldsFrom(uploadResult);
        const qualityOk = fields.qualityOk;

        // 3. Fill the slot (empty or replacing a bad scan). Stay on this screen: no auto-advance.
        currentFiles[targetIndex] = { name: fileObj.name, ...fields };
        counts[qcToneOf(currentFiles[targetIndex])] += 1;
        setSelectedFiles([...currentFiles]);
        setSweepProgress(currentFiles.filter(Boolean).length);

        doneCount += 1;
        if (isBatchShare) {
          // Batch: this scan's check is done (no spinner on it) until the next file starts
          setBusySlot(-1);
        } else if (!qualityOk) {
          // Single shared scan: stay here (user presses Next), only jump if it needs a retake
          setActiveSlot(targetIndex);
        }
      }

      if (isBatchShare && doneCount > 0) {
        // Shared batch finished: go to the next empty step, or stay on the last scan when all are filled
        const nextEmptyAfter = currentFiles.findIndex((f) => f === null);
        if (nextEmptyAfter !== -1) setActiveSlot(nextEmptyAfter);
      }
      const notes = qcBannerNotes(counts, 'shared scan(s)');
      if (localSaveFailed > 0) notes.push(`${localSaveFailed} scan(s) were uploaded, but a copy couldn't be saved on the tablet.`);
      if (orderNote) notes.push(orderNote);
      if (notes.length) setBanner({ tone: counts.problem > 0 || counts.review > 0 || localSaveFailed > 0 || orderNote ? 'warning' : 'neutral', text: notes.join(' ') });

    } catch (error) {
      showError(
        dicomReason(error) !== null ? "This DICOM file can't be used" : "Couldn't add shared scan",
        error.userMessage || await describeUploadError(error, currentName),
        errorDetail(error)
      );
    } finally {
      setIsUploading(false);
      setBusySlot(null);
      setBatchProgress(null);
      // Clean up temp native files, but only the ones we already have a saved copy of
      for (const uri of savedSourceUris) {
        await Filesystem.deleteFile({ path: uri }).catch(() => {});
      }
    }
  };

  // --- CURRENT STEP LOGIC ---
  const halfCount = Math.ceil(sweepCount / 2);
  const currentNum = activeSlot + 1;
  const isVertical = currentNum <= halfCount;
  const displayNumber = isVertical ? currentNum : currentNum - halfCount;
  const displayLabel = isVertical ? `Vertical scan ${displayNumber} (V${displayNumber})` : `Horizontal scan ${displayNumber} (H${displayNumber})`;

  const slotLabel = (slot) => {
    const n = slot + 1;
    return n <= halfCount ? `Vertical scan ${n} (V${n})` : `Horizontal scan ${n - halfCount} (H${n - halfCount})`;
  };

  const currentFileData = selectedFiles[activeSlot];
  const isCompleted = !!currentFileData;
  const isBad = isCompleted && currentFileData.qualityOk === false;
  const canRetake = isBad && !isUploading;
  const isUncertain = isCompleted && !isBad && !!currentFileData.qcUncertain;   // saved, but quality could not be checked
  const qc = isCompleted ? currentFileData.qc : null;                          // dev7 check result (null: previous QC)
  const isReview = isCompleted && !isBad && !isUncertain && qc?.tone === 'review';   // saved, please watch it
  const qcMessages = qc ? (qc.messages || []) : (currentFileData?.qcMessage ? [currentFileData.qcMessage] : []);
  // Spinner only on the slot being uploaded/checked; operations without a slot (delete, clear) keep it on the
  // slot on screen, as before
  const showSpinner = isUploading && (busySlot === null || busySlot === activeSlot);

  return (
    <>
      <div className="p-4 flex-grow flex flex-col overflow-y-auto mt-2">

        {/* HEADER */}
        <div className="flex justify-between items-center mb-4">
          <div>
            <h2 className={`text-2xl font-black ${theme.textMain}`}>{displayLabel}</h2>
            <p className={`${theme.textSub} text-sm font-medium mt-1`}>Step {currentNum} of {sweepCount} • {sweepProgress} saved</p>
            {depthCm && (
              <button
                type="button"
                onClick={() => setShowDepthAlert(true)}
                className={`mt-2 inline-flex items-center gap-1.5 text-xs font-black px-2.5 py-1 rounded-full ${isDarkMode ? 'bg-amber-900/40 text-amber-200' : 'bg-amber-100 text-amber-900'}`}
              >
                <Ruler size={13} /> Depth: {depthCm} cm
              </button>
            )}
          </div>
          <button
            onClick={() => setShowSweepHelp(true)}
            className={`flex items-center justify-center p-2.5 rounded-full transition-colors ${isDarkMode ? 'bg-blue-900/30 text-blue-400' : 'bg-blue-50 text-blue-600'}`}
          >
            <Info size={22} />
          </button>
        </div>

        {batchProgress && (
          <div className={`flex items-center gap-3 p-3 rounded-xl text-sm font-semibold mb-3 ${isDarkMode ? 'bg-gray-800 text-gray-200' : 'bg-gray-50 text-gray-700'}`}>
            <Loader2 size={16} className="animate-spin shrink-0" />
            <p className="flex-1">Adding scan {batchProgress.current} of {batchProgress.total}: {slotLabel(batchProgress.slot)}. Each scan is checked after it is saved.</p>
          </div>
        )}

        {banner && (
          <div className={`flex items-start gap-3 p-4 rounded-xl text-sm font-medium mb-4 ${banner.tone === 'warning' ? (isDarkMode ? 'bg-amber-900/30 text-amber-200' : 'bg-amber-50 text-amber-800') : banner.tone === 'neutral' ? (isDarkMode ? 'bg-gray-700/60 text-gray-200' : 'bg-gray-100 text-gray-700') : (isDarkMode ? 'bg-blue-900/30 text-blue-200' : 'bg-blue-50 text-blue-800')}`}>
            <AlertCircle size={18} className="shrink-0 mt-0.5" />
            <p className="flex-1">{banner.text}</p>
            <button onClick={() => setBanner(null)} className="shrink-0 opacity-70 hover:opacity-100"><X size={16} /></button>
          </div>
        )}

        {/* MAIN FOCUSED SCAN AREA */}
        <div className={`flex-1 flex flex-col items-center justify-center ${theme.bgCard} p-6 rounded-3xl ${theme.cardShadow} border ${isDarkMode ? 'border-gray-800' : 'border-gray-100'}`}>

          {/* Specific Instructional Image (Uncropped, Object Contain) */}
          <div className="w-full max-w-[250px] max-h-[180px] bg-transparent rounded-2xl overflow-hidden mb-8 flex justify-center items-center">
             <img
               src={sweepCount === 10 ? `/sweep_step_${currentNum}.png` : `/6sweep_step_${currentNum}.png`}
               alt={`How to do ${displayLabel}`}
               className="w-full h-full object-contain mix-blend-multiply dark:mix-blend-normal"
               onError={(e) => {
                 e.currentTarget.onerror = null;
                 e.currentTarget.src = sweepCount === 10 ? '/how_to_sweep_10.png' : '/how_to_sweep.png';
               }}
             />
          </div>

          {/* THE BIG UPLOAD SLOT */}
          <div
            onClick={(!isCompleted && !isUploading) || canRetake ? handleUploadSweep : undefined}
            className={`w-full relative py-8 px-4 rounded-3xl flex flex-col items-center justify-center gap-2 transition-all duration-300 text-center ${
              isBad
                ? `${isDarkMode ? 'bg-red-900/20 border-red-700' : 'bg-red-50 border-red-300'} border-2 ${canRetake ? 'cursor-pointer hover:shadow-md' : 'opacity-80 cursor-not-allowed'}`
                : isUncertain
                  ? `${isDarkMode ? 'bg-gray-700/40 border-gray-500' : 'bg-gray-100 border-gray-300'} border-2`
                : isReview
                  ? `${isDarkMode ? 'bg-amber-900/20 border-amber-600' : 'bg-amber-50 border-amber-300'} border-2`
                : isCompleted
                  ? `${isDarkMode ? 'bg-emerald-900/20 border-emerald-700' : 'bg-emerald-50 border-emerald-300'} border-2`
                  : `${P.bgLight} border-2${P.borderMain} border-dashed cursor-pointer hover:scale-[1.02] hover:shadow-lg`
            }`}
          >
            {showSpinner ? (
               <>
                 <Loader2 size={36} className={`${P.textMain} animate-spin`} />
                 <span className={`font-bold text-lg ${P.textMain}`}>Processing…</span>
               </>
            ) : isBad ? (
               <>
                 <button onClick={handleUndoSweep} className={`absolute top-3 right-3 p-2 rounded-full ${isDarkMode ? 'bg-gray-700' : 'bg-white'} shadow-sm text-gray-500`}><X size={16}/></button>
                 <AlertTriangle size={36} className="text-red-600 mb-1" />
                 <span className="font-black text-xl text-red-700">{qc?.badge || 'Low Quality'}</span>

                 {qcMessages.map((m, i) => (
                   <p key={i} className="text-xs font-semibold text-red-700/80 mt-2 px-2 leading-snug">{m}</p>
                 ))}

                 {canRetake && (
                   <span className="flex items-center gap-1 text-sm font-bold text-red-600 mt-2">
                     <RefreshCw size={14} /> {qc ? 'Tap to replace' : 'Tap to retake'}
                   </span>
                 )}
                 {qc && <QcDetails qc={qc} isDarkMode={isDarkMode} theme={theme} />}
               </>
            ) : isUncertain ? (
               <>
                 <button onClick={handleUndoSweep} className={`absolute top-3 right-3 p-2 rounded-full ${isDarkMode ? 'bg-gray-700' : 'bg-white'} shadow-sm text-gray-500`}><X size={16}/></button>
                 <HelpCircle size={40} className={`${isDarkMode ? 'text-gray-300' : 'text-gray-500'} mb-1`} strokeWidth={2.5} />
                 <span className={`font-black text-xl ${isDarkMode ? 'text-gray-200' : 'text-gray-700'}`}>Scan Saved</span>
                 <span className={`text-sm font-bold ${isDarkMode ? 'text-gray-300' : 'text-gray-600'}`}>{qc?.badge || 'Quality not checked'}</span>
                 {qcMessages.map((m, i) => (
                   <p key={i} className={`text-xs font-semibold mt-2 px-2 leading-snug ${theme.textSub}`}>{m}</p>
                 ))}
                 {activeSlot < sweepCount - 1 && (
                    <span className={`text-sm font-bold mt-2 ${isDarkMode ? 'text-gray-300' : 'text-gray-600'}`}>Tap "Next" to continue</span>
                 )}
               </>
            ) : isReview ? (
               <>
                 <button onClick={handleUndoSweep} className={`absolute top-3 right-3 p-2 rounded-full ${isDarkMode ? 'bg-gray-700' : 'bg-white'} shadow-sm text-gray-500`}><X size={16}/></button>
                 <AlertCircle size={38} className={`${isDarkMode ? 'text-amber-300' : 'text-amber-600'} mb-1`} strokeWidth={2.5} />
                 <span className={`font-black text-xl ${isDarkMode ? 'text-amber-200' : 'text-amber-800'}`}>Scan Saved</span>
                 <span className={`text-sm font-bold ${isDarkMode ? 'text-amber-200' : 'text-amber-800'}`}>{qc.badge}</span>
                 {qcMessages.map((m, i) => (
                   <p key={i} className={`text-xs font-semibold mt-2 px-2 leading-snug ${isDarkMode ? 'text-amber-200/80' : 'text-amber-800/80'}`}>{m}</p>
                 ))}
                 <QcDetails qc={qc} isDarkMode={isDarkMode} theme={theme} />
                 {activeSlot < sweepCount - 1 && (
                    <span className={`text-sm font-bold mt-2 ${isDarkMode ? 'text-amber-200' : 'text-amber-800'}`}>Tap "Next" to continue</span>
                 )}
               </>
            ) : isCompleted ? (
               <>
                 <button onClick={handleUndoSweep} className={`absolute top-3 right-3 p-2 rounded-full ${isDarkMode ? 'bg-gray-700' : 'bg-white'} shadow-sm text-gray-500`}><X size={16}/></button>
                 <Check size={40} className="text-emerald-600 mb-1" strokeWidth={3} />
                 <span className="font-black text-xl text-emerald-700">Scan Saved</span>
                 {qc && (
                   <>
                     {/* Soft green outline pill: "nothing found", not a quality pass */}
                     <span className={`inline-flex items-center gap-1 text-sm font-bold px-3 py-1 rounded-full border ${isDarkMode ? 'border-emerald-600 text-emerald-300' : 'border-emerald-300 text-emerald-700 bg-white/60'}`}>
                       <Check size={14} strokeWidth={2.5} /> {qc.badge}
                     </span>
                     {qc.detail && <p className={`text-xs font-medium mt-1 px-2 leading-snug ${theme.textSub}`}>{qc.detail}</p>}
                     <QcDetails qc={qc} isDarkMode={isDarkMode} theme={theme} />
                   </>
                 )}

                 {activeSlot < sweepCount - 1 && (
                    <span className="text-sm font-bold text-emerald-700/80 mt-2">Tap "Next" to continue</span>
                 )}
               </>
            ) : (
               <>
                 <Upload size={36} className={`${P.textMain} opacity-90 mb-1`} />
                 <span className={`font-black text-xl ${P.textMain}`}>Add scan file</span>
                 <span className={`text-sm font-semibold ${theme.textSub}`}>Tap here to select</span>
               </>
            )}
          </div>
        </div>
      </div>

      {/* BOTTOM NAVIGATION & PROGRESS */}
      <div className={`p-5 ${theme.bgCard} shrink-0 rounded-t-3xl ${theme.footerShadow} flex flex-col gap-5 z-10`}>

        {/* PROGRESS DOTS */}
        <div className="flex justify-center items-center gap-1.5 px-4">
          {Array.from({ length: sweepCount }).map((_, i) => (
            <button
              key={i}
              onClick={() => setActiveSlot(i)}
              className={`h-2 flex-1 rounded-full transition-all ${
                activeSlot === i
                  ? `${P.bgMain} ${busySlot === i ? 'animate-pulse' : ''}`
                  : busySlot === i
                  ? `${P.bgMain} opacity-50 animate-pulse`
                  : selectedFiles[i]
                    ? ({ problem: 'bg-red-400', review: 'bg-amber-400', unavailable: 'bg-gray-400' }[qcToneOf(selectedFiles[i])] || 'bg-emerald-400')
                    : (isDarkMode ? 'bg-gray-700' : 'bg-gray-200')
              }`}
            />
          ))}
        </div>

        {/* NAVIGATION BUTTONS */}
        <div className="flex justify-between items-center gap-3">
          <button
             onClick={() => setActiveSlot(Math.max(0, activeSlot - 1))}
             disabled={activeSlot === 0 || isUploading}
             className={`flex-1 py-4 rounded-2xl font-bold flex items-center justify-center gap-2 ${activeSlot === 0 ? 'opacity-30' : isDarkMode ? 'bg-gray-800' : 'bg-gray-100'} ${theme.textMain}`}
          >
             <ArrowLeft size={20}/> Prev
          </button>

          {sweepProgress < sweepCount ? (
             <button
               onClick={() => setActiveSlot(Math.min(sweepCount - 1, activeSlot + 1))}
               disabled={activeSlot === sweepCount - 1 || isUploading}
               className={`flex-[1.5] py-4 rounded-2xl font-bold flex items-center justify-center gap-2 ${
                 isCompleted && activeSlot < sweepCount - 1
                   ? 'bg-emerald-600 text-white shadow-md active:scale-95'
                   : `${activeSlot === sweepCount - 1 ? 'opacity-30' : isDarkMode ? 'bg-gray-800' : 'bg-gray-100'} ${theme.textMain}`
               }`}
             >
                Next <ArrowRight size={20}/>
             </button>
          ) : (
             <button
               onClick={onCompute}
               disabled={isUploading}
               className={`flex-[2] ${P.bgBadge} text-white font-bold py-4 rounded-2xl shadow-sm active:scale-95 transition-all flex items-center justify-center gap-2 text-lg animate-in zoom-in duration-300`}
             >
               <Sparkles size={20} /> Analyze
             </button>
          )}
        </div>

        {/* EXTRA OPTIONS */}
        <div className="flex justify-between px-2 pt-1 border-t border-gray-200 dark:border-gray-800">

           <button onClick={handleCancelAndBack} disabled={isUploading} className={`py-2 flex items-center gap-1.5 text-xs font-bold ${theme.textSub}`}>
             {sweepProgress > 0 ? <><Trash2 size={14} /> Clear scans & Cancel</> : <><ArrowLeft size={14} /> Cancel</>}
           </button>

           {emptySlots.length > 0 && (
             <button onClick={openBatchInfo} disabled={isUploading} className={`py-2 flex items-center gap-1.5 text-xs font-bold ${P.textMain}`}>
                <Layers size={14} /> Batch Upload{sweepProgress > 0 ? ` (${emptySlots.length} left)` : ''}
             </button>
           )}
        </div>

      </div>

      {/* DEPTH ALERT: shown when the scan screen opens */}
      {showDepthAlert && depthCm && (
        <div className="fixed inset-0 z-[115] bg-black/70 backdrop-blur-sm flex items-center justify-center p-5 animate-in fade-in duration-200">
          <div className={`${theme.bgCard} rounded-3xl w-full max-w-md overflow-hidden flex flex-col shadow-2xl border-l-8 border-amber-500`}>
            <div className="p-6 flex flex-col items-center text-center gap-3">
              <div className={`w-14 h-14 rounded-full flex items-center justify-center ${isDarkMode ? 'bg-amber-900/40 text-amber-200' : 'bg-amber-100 text-amber-700'}`}>
                <Ruler size={30} strokeWidth={2.5} />
              </div>
              <h3 className={`font-black text-xl ${theme.textMain}`}>Set the scan depth to</h3>
              <p className={`text-5xl font-black ${isDarkMode ? 'text-amber-200' : 'text-amber-700'}`}>{depthCm} cm</p>
              <p className={`text-sm font-semibold leading-relaxed ${theme.textMain}`}>
                Before recording, set the depth on the probe app to <b>{depthCm} cm</b> for this {sweepCount}-scan exam. A different depth gives wrong measurements.
              </p>
            </div>
            <div className="p-5 pt-0">
              <button
                type="button"
                onClick={() => setShowDepthAlert(false)}
                className={`w-full py-4 rounded-xl font-bold text-white ${P.bgMain} active:scale-95`}
              >
                Got it
              </button>
            </div>
          </div>
        </div>
      )}

      {showSweepHelp && (
        <div className="fixed inset-0 z-[100] bg-black/80 backdrop-blur-sm flex items-center justify-center p-5 animate-in fade-in duration-200">
          <div className={`${theme.bgCard} rounded-3xl w-full max-w-md overflow-hidden flex flex-col shadow-2xl scale-in-center`}>
            <div className={`flex justify-between items-center p-5 border-b ${isDarkMode ? 'border-gray-700' : 'border-gray-100'}`}>
              <h3 className={`font-bold text-lg ${theme.textMain} flex items-center gap-2`}><Info size={20} className={P.textMain}/> How to scan</h3>
              <button onClick={() => setShowSweepHelp(false)} className={`p-2 rounded-full ${isDarkMode ? 'hover:bg-gray-700' : 'hover:bg-gray-100'} transition-colors`}><X size={24} className={theme.textSub}/></button>
            </div>
            <div className={`p-4 ${isDarkMode ? 'bg-gray-900' : 'bg-gray-50'}`}>
              <img src={sweepCount === 10 ? "/how_to_sweep_10.png" : "/how_to_sweep.png"} alt="How to scan" className="w-full h-auto rounded-xl object-contain border border-black/10 shadow-sm" />
            </div>
            <div className="p-5">
              <button onClick={() => setShowSweepHelp(false)} className={`w-full py-4 rounded-xl font-bold ${P.bgMain} text-white`}>Got it</button>
            </div>
          </div>
        </div>
      )}

      {/* BATCH UPLOAD EXPLANATION */}
      {showBatchInfo && (
        <div className="fixed inset-0 z-[105] bg-black/70 backdrop-blur-sm flex items-center justify-center p-5 animate-in fade-in duration-200">
          <div className={`${theme.bgCard} rounded-3xl w-full max-w-md overflow-hidden flex flex-col shadow-2xl`}>
            <div className="p-6 flex flex-col gap-4">
              <div className="flex items-center gap-3">
                <Layers size={28} className={P.textMain} />
                <h3 className={`font-black text-xl ${theme.textMain}`}>How batch upload works</h3>
              </div>
              <ul className={`text-sm font-medium flex flex-col gap-2.5 ${theme.textMain}`}>
                <li>• <b>{emptySlots.length}</b> scan{emptySlots.length > 1 ? 's are' : ' is'} still needed, starting at <b>{slotShortLabel(emptySlots[0])}</b>. Select up to {emptySlots.length}; you can add fewer now and the rest later.</li>
                <li>• The scans are placed in the order they were recorded (oldest first): the oldest goes to {slotShortLabel(emptySlots[0])}, the next one to the following empty step, and so on.</li>
                <li>• Select only scans of this patient, all of the same file type.</li>
              </ul>
              <label className={`flex items-center gap-2 text-sm font-semibold cursor-pointer ${theme.textSub}`}>
                <input
                  type="checkbox"
                  checked={dontShowBatchInfo}
                  onChange={(e) => setDontShowBatchInfo(e.target.checked)}
                  className="w-5 h-5"
                />
                Don't show this again
              </label>
            </div>
            <div className="p-5 pt-0 flex gap-3">
              <button onClick={() => setShowBatchInfo(false)} className={`flex-1 py-4 rounded-xl font-bold ${isDarkMode ? 'bg-gray-700' : 'bg-gray-100'} ${theme.textMain}`}>Cancel</button>
              <button
                onClick={() => { if (dontShowBatchInfo) hideBatchInfoForSession(); handleBatchUpload(); }}
                className={`flex-[1.5] py-4 rounded-xl font-bold text-white ${P.bgMain} active:scale-95`}
              >
                Choose scans
              </button>
            </div>
          </div>
        </div>
      )}

      {/* SHARE CONFIRMATION POPUP (scan shared from the probe app) */}
      {pendingShare && pendingShare.length > 0 && (
        <div className="fixed inset-0 z-[110] bg-black/70 backdrop-blur-sm flex items-center justify-center p-5 animate-in fade-in duration-200">
          <div className={`${theme.bgCard} rounded-3xl w-full max-w-md overflow-hidden flex flex-col shadow-2xl`}>
            <div className="p-6 flex flex-col items-center text-center gap-3">
              <Upload size={32} className={P.textMain} />
              <h3 className={`font-black text-xl ${theme.textMain}`}>
                {pendingShare.length > 1 ? `Add ${pendingShare.length} scans to patient?` : 'Add this scan to patient?'}
              </h3>

              <div className={`w-full rounded-2xl py-4 px-3 ${P.bgLight} ${isDarkMode ? 'bg-emerald-900/20' : ''}`}>
                <p className={`text-xs font-bold uppercase tracking-wide ${theme.textSub}`}>Patient ID</p>
                <p className={`text-2xl font-black break-all ${isDarkMode ? 'text-emerald-300' : P.textDark}`}>{patientId}</p>
              </div>

              {isShareBatch && shareTooMany ? (
                <p className="text-sm font-bold text-red-600 mt-2">
                  You shared {shareCount} scans but only {emptySlots.length} {emptySlots.length === 1 ? 'step is' : 'steps are'} still empty. Please share {emptySlots.length} or fewer.
                </p>
              ) : isShareBatch ? (
                <p className={`text-sm font-bold mt-2 ${theme.textMain}`}>
                  They will be added oldest first to the next empty steps, starting at {slotShortLabel(emptySlots[0])}.
                </p>
              ) : isFull ? (
                <p className="text-sm font-bold text-red-600 mt-2">All slots have good scans. Remove one first to replace it.</p>
              ) : (
                <p className={`text-sm font-bold mt-2 ${theme.textMain}`}>
                  They will automatically overwrite any Low Quality scans or fill empty slots.
                </p>
              )}
            </div>

            <div className="p-5 pt-0 flex gap-3">
              <button
                onClick={clearPendingShare}
                disabled={isUploading}
                className={`flex-1 py-4 rounded-xl font-bold ${isDarkMode ? 'bg-gray-700' : 'bg-gray-100'} ${theme.textMain}`}
              >
                Cancel
              </button>
              <button
                onClick={handleConfirmShare}
                disabled={isUploading || shareTooMany}
                className={`flex-[1.5] py-4 rounded-xl font-bold text-white ${P.bgMain} ${(isUploading || shareTooMany) ? 'opacity-40' : 'active:scale-95'}`}
              >
                Yes, add {pendingShare.length > 1 ? 'scans' : 'scan'}
              </button>
            </div>
          </div>
        </div>
      )}

      {!isUploading && (
          <Chatbot
            isOpen={isChatOpen}
            onClose={() => setIsChatOpen(!isChatOpen)}
            aiReportData={null}
            theme={theme}
            P={P}
            isDarkMode={isDarkMode}
            bottomOffset="bottom-48"
            patientId={patientId}
            scanDate={scanDate}
            currentScreen="sweep"       // <-- ADDED
            activeSweep={displayLabel}  // <-- ADDED
          />
      )}
    </>
  );
}