import React, { useState, useEffect } from 'react';
import { Info, Check, Upload, Loader2, Sparkles, X, ArrowLeft, ArrowRight, Trash2, Layers, AlertCircle, AlertTriangle, RefreshCw } from 'lucide-react';
import { FilePicker } from '@capawesome/capacitor-file-picker';
import { uploadSingleSweepToJetson, deleteSweepFromJetson, initPatientSessionOnJetson } from '../services/apiService';
import Chatbot from '../components/Chatbot';

import { Capacitor } from '@capacitor/core';
import { Filesystem, Directory } from '@capacitor/filesystem'; // Added Directory import

// Local copies of shared scans go to: Documents/AIMIX_Saved_Scans/<patientId>_<scanDate>/
const SCANS_ROOT = 'AIMIX_Saved_Scans';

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
  const [activeSlot, setActiveSlot] = useState(0);
  const [showSweepHelp, setShowSweepHelp] = useState(false);
  const [banner, setBanner] = useState(null);
  const [isChatOpen, setIsChatOpen] = useState(false);

  useEffect(() => {
    const recoveredCount = selectedFiles.filter((f) => f?.isRecovered).length;
    if (recoveredCount > 0) {
      setBanner({ tone: 'info', text: `We found ${recoveredCount} scans already saved on the AI device.` });
      const firstEmpty = selectedFiles.findIndex((f) => f === null);
      if (firstEmpty !== -1) setActiveSlot(firstEmpty);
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

  const handleUploadSweep = async () => {
      try {
        setIsUploading(true);
        const result = await FilePicker.pickFiles({ multiple: false, readData: false });

        if (result.files[0]) {
          let newFile = result.files[0];

          if (newFile.webPath && !newFile.slice) {
            const response = await fetch(newFile.webPath);
            const blob = await response.blob();
            newFile = new File([blob], newFile.name, { type: newFile.mimeType || 'video/mp4' });
          }

          if (!isValidScanFile(newFile.name)) {
            showError("That file doesn't look right", "Please choose a scan video or scan file from the Lumify app.", `Rejected file: ${newFile.name}`);
            return;
          }

          if (!matchesExistingFormat(newFile.name, activeSlot)) {
            showError("Different file type", "This file doesn't match your other scans. Please use the same type of file.", `Format mismatch: ${newFile.name}`);
            return;
          }

          const uploadResult = await uploadSingleSweepToJetson(newFile, patientId, activeSlot);
          const qualityOk = uploadResult?.quality_ok !== false;

          const qcMessage = uploadResult?.qc_message || null;

          const updatedFiles = [...selectedFiles];
          while (updatedFiles.length < sweepCount) updatedFiles.push(null);
          updatedFiles[activeSlot] = { name: newFile.name, qualityOk, qcMessage };

          setSelectedFiles(updatedFiles);
          setSweepProgress(updatedFiles.filter(Boolean).length);

          if (!qualityOk) {
            setBanner({ tone: 'warning', text: `Scan came back low quality. Tap it to retake.` });
          }
        }
      } catch (error) {
          if (!error.message?.toLowerCase().includes("cancel")) {
            showError("Couldn't add that scan", "Please try again. Make sure the tablet is still connected to the AI device.", error.message);
          }
      } finally {
          setIsUploading(false);
      }
  };

  const handleBatchUpload = async () => {
    try {
      setIsUploading(true);
      setBanner(null);
      const result = await FilePicker.pickFiles({ multiple: true, readData: false });

      if (result.files && result.files.length > 0) {
        if (result.files.length !== sweepCount) {
          showError("Incorrect number of scans", `Please select exactly ${sweepCount} scan files.`, `You selected ${result.files.length} files.`);
          setIsUploading(false);
          return;
        }
        const sortedFiles = [...result.files].sort((a, b) => (a.name || '').localeCompare(b.name || ''));
        let currentFiles = [...selectedFiles];
        while (currentFiles.length < sweepCount) currentFiles.push(null);
        let badCount = 0;

        for (const fileData of sortedFiles) {
          const targetIndex = currentFiles.findIndex((f) => f === null);
          if (targetIndex === -1) break;

          let actualFile = fileData;
          if (fileData.webPath && !fileData.slice) {
            const response = await fetch(fileData.webPath);
            const blob = await response.blob();
            actualFile = new File([blob], fileData.name, { type: fileData.mimeType || 'video/mp4' });
          }

          if (!isValidScanFile(actualFile.name) || !matchesExistingFormat(actualFile.name)) {
            throw new Error(`The file "${actualFile.name}" is not valid.`);
          }

          const uploadResult = await uploadSingleSweepToJetson(actualFile, patientId, targetIndex);
          if (!uploadResult || uploadResult.error) throw new Error(`Failed to save "${actualFile.name}".`);

          const qualityOk = uploadResult?.quality_ok !== false;
          const qcMessage = uploadResult?.qc_message || null;

          if (!qualityOk) badCount += 1;

          currentFiles[targetIndex] = { name: actualFile.name, qualityOk, qcMessage };
          setSelectedFiles([...currentFiles]);
          setSweepProgress(currentFiles.filter(Boolean).length);
        }
        if (badCount > 0) setBanner({ tone: 'warning', text: `${badCount} scan(s) low quality — tap to retake.` });
      }
    } catch (error) {
      if (!error.message?.toLowerCase().includes("cancel")) showError("Batch failed", "An error occurred.", error.message);
    } finally {
      setIsUploading(false);
    }
  };

  const handleUndoSweep = async (e) => {
    e.stopPropagation();
    const fileToRemove = selectedFiles[activeSlot];
    if (!fileToRemove) return;

    try {
        setIsUploading(true);
        await deleteSweepFromJetson(patientId, fileToRemove.name, activeSlot);

        const updatedFiles = [...selectedFiles];
        updatedFiles[activeSlot] = null;
        setSelectedFiles(updatedFiles);
        setSweepProgress(updatedFiles.filter(Boolean).length);
    } catch (error) {
        showError("Couldn't remove that scan", "Please try again.", error.message);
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
    return new File([blob], guessSharedName(uri, title), { type: blob.type || 'video/mp4' });
  };

  // Always work on an array of exactly sweepCount entries (null = empty slot)
  const padFiles = (files) => {
    const padded = [...files];
    while (padded.length < sweepCount) padded.push(null);
    return padded;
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

  const handleConfirmShare = async () => {
    if (!pendingShare || pendingShare.length === 0 || isUploading) return;
    const itemsToProcess = [...pendingShare];
    clearPendingShare();

    const savedSourceUris = []; // temp files that are safe to delete (we have a local copy)
    let currentFiles = padFiles(selectedFiles);
    let badCount = 0;
    let localSaveFailed = 0;

    try {
      setIsUploading(true);
      setBanner(null);

      // Sort chronologically by file name BEFORE reading, then read one file at a time
      // (keeps only one video in memory at once)
      const sorted = [...itemsToProcess].sort((a, b) =>
        guessSharedName(a.uri, a.title).localeCompare(guessSharedName(b.uri, b.title))
      );

      for (const share of sorted) {
        const targetIndex = getTargetSlot(currentFiles);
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
        const uploadResult = await uploadSingleSweepToJetson(fileObj, patientId, targetIndex);
        const qualityOk = uploadResult?.quality_ok !== false;
        if (!qualityOk) badCount += 1;

        // 3. Fill the slot (empty or replacing a bad scan). Stay on this screen: no auto-advance.
        currentFiles[targetIndex] = { name: fileObj.name, qualityOk, qcMessage: uploadResult?.qc_message || null };
        setSelectedFiles([...currentFiles]);
        setSweepProgress(currentFiles.filter(Boolean).length);

        // Only jump to a slot if it needs a retake, so the red card is visible
        if (!qualityOk) setActiveSlot(targetIndex);
      }

      const notes = [];
      if (badCount > 0) notes.push(`${badCount} shared scan(s) low quality — tap to retake.`);
      if (localSaveFailed > 0) notes.push(`${localSaveFailed} scan(s) were uploaded, but a copy couldn't be saved on the tablet.`);
      if (notes.length) setBanner({ tone: 'warning', text: notes.join(' ') });

    } catch (error) {
      showError(
        "Couldn't add shared scan",
        error.userMessage || "Check the AI device connection and try sharing again.",
        error.message
      );
    } finally {
      setIsUploading(false);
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

  return (
    <>
      <div className="p-4 flex-grow flex flex-col overflow-y-auto mt-2">

        {/* HEADER */}
        <div className="flex justify-between items-center mb-4">
          <div>
            <h2 className={`text-2xl font-black ${theme.textMain}`}>{displayLabel}</h2>
            <p className={`${theme.textSub} text-sm font-medium mt-1`}>Step {currentNum} of {sweepCount} • {sweepProgress} saved</p>
          </div>
          <button
            onClick={() => setShowSweepHelp(true)}
            className={`flex items-center justify-center p-2.5 rounded-full transition-colors ${isDarkMode ? 'bg-blue-900/30 text-blue-400' : 'bg-blue-50 text-blue-600'}`}
          >
            <Info size={22} />
          </button>
        </div>

        {banner && (
          <div className={`flex items-start gap-3 p-4 rounded-xl text-sm font-medium mb-4 ${banner.tone === 'warning' ? (isDarkMode ? 'bg-amber-900/30 text-amber-200' : 'bg-amber-50 text-amber-800') : (isDarkMode ? 'bg-blue-900/30 text-blue-200' : 'bg-blue-50 text-blue-800')}`}>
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
                : isCompleted
                  ? `${isDarkMode ? 'bg-emerald-900/20 border-emerald-700' : 'bg-emerald-50 border-emerald-300'} border-2`
                  : `${P.bgLight} border-2${P.borderMain} border-dashed cursor-pointer hover:scale-[1.02] hover:shadow-lg`
            }`}
          >
            {isUploading ? (
               <>
                 <Loader2 size={36} className={`${P.textMain} animate-spin`} />
                 <span className={`font-bold text-lg ${P.textMain}`}>Processing…</span>
               </>
            ) : isBad ? (
               <>
                 <button onClick={handleUndoSweep} className={`absolute top-3 right-3 p-2 rounded-full ${isDarkMode ? 'bg-gray-700' : 'bg-white'} shadow-sm text-gray-500`}><X size={16}/></button>
                 <AlertTriangle size={36} className="text-red-600 mb-1" />
                 <span className="font-black text-xl text-red-700">Low Quality</span>

                 {currentFileData.qcMessage && (
                   <p className="text-xs font-semibold text-red-700/80 mt-3 mb-1 px-2 leading-snug">
                     {currentFileData.qcMessage}
                   </p>
                 )}

                 {canRetake && <span className="flex items-center gap-1 text-sm font-bold text-red-600 mt-2"><RefreshCw size={14} /> Tap to retake</span>}
               </>
            ) : isCompleted ? (
               <>
                 <button onClick={handleUndoSweep} className={`absolute top-3 right-3 p-2 rounded-full ${isDarkMode ? 'bg-gray-700' : 'bg-white'} shadow-sm text-gray-500`}><X size={16}/></button>
                 <Check size={40} className="text-emerald-600 mb-1" strokeWidth={3} />
                 <span className="font-black text-xl text-emerald-700">Scan Saved</span>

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
                  ? P.bgMain
                  : selectedFiles[i]
                    ? (selectedFiles[i].qualityOk === false ? 'bg-red-400' : 'bg-emerald-400')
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

           {sweepProgress === 0 && (
             <button onClick={handleBatchUpload} disabled={isUploading} className={`py-2 flex items-center gap-1.5 text-xs font-bold ${P.textMain}`}>
                <Layers size={14} /> Batch Upload
             </button>
           )}
        </div>

      </div>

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

              {isFull ? (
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
                disabled={isUploading || isFull}
                className={`flex-[1.5] py-4 rounded-xl font-bold text-white ${P.bgMain} ${(isUploading || isFull) ? 'opacity-40' : 'active:scale-95'}`}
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