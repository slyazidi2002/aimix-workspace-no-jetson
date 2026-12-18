import React, { useState, useEffect, useRef } from 'react';
import { SendIntent } from 'send-intent';

import { StatusBar } from '@capacitor/status-bar';
import { computePatientSweeps, checkJetsonConnection, checkUploadedSweeps, initPatientSessionOnJetson, fetchOverview } from './services/apiService';
import { savePatientReport, updatePatientOverview } from './services/dbService';
import { AlertTriangle, ChevronDown, ChevronUp, X } from 'lucide-react';

import Header from './components/Header';
import Chatbot from './components/Chatbot';
import IntakeScreen from './screens/IntakeScreen';
import SweepScreen from './screens/SweepScreen';
import ComputingScreen from './screens/ComputingScreen';
import ReportScreen from './screens/ReportScreen';
import HistoryScreen from './screens/HistoryScreen';

const FLOW_STEPS = {
  intake: { number: 1, label: 'Patient details' },
  sweep: { number: 2, label: 'Add ultrasound scans' },
  computing: { number: 3, label: 'Analyzing scans' },
  report: { number: 4, label: 'Results' },
};

// A slot found on the AI device after a restart, with the check result the device kept for it
// (check_sweeps "qc": state bad / uncertain / ok + the dev7 display). No entry: shown as before (saved, no result).
const recoveredSlot = (result, idxStr) => {
  const q = result.qc?.[idxStr];
  return {
    name: result.slots[idxStr],
    isRecovered: true,
    qualityOk: q?.state !== 'bad',
    qcMessage: q?.message || null,
    qcUncertain: q?.state === 'uncertain',
    qc: q?.display || null,
  };
};

export default function App() {

  const [currentScreen, setCurrentScreen] = useState('intake');
  const [isDarkMode, setIsDarkMode] = useState(false);

  const [patientId, setPatientId] = useState('');
  const [scanDate, setScanDate] = useState(new Date().toISOString().split('T')[0]);
  const [patientAge, setPatientAge] = useState('');
  const [lmp, setLmp] = useState('');
  const [fundusHeight, setFundusHeight] = useState('');
  const [weight, setWeight] = useState('');
  const [height, setHeight] = useState('');
  const [bmi, setBmi] = useState('');
  const [edd, setEdd] = useState('');
  const [selectedFiles, setSelectedFiles] = useState([]);
  const [sweepProgress, setSweepProgress] = useState(0);
  const [aiReportData, setAiReportData] = useState(null);
  const [isChatOpen, setIsChatOpen] = useState(false);
  const [isJetsonConnected, setIsJetsonConnected] = useState(false);
  const [isViewingHistory, setIsViewingHistory] = useState(false);
  const [sweepCount, setSweepCount] = useState(6);

  const [errorModal, setErrorModal] = useState({ isOpen: false, title: '', userMessage: '', devDetails: '' });
  const [showDevDetails, setShowDevDetails] = useState(false);

  //share sweep
  const [pendingShare, setPendingShare] = useState(null);
  const [recoveryDone, setRecoveryDone] = useState(false);
  const lastSharedUriRef = useRef(null);

  useEffect(() => {
    const check = async (force = false) => {
      try {
        const result = await SendIntent.checkSendIntentReceived();

        // SweepScreen expects an ARRAY of { uri, title }: the main file plus any extra files
        // from a multi-file share (additionalItems).
        const items = [];
        const pushItem = (it) => {
          const u = typeof it === 'string' ? it : (it?.url || it?.value);
          if (u) items.push({ uri: u, title: (typeof it === 'object' && it?.title) || '' });
        };
        pushItem(result);
        (result?.additionalItems || []).forEach(pushItem);

        if (items.length === 0) {
          // A share arrived but the plugin found no file in it (no ClipData / no URI)
          showError("Couldn't read the shared file", "The scan file didn't come through. Please try sharing it again.", JSON.stringify(result));
          return;
        }
        const key = items.map((i) => i.uri).join('|');
        if (!force && key === lastSharedUriRef.current) return; // avoid re-prompting on resume
        lastSharedUriRef.current = key;
        setPendingShare(items);
      } catch (e) {
        // "No processing needed" just means the app was opened normally (not via Share)
        const msg = String(e?.message || e);
        if (!msg.includes('No processing needed')) {
          console.warn('SendIntent failed:', e);
          showError("Couldn't read the shared file", "The scan file didn't come through. Please try sharing it again.", msg);
        }
      }
    };
    check();
    const onSend = () => check(true);
    window.addEventListener('sendIntentReceived', onSend);
    return () => window.removeEventListener('sendIntentReceived', onSend);
  }, []);

  // Shared while no patient sweep session is open
  useEffect(() => {
    if (!pendingShare || !recoveryDone) return;
    if (currentScreen !== 'sweep') {
      showError("No patient scan in progress", "Start a patient's scan first, then share the file again.", `Shared while on: ${currentScreen}`);
      setPendingShare(null);
    }
  }, [pendingShare, recoveryDone, currentScreen]);

  const showError = (title, userMessage, devDetails) => {
    setShowDevDetails(false);
    setErrorModal({ isOpen: true, title, userMessage, devDetails: String(devDetails ?? '') });
  };

  useEffect(() => {
    const handleWindowError = (message, source, lineno, colno, error) => {
      showError("Something went wrong", "The app ran into a problem. Please try again.", `${message}\nLine: ${lineno}\nStack: ${error?.stack || 'N/A'}`);
      return false;
    };
    const handlePromiseRejection = (event) => {
      showError("Something went wrong", "A background task didn't finish.", String(event.reason));
    };

    window.onerror = handleWindowError;
    window.addEventListener('unhandledrejection', handlePromiseRejection);

    return () => {
      window.onerror = null;
      window.removeEventListener('unhandledrejection', handlePromiseRejection);
    };
  }, []);

  useEffect(() => {
    if (fundusHeight) {
      const heightInCm = parseFloat(fundusHeight);
      setSweepCount(heightInCm >= 25 ? 10 : 6);
    } else {
      setSweepCount(6);
    }
  }, [fundusHeight]);

  useEffect(() => {
    const w = parseFloat(weight);
    const h = parseFloat(height);
    if (w > 0 && h > 0) {
      const heightInMeters = h / 100;
      setBmi((w / (heightInMeters * heightInMeters)).toFixed(1));
    } else {
      setBmi('');
    }
  }, [weight, height]);

  useEffect(() => {
    const pingJetson = async () => {
      const status = await checkJetsonConnection();
      setIsJetsonConnected(status);
    };
    pingJetson();
    const intervalId = setInterval(pingJetson, 5000);
    return () => clearInterval(intervalId);
  }, []);

  useEffect(() => {
    const updateStatusBar = async () => {
      try {
        const barColor = isDarkMode ? '#1f2937' : '#064e3b';
        await StatusBar.setBackgroundColor({ color: barColor });
      } catch (e) { }
    };
    updateStatusBar();
  }, [isDarkMode]);

  // --- RECOVERY LOGIC ---
  useEffect(() => {
    const recoverSession = async () => {
      try {
        const savedPatientId = localStorage.getItem('activePatientId');
        const savedScanDate = localStorage.getItem('activeScanDate');
        const savedSweepCount = localStorage.getItem('activeSweepCount');
        if (!savedPatientId || !savedScanDate) return;

        setPatientId(savedPatientId);
        setScanDate(savedScanDate);

        const countToUse = savedSweepCount ? parseInt(savedSweepCount, 10) : 6;
        setSweepCount(countToUse);

        const result = await checkUploadedSweeps(savedPatientId, savedScanDate);

        if (result && result.count > 0 && result.slots) {
          // Reconstruct the array placing files precisely in their correct index slots
          const recoveredFiles = new Array(countToUse).fill(null);
          Object.keys(result.slots).forEach((idxStr) => {
            const idx = parseInt(idxStr, 10);
            if (idx < countToUse) {
              recoveredFiles[idx] = recoveredSlot(result, idxStr);
            }
          });

          setSelectedFiles(recoveredFiles);
          setSweepProgress(result.count);
          setCurrentScreen('sweep');
        }
      } finally {
        setRecoveryDone(true); // lets the pending-share guard run
      }
    };
    recoverSession();
  }, []);

  const handleCompute = async () => {
    if (!selectedFiles || selectedFiles.length === 0) return;
    setCurrentScreen('computing');

    try {
      const finalData = await computePatientSweeps(patientId, scanDate);

      localStorage.removeItem('activePatientId');
      localStorage.removeItem('activeScanDate');
      localStorage.removeItem('activeSweepCount');

      setAiReportData(finalData);
      setCurrentScreen('report');
    } catch (error) {
      const status = await checkJetsonConnection();
      setIsJetsonConnected(status);
      showError("Analysis failed", "The AI device couldn't finish analyzing these scans.", error.message);
      setAiReportData(null);
      setCurrentScreen('sweep');
    }
  };

const handleStartSweeps = async () => {
    if (!patientId || patientId.trim() === "") {
      showError("Missing patient ID", "Please enter a Hospital ID before starting the scan.");
      return;
    }

    try {
       // 1. Initialize session WITHOUT clearing it
       await initPatientSessionOnJetson(patientId, scanDate, false);

       // 2. Check if sweeps already exist for this ID/Date combo
       const result = await checkUploadedSweeps(patientId, scanDate);

       if (result && result.count > 0 && result.slots) {
         // Reconstruct the array placing files precisely in their correct index slots
         const recoveredFiles = new Array(sweepCount).fill(null);
         Object.keys(result.slots).forEach((idxStr) => {
           const idx = parseInt(idxStr, 10);
           if (idx < sweepCount) {
             recoveredFiles[idx] = recoveredSlot(result, idxStr);
           }
         });

         setSelectedFiles(recoveredFiles);
         setSweepProgress(result.count);
       } else {
         // Clean slate if nothing existed
         setSelectedFiles([]);
         setSweepProgress(0);
       }
    } catch (e) {
       console.error("Session init failed", e);
    }

    localStorage.setItem('activePatientId', patientId);
    localStorage.setItem('activeScanDate', scanDate);
    localStorage.setItem('activeSweepCount', sweepCount.toString());

    setCurrentScreen('sweep');
  };

  const resetPatientState = () => {
    // Back to today's date: an old record opened from patient records sets its own exam date
    setScanDate(new Date().toISOString().split('T')[0]);
    setPatientId(''); setPatientAge(''); setLmp(''); setFundusHeight('');
    setWeight(''); setHeight(''); setBmi(''); setEdd('');
    setSweepCount(6); setIsViewingHistory(false); setAiReportData(null);
    setSweepProgress(0); setSelectedFiles([]); setIsChatOpen(false);
  };

  // Writes a finished overview into the patient's stored record (only if that record is still this exam and its
  // overview was pending). Never throws: a failure only means the record keeps "pending" for now.
  const storeOverviewInRecord = async (pid, jobId, text, status) => {
    try {
      if (await updatePatientOverview(pid, jobId, text, status)) console.info(`AI overview stored in the record of ${pid}.`);
    } catch (e) {
      console.warn('Could not store the AI overview in the patient record:', e);
    }
  };

  // After "Save result" with the overview still pending: keep asking the AI device in the background (the nurse
  // has already moved on to the next patient) and store the overview in the record when it is ready.
  const followUpOverview = (pid, examDate, jobId) => {
    const started = Date.now();
    const poll = async () => {
      const res = await fetchOverview(pid, examDate);          // null = device not reachable now: ask again
      if (res && (res.status === 'done' || res.status === 'failed')) {
        await storeOverviewInRecord(pid, jobId, res.ai_overview, res.status);
        return;
      }
      if (res && res.status === 'none') return;                 // exam cleared or re-run on the device
      if (Date.now() - started > 15 * 60 * 1000) return;        // give up; opening the record asks again
      setTimeout(poll, 5000);
    };
    setTimeout(poll, 5000);
  };

  const handleFinishPatient = async () => {
    if (patientId && aiReportData) {
      // Saved before the overview arrived: ask the device once more, so the record keeps the finished text
      let reportData = aiReportData;
      if (reportData.overview_status === 'pending') {
        const res = await fetchOverview(patientId, reportData.patient_date || scanDate);
        if (res && (res.status === 'done' || res.status === 'failed')) {
          reportData = { ...reportData, ai_overview: res.ai_overview, overview_status: res.status };
        }
      }
      await savePatientReport({
        patientId, patientAge, lmpDate: lmp, fundusHeight, bmi, edd, reportData,
      });
      if (reportData.overview_status === 'pending' && reportData.overview_job_id) {
        followUpOverview(patientId, reportData.patient_date || scanDate, reportData.overview_job_id);
      }
    }
    localStorage.removeItem('activePatientId');
    localStorage.removeItem('activeScanDate');
    localStorage.removeItem('activeSweepCount');
    resetPatientState();
    setCurrentScreen('intake');
  };

  const P = {
    bgMain: 'bg-emerald-900', bgHover: 'hover:bg-emerald-950', bgLight: 'bg-emerald-50', bgBadge: 'bg-orange-500',
    textMain: 'text-emerald-900', textDark: 'text-emerald-950', textLight: 'text-orange-400',
    borderMain: 'border-emerald-900', borderLight: 'border-orange-500', alertBgMain: 'bg-red-600',
    alertBgLight: 'bg-red-50', alertTextMain: 'text-red-600', alertTextDark: 'text-red-800',
    alertBorder: 'border-red-600', successBg: 'bg-teal-600', successText: 'text-teal-100',
    fontFamily: "'Inter', sans-serif"
  };

  const theme = {
    bgApp: isDarkMode ? 'bg-gray-900' : 'bg-gray-50',
    bgCard: isDarkMode ? 'bg-gray-800' : 'bg-white',
    textMain: isDarkMode ? 'text-gray-100' : 'text-gray-800',
    textSub: isDarkMode ? 'text-gray-400' : 'text-gray-500',
    textLabel: isDarkMode ? 'text-gray-300' : 'text-gray-700',
    inputBg: isDarkMode ? 'bg-gray-700' : 'bg-white',
    inputIcon: isDarkMode ? 'text-gray-400' : 'text-gray-400',
    headerBg: isDarkMode ? 'bg-gray-800 border-b border-gray-700' : P.bgMain,
    badgeBg: isDarkMode ? 'bg-gray-700' : P.bgBadge,
    cardShadow: isDarkMode ? 'shadow-none border border-gray-700' : 'shadow-sm border-none',
    footerShadow: isDarkMode ? 'shadow-[0_-8px_20px_-6px_rgba(0,0,0,0.5)] border-t border-gray-700' : 'shadow-[0_-8px_20px_-6px_rgba(0,0,0,0.08)]',
    infoBoxBg: isDarkMode ? `${P.bgBadge}/30 border-none` : P.bgLight,
    botMsgBg: isDarkMode ? 'bg-gray-700' : 'bg-white',
    userMsgBg: P.bgMain,
    infoBoxText: isDarkMode ? P.textLight : P.textDark,
  };

  const activeStep = FLOW_STEPS[currentScreen];

  return (
    <div className={`flex flex-col h-screen ${theme.bgApp} relative transition-colors duration-300`} style={{ fontFamily: P.fontFamily }}>
      <Header
        title="AIMIX"
        theme={theme} P={P} isDarkMode={isDarkMode} setIsDarkMode={setIsDarkMode}
        isConnected={isJetsonConnected}
        onOpenHistory={() => setCurrentScreen('history')}
        showHistoryIcon={currentScreen === 'intake'}
        disableTitleClick={currentScreen === 'computing' || currentScreen === 'sweep'}
        onTitleClick={() => { resetPatientState(); setCurrentScreen('intake'); }}
        stepNumber={activeStep?.number}
        stepLabel={activeStep?.label}
        totalSteps={4}
      />

      {currentScreen === 'history' && (
        <HistoryScreen
          theme={theme} P={P} isDarkMode={isDarkMode}
          onBack={() => {
            // After viewing a saved record, don't carry its patient ID, data or exam date into a new intake.
            // (Opened straight from the intake form: keep what the nurse already typed.)
            if (isViewingHistory) resetPatientState();
            setCurrentScreen('intake');
          }}
          showError={showError}
          onSelectPatient={(record) => {
            setPatientId(record.patientId); setPatientAge(record.patientAge);
            setLmp(record.lmpDate); setFundusHeight(record.fundusHeight || '');
            setBmi(record.bmi || ''); setEdd(record.edd || '');
            // The exam's own date (results since this update carry it). It decides which folder on the
            // Jetson the chat history is read from, and the scan date printed on the PDF.
            // Older records have no patient_date: the date stays as it is.
            const examDate = record.reportData?.patient_date;
            if (typeof examDate === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(examDate)) setScanDate(examDate);
            setAiReportData(record.reportData); setIsViewingHistory(true); setCurrentScreen('report');
          }}
        />
      )}

      {currentScreen === 'intake' && (
        <IntakeScreen
          theme={theme} P={P} isDarkMode={isDarkMode}
          patientId={patientId} setPatientId={setPatientId}
          patientAge={patientAge} setPatientAge={setPatientAge} lmp={lmp} setLmp={setLmp}
          fundusHeight={fundusHeight} setFundusHeight={setFundusHeight}
          weight={weight} setWeight={setWeight}
          height={height} setHeight={setHeight}
          bmi={bmi}
          edd={edd} setEdd={setEdd}
          onStart={handleStartSweeps} setSweepCount={setSweepCount}
          showError={showError}
          isJetsonConnected={isJetsonConnected}
          scanDate={scanDate} setScanDate={setScanDate}
        />
      )}

      {currentScreen === 'sweep' && (
        <SweepScreen
          theme={theme} P={P} isDarkMode={isDarkMode} selectedFiles={selectedFiles} setSelectedFiles={setSelectedFiles}
          sweepProgress={sweepProgress} setSweepProgress={setSweepProgress} onCompute={handleCompute}
          sweepCount={sweepCount} setSweepCount={setSweepCount} onBack={() => setCurrentScreen('intake')}
          showError={showError}
          patientId={patientId}
          scanDate={scanDate}
          pendingShare={pendingShare}
          clearPendingShare={() => setPendingShare(null)}
        />
      )}

      {currentScreen === 'computing' && (
        <ComputingScreen theme={theme} P={P} isDarkMode={isDarkMode} fileCount={selectedFiles.length} patientId={patientId} scanDate={scanDate} />
      )}

      {currentScreen === 'report' && (
        <ReportScreen
          theme={theme} P={P} isDarkMode={isDarkMode} data={aiReportData} patientId={patientId} scanDate={scanDate}
          onFinish={handleFinishPatient} isViewingHistory={isViewingHistory} onBackToHistory={() => setCurrentScreen('history')}
          showError={showError}
          // The AI overview arrives after the report: keep it in the report data, so "Save result" and the
          // chatbot get the finished overview
          onOverviewReady={(text, status) => {
            setAiReportData((prev) => (prev ? { ...prev, ai_overview: text, overview_status: status } : prev));
            // A record opened from patient records: store the overview in it too, so it stays there
            if (isViewingHistory && aiReportData?.overview_job_id) {
              storeOverviewInRecord(patientId, aiReportData.overview_job_id, text, status);
            }
          }}
        />
      )}

      {currentScreen === 'report' && (
        <Chatbot
          isOpen={isChatOpen}
          onClose={() => setIsChatOpen(!isChatOpen)}
          aiReportData={aiReportData}
          theme={theme} P={P} isDarkMode={isDarkMode}
          bottomOffset={'bottom-56'}
          patientId={patientId}
          scanDate={scanDate}
          currentScreen="report" // <-- ADDED
          activeSweep={null}     // <-- ADDED
        />
      )}

      {errorModal.isOpen && (
        <div className="fixed inset-0 z-[9999] bg-black/60 backdrop-blur-sm flex items-center justify-center p-5 animate-in fade-in duration-200">
          <div className={`${theme.bgCard} rounded-3xl w-full max-w-md overflow-hidden flex flex-col shadow-2xl scale-in-center border-l-8 ${P.alertBorder}`}>
            <div className={`flex justify-between items-start p-5 border-b ${isDarkMode ? 'border-gray-700' : 'border-gray-100'}`}>
              <div className="flex gap-3 items-center">
                <AlertTriangle className={`${P.alertTextMain} shrink-0`} size={28} />
                <h3 className={`font-bold text-xl ${theme.textMain}`}>{errorModal.title}</h3>
              </div>
              <button onClick={() => setErrorModal({ ...errorModal, isOpen: false })} className={`p-2 -mr-2 rounded-full ${isDarkMode ? 'hover:bg-gray-700' : 'hover:bg-gray-100'} transition-colors`}>
                <X size={24} className={theme.textSub} />
              </button>
            </div>

            <div className="p-6">
              <p className={`text-base font-medium leading-relaxed whitespace-pre-line ${theme.textMain}`}>
                {errorModal.userMessage}
              </p>

              <button
                onClick={() => setErrorModal({ ...errorModal, isOpen: false })}
                className={`mt-6 w-full py-4 rounded-xl font-bold text-white transition-transform active:scale-95 ${P.alertBgMain} hover:opacity-90`}
              >
                Okay
              </button>

              {errorModal.devDetails ? (
                <>
                  <button
                    onClick={() => setShowDevDetails(!showDevDetails)}
                    className={`mt-4 flex items-center gap-1 text-xs font-semibold transition-colors ${theme.textSub}`}
                  >
                    {showDevDetails ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                    Technical details, for support
                  </button>

                  {showDevDetails && (
                    <div className={`mt-2 p-3 rounded-xl overflow-x-auto max-h-48 ${isDarkMode ? 'bg-gray-900 text-gray-400' : 'bg-gray-100 text-gray-500'}`}>
                      <pre className="text-[11px] font-mono whitespace-pre-wrap">{errorModal.devDetails}</pre>
                    </div>
                  )}
                </>
              ) : null}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}