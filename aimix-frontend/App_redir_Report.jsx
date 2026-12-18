import React, { useState, useEffect } from 'react';
import { StatusBar } from '@capacitor/status-bar';
import { computePatientSweeps, checkJetsonConnection, checkUploadedSweeps, initPatientSessionOnJetson } from './services/apiService';
import { savePatientReport } from './services/dbService';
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

// ==========================================
// 6 HARDCODED MOCK CASES FOR UI TESTING
// ==========================================

// 1. Referral: Low-Lying Placenta
const MOCK_LOW_LYING_PLACENTA = {
  patient_id: "TEST-PLACENTA-01",
  center: "barcelona", ga_days_exact: 259.0, ga_weeks: 37.0, ga_ci95_days: [252.0, 266.0], ga_range_weeks: [36, 38],
  efw_grams: 2900.0, efw_ci95_grams: [2547.0, 3252.0], confidence_band: "HIGH", growth_category: "AGA",
  severe_sga: false, lbw: false, macrosomia: false, percentile: 45.0, recommended_action: "REFER",
  action_reasons: ["low_lying_late"], scan_quality_score: 0.85, fetal_position: "CEPHALIC", placenta_position: "LOW_LYING",
  placenta_model_result: { chatbot_summary: { nurse_facing: "Possible low-lying placenta detected.", safety_note: "Not a clinical diagnosis." } },
  ai_overview: "Possible/suspected low-lying placenta; confirmatory review is needed. Gestational age is 37.0 weeks."
};

// 2. Continue Care: Normal/Perfect Scan
const MOCK_NORMAL_CARE = {
  patient_id: "TEST-NORMAL-02",
  center: "barcelona", ga_days_exact: 265.0, ga_weeks: 38.0, ga_ci95_days: [258.0, 272.0], ga_range_weeks: [37, 39],
  efw_grams: 3100.0, efw_ci95_grams: [2800.0, 3400.0], confidence_band: "HIGH", growth_category: "AGA",
  severe_sga: false, lbw: false, macrosomia: false, percentile: 52.0, recommended_action: "CONTINUE_CARE",
  action_reasons: ["reliable_normal_range"], scan_quality_score: 0.92, fetal_position: "CEPHALIC", placenta_position: "NOT LOW-LYING",
  placenta_model_result: { chatbot_summary: { nurse_facing: "No placenta issues detected.", safety_note: "Not a clinical diagnosis." } },
  ai_overview: "Gestational age is estimated at 38.0 weeks with an estimated fetal weight of 3.1 kg. No concerning findings identified in the available model outputs."
};

// 3. Referral: Severe SGA (Fetal Growth Restriction)
const MOCK_SEVERE_SGA = {
  patient_id: "TEST-SGA-03",
  center: "barcelona", ga_days_exact: 238.0, ga_weeks: 34.0, ga_ci95_days: [231.0, 245.0], ga_range_weeks: [33, 35],
  efw_grams: 1500.0, efw_ci95_grams: [1300.0, 1700.0], confidence_band: "HIGH", growth_category: "Severe SGA",
  severe_sga: true, lbw: true, macrosomia: false, percentile: 2.1, recommended_action: "REFER",
  action_reasons: ["abnormal_finding_sga_confident_severe"], scan_quality_score: 0.88, fetal_position: "CEPHALIC", placenta_position: "NOT LOW-LYING",
  placenta_model_result: { chatbot_summary: { nurse_facing: "No placenta issues detected.", safety_note: "Not a clinical diagnosis." } },
  ai_overview: "The estimated fetal weight is smaller than expected and needs clinical review. Re-scan advised."
};

// 4. Referral: Non-Cephalic (Breech at 38 weeks)
const MOCK_BREECH = {
  patient_id: "TEST-BREECH-04",
  center: "barcelona", ga_days_exact: 266.0, ga_weeks: 38.0, ga_ci95_days: [259.0, 273.0], ga_range_weeks: [37, 39],
  efw_grams: 3200.0, efw_ci95_grams: [2900.0, 3500.0], confidence_band: "HIGH", growth_category: "AGA",
  severe_sga: false, lbw: false, macrosomia: false, percentile: 60.0, recommended_action: "REFER",
  action_reasons: ["non_cephalic_late"], scan_quality_score: 0.90, fetal_position: "NON_CEPHALIC", placenta_position: "NOT LOW-LYING",
  placenta_model_result: { chatbot_summary: { nurse_facing: "No placenta issues detected.", safety_note: "Not a clinical diagnosis." } },
  ai_overview: "Fetal presentation is non-cephalic at 38 weeks. Follow the local clinical protocol for delivery planning."
};

// 5. Referral: High Uncertainty / Low Quality Scan
const MOCK_UNCERTAIN = {
  patient_id: "TEST-UNCERTAIN-05",
  center: "barcelona", ga_days_exact: 245.0, ga_weeks: 35.0, ga_ci95_days: [220.0, 270.0], ga_range_weeks: [32, 38],
  efw_grams: 2500.0, efw_ci95_grams: [1800.0, 3200.0], confidence_band: "LOW", growth_category: "AGA",
  severe_sga: false, lbw: false, macrosomia: false, percentile: 40.0, recommended_action: "REFER",
  action_reasons: ["high_uncertainty_ga", "high_uncertainty_efw"], scan_quality_score: 0.35, fetal_position: "Unknown", placenta_position: "Unknown",
  placenta_model_result: { chatbot_summary: { nurse_facing: "Scan quality too low to determine.", safety_note: "Not a clinical diagnosis." } },
  ai_overview: "Technical image quality is insufficient; review or repeat the scan. Estimates have high uncertainty."
};

// 6. Referral: Macrosomia (Large baby)
const MOCK_MACROSOMIA = {
  patient_id: "TEST-MACROSOMIA-06",
  center: "barcelona", ga_days_exact: 275.0, ga_weeks: 39.0, ga_ci95_days: [268.0, 282.0], ga_range_weeks: [38, 40],
  efw_grams: 4200.0, efw_ci95_grams: [3900.0, 4500.0], confidence_band: "HIGH", growth_category: "Macrosomia",
  severe_sga: false, lbw: false, macrosomia: true, percentile: 98.0, recommended_action: "REFER",
  action_reasons: ["abnormal_finding_macrosomia"], scan_quality_score: 0.89, fetal_position: "CEPHALIC", placenta_position: "NOT LOW-LYING",
  placenta_model_result: { chatbot_summary: { nurse_facing: "No placenta issues detected.", safety_note: "Not a clinical diagnosis." } },
  ai_overview: "A measurement is outside the expected range. Estimated fetal weight indicates possible macrosomia."
};


// 👇 CHANGE THIS VARIABLE TO TEST THE DIFFERENT UI CASES 👇
const ACTIVE_MOCK_TEST = MOCK_LOW_LYING_PLACENTA;
// const ACTIVE_MOCK_TEST = MOCK_NORMAL_CARE;
// const ACTIVE_MOCK_TEST = MOCK_SEVERE_SGA;
// const ACTIVE_MOCK_TEST = MOCK_BREECH;
// const ACTIVE_MOCK_TEST = MOCK_UNCERTAIN;
// const ACTIVE_MOCK_TEST = MOCK_MACROSOMIA;

export default function App() {
  const [currentScreen, setCurrentScreen] = useState('report');
  const [isDarkMode, setIsDarkMode] = useState(false);

  const [patientId, setPatientId] = useState(ACTIVE_MOCK_TEST.patient_id);
  const [scanDate, setScanDate] = useState(new Date().toISOString().split('T')[0]);
  const [patientAge, setPatientAge] = useState('28');
  const [lmp, setLmp] = useState('');
  const [fundusHeight, setFundusHeight] = useState('32');
  const [weight, setWeight] = useState('65');
  const [height, setHeight] = useState('162');
  const [bmi, setBmi] = useState('24.8');
  const [edd, setEdd] = useState('');
  const [selectedFiles, setSelectedFiles] = useState([]);
  const [sweepProgress, setSweepProgress] = useState(0);
  const [sweepCount, setSweepCount] = useState(6);

  const [aiReportData, setAiReportData] = useState(ACTIVE_MOCK_TEST);

  const [isChatOpen, setIsChatOpen] = useState(false);
  const [isJetsonConnected, setIsJetsonConnected] = useState(false);
  const [isViewingHistory, setIsViewingHistory] = useState(false);

  const [errorModal, setErrorModal] = useState({ isOpen: false, title: '', userMessage: '', devDetails: '' });
  const [showDevDetails, setShowDevDetails] = useState(false);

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
       await initPatientSessionOnJetson(patientId, scanDate);
    } catch (e) { }

    localStorage.setItem('activePatientId', patientId);
    localStorage.setItem('activeScanDate', scanDate);
    localStorage.setItem('activeSweepCount', sweepCount.toString());

    setCurrentScreen('sweep');
  };

  const resetPatientState = () => {
    setPatientId(''); setPatientAge(''); setLmp(''); setFundusHeight('');
    setWeight(''); setHeight(''); setBmi(''); setEdd('');
    setSweepCount(6); setIsViewingHistory(false); setAiReportData(null);
    setSweepProgress(0); setSelectedFiles([]); setIsChatOpen(false);
  };

  const handleFinishPatient = async () => {
    if (patientId && aiReportData) {
      await savePatientReport({
        patientId, patientAge, lmpDate: lmp, fundusHeight, bmi, edd, reportData: aiReportData,
      });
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
          onBack={() => setCurrentScreen('intake')}
          showError={showError}
          onSelectPatient={(record) => {
            setPatientId(record.patientId); setPatientAge(record.patientAge);
            setLmp(record.lmpDate); setFundusHeight(record.fundusHeight || '');
            setBmi(record.bmi || ''); setEdd(record.edd || '');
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
        />
      )}

      {currentScreen === 'report' && (
        <Chatbot isOpen={isChatOpen} onClose={() => setIsChatOpen(!isChatOpen)} aiReportData={aiReportData} theme={theme} P={P} isDarkMode={isDarkMode} bottomOffset={'bottom-56'} patientId={patientId} scanDate={scanDate} />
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