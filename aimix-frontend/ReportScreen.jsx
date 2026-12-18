import React, { useState, useRef } from 'react';
import ReactMarkdown from 'react-markdown';
import { Activity, AlertTriangle, CheckCircle, Download, Save, Camera, ArrowLeft, X, ChevronDown, ChevronUp, Info, HelpCircle } from 'lucide-react';
import { jsPDF } from "jspdf";
import { Filesystem, Directory } from '@capacitor/filesystem';
import { Share } from '@capacitor/share';
import { Toast } from '@capacitor/toast';
import HiddenGrowthChart from '../components/HiddenGrowthChart';
import referenceData from '../../assets/ga_efw_intergrowth_growth_reference_v0.5.json';
import { getPatientFileUrl } from '../services/apiService';
import { FileOpener } from '@capacitor-community/file-opener';

// =========================================================
// REFERRAL LOGIC
// Keep the backend as the single source of truth. This layer only
// converts machine codes into short, midwife-facing messages.
// =========================================================
function buildReferralAssessment(data) {
  const shouldRefer = data.recommended_action === 'REFER';

  const reasonLabels = {
    non_cephalic_late: 'Baby is not cephalic at 34+ weeks',
    low_lying_late: 'Placenta is low-lying at 34+ weeks',
    high_uncertainty_ga: 'Pregnancy age is uncertain',
    high_uncertainty_efw: 'Baby weight estimate is uncertain',
    abnormal_finding_sga_confident_severe: 'Baby measures very small for this stage',
    abnormal_finding_sga_confident: 'Baby measures small for this stage',
    abnormal_finding_sga_borderline: 'Baby may be smaller than expected',
    abnormal_finding_lga_confident: 'Baby measures larger than expected',
    abnormal_finding_lga_borderline: 'Baby may be larger than expected',
    abnormal_finding_lbw: 'Estimated baby weight is below 2.5 kg',
    abnormal_finding_macrosomia: 'Estimated baby weight is above 4.0 kg'
  };

  const reasons = (data.action_reasons || [])
    .filter(code => code !== 'reliable_normal_range')
    .map(code => ({
      id: code,
      code,
      label: reasonLabels[code] || code
    }));

  return {
    shouldRefer,
    reasons,
    highGAUncertainty: reasons.some(r => r.code === 'high_uncertainty_ga'),
    highEFWUncertainty: reasons.some(r => r.code === 'high_uncertainty_efw'),
    lowLyingLate: reasons.some(r => r.code === 'low_lying_late'),
    nonCephalicLate: reasons.some(r => r.code === 'non_cephalic_late'),
    abnormalGrowth: reasons.some(r => r.code.startsWith('abnormal_finding_'))
  };
}

// --- DISPLAY FORMATTING HELPERS ---
function formatWeeksAndDays(totalDays) {
  if (typeof totalDays !== 'number' || Number.isNaN(totalDays)) return null;
  const rounded = Math.round(totalDays);
  const weeks = Math.floor(rounded / 7);
  const days = rounded - weeks * 7;
  return days === 0 ? `${weeks} weeks` : `${weeks} weeks + ${days} days`;
}

function ciHalfWidth(ci) {
  if (!Array.isArray(ci) || ci.length !== 2) return null;
  const [lo, hi] = ci;
  if (typeof lo !== 'number' || typeof hi !== 'number') return null;
  return Math.round((hi - lo) / 2);
}

function confidenceLabel(band) {
  if (!band) return null;
  const b = String(band).toUpperCase();
  if (b === 'HIGH') return 'High';
  if (b === 'MODERATE' || b === 'MEDIUM') return 'Moderate';
  if (b === 'LOW') return 'Low';
  return `${b.charAt(0)}${b.slice(1).toLowerCase()}`;
}

function stripMarkdown(md) {
  return String(md || '')
    .replace(/\*\*(.*?)\*\*/g, '$1')
    .replace(/\*(.*?)\*/g, '$1')
    .replace(/^\s*[-*]\s+/gm, '• ')
    .replace(/#+\s?/g, '');
}

function friendlyFetalPosition(value) {
  if (value === 'CEPHALIC') return 'Cephalic';
  if (value === 'NON_CEPHALIC') return 'Not cephalic';
  return 'Not clear';
}

function friendlyPlacentaPosition(value) {
  if (value === 'LOW_LYING') return 'Low-lying';
  if (value === 'NOT LOW-LYING') return 'Not low-lying';
  return 'Not clear';
}

function ResultRow({ label, value, note, alert, onClick, expanded, children, theme, isDarkMode }) {
  const content = (
    <>
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0">
          <p className={`font-semibold text-sm ${alert ? (isDarkMode ? 'text-red-200' : 'text-red-800') : theme.infoBoxText}`}>{label}</p>
          <p className={`font-black text-xl mt-1 leading-tight ${alert ? (isDarkMode ? 'text-red-100' : 'text-red-700') : theme.infoBoxText}`}>{value}</p>
          {note && <p className={`text-xs mt-1 ${alert ? (isDarkMode ? 'text-red-200/80' : 'text-red-700/80') : theme.textSub}`}>{note}</p>}
        </div>
        {onClick && (expanded ? <ChevronUp size={20} className={theme.textSub} /> : <ChevronDown size={20} className={theme.textSub} />)}
      </div>
      {expanded && children}
    </>
  );

  const className = `w-full text-left p-4 rounded-2xl transition-all ${
    alert
      ? (isDarkMode ? 'bg-red-950/50 border border-red-800' : 'bg-red-50 border border-red-200')
      : theme.infoBoxBg
  }`;

  return onClick ? (
    <button type="button" onClick={onClick} className={`${className} active:scale-[0.99]`}>
      {content}
    </button>
  ) : (
    <div className={className}>{content}</div>
  );
}

export default function ReportScreen({ theme, P, isDarkMode, data, patientId, scanDate, onFinish, isViewingHistory, onBackToHistory, showError }) {
  const chartRef = useRef(null);
  const [expandedParam, setExpandedParam] = useState(null);
  const [isOverviewExpanded, setIsOverviewExpanded] = useState(false);
  const [isGeneratingPDF, setIsGeneratingPDF] = useState(false);
  const [placentaImageError, setPlacentaImageError] = useState(false);
  const [fetalImageError, setFetalImageError] = useState(false);

  const [showNameModal, setShowNameModal] = useState(false);
  const [customFileName, setCustomFileName] = useState(`Patient_${patientId || 'Report'}`);

  if (!data) {
        return (
            <div className="flex flex-col items-center justify-center flex-grow p-8 text-center mt-20">
                <AlertTriangle size={48} className={`${P.alertTextMain} mb-4`} />
                <h2 className={`text-xl font-bold ${theme.textMain} mb-2`}>Report Data Missing</h2>
                <p className={`${theme.textSub} mb-6`}>The AI results could not be loaded. Please go back and try analyzing again.</p>
                <button onClick={onBackToHistory ? onBackToHistory : onFinish} className={`${P.bgBadge} text-white font-bold py-3 px-6 rounded-xl`}>
                    Go Back
                </button>
            </div>
        );
  }

  const safeOverview = data.ai_overview || "No clinical overview generated.";
  const referral = buildReferralAssessment(data);

  // --- PLAIN LANGUAGE VALUE TRANSLATIONS ---
  const gaTotalDays = typeof data.ga_days_exact === 'number' ? data.ga_days_exact : typeof data.ga_weeks === 'number' ? data.ga_weeks * 7 : null;
  const gaHalfWidth = ciHalfWidth(data.ga_ci95_days);
  const efwHalfWidth = ciHalfWidth(data.efw_ci95_grams);
  const confLabel = confidenceLabel(data.confidence_band);

  const baseGaText = formatWeeksAndDays(gaTotalDays) || (typeof data.ga_weeks === 'number' ? `${data.ga_weeks} weeks` : '—');
  const baseEfwKg = typeof data.efw_grams === 'number' ? `${(data.efw_grams / 1000).toFixed(1)} kg` : '—';

  // For the PDF fallback and specific uncertainty strings
  const baseEfwGrams = typeof data.efw_grams === 'number' ? `${Math.round(data.efw_grams)} g` : '—';
  const gaTextDetails = gaHalfWidth !== null ? `${baseGaText}  ± ${gaHalfWidth} days` : baseGaText;
  const efwTextDetails = efwHalfWidth !== null ? `${baseEfwGrams}  ± ${efwHalfWidth} g` : baseEfwGrams;

  // Render nodes for the UI that inline the ± directly into the main text
  const gaValueUI = gaHalfWidth !== null ? (
    <span>{baseGaText} <span className="text-base font-bold opacity-75 whitespace-nowrap ml-1">± {gaHalfWidth} days</span></span>
  ) : baseGaText;

  const efwValueUI = efwHalfWidth !== null ? (
    <span>{baseEfwKg} <span className="text-base font-bold opacity-75 whitespace-nowrap ml-1">± {Math.round(efwHalfWidth / 1000 * 10) / 10} kg</span></span>
  ) : baseEfwKg;

  // Plain English mapped labels
  const fetalPosText = data.fetal_position === 'CEPHALIC' ? 'CEPHALIC' : data.fetal_position === 'NON_CEPHALIC' ? 'NON CEPHALIC' : 'Unknown';
  const placentaPosText = data.placenta_position === 'LOW_LYING' ? 'Low-lying' : data.placenta_position === 'NOT LOW-LYING' ? 'Normal / High' : 'Unknown';

  const placentaResult = data.placenta_model_result || {};
  const nurseFacingPlacenta = placentaResult?.chatbot_summary?.nurse_facing;
  const placentaSafetyNote = placentaResult?.chatbot_summary?.safety_note;

  const placentaExplainability = placentaResult?.explainability || {};
  const placentaEvidence = placentaResult?.evidence || {};

  const placentaTopFrameFilename = placentaExplainability?.outputs?.top_frame_png ? placentaExplainability.outputs.top_frame_png.split('/').pop() : null;
  const placentaTopFrameUrl = placentaTopFrameFilename && patientId && scanDate ? getPatientFileUrl(patientId, scanDate, placentaTopFrameFilename) : placentaEvidence?.heatmap_path || null;

  const placentaTopSweepIndex = placentaExplainability?.top_sweep?.sweep_index;
  const placentaTopFrameIndex = placentaExplainability?.top_frame?.original_frame_index;
  const placentaScanCaption = placentaTopSweepIndex != null && placentaTopFrameIndex != null ? `Sweep ${placentaTopSweepIndex}, frame ${placentaTopFrameIndex}` : 'Scan 3, frame 85';

  const BANNER = referral.shouldRefer
    ? { label: 'REFER', sub: 'Follow local referral protocol.', Icon: AlertTriangle, bg: 'bg-red-600', pdf: [220, 38, 38] }
    : { label: 'CONTINUE ROUTINE CARE', sub: 'No cases requiring referral identified.', Icon: CheckCircle, bg: 'bg-emerald-600', pdf: [5, 150, 105] };

  // --- PDF GENERATION ---
  const handleExtractReport = async () => {
      try {
        setIsGeneratingPDF(true);
        setShowNameModal(false);

        const doc = new jsPDF();
        const currentDate = scanDate ? new Date(`${scanDate}T00:00:00`).toLocaleDateString() : new Date().toLocaleDateString();
        const currentTime = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

        const isPaletteA = P.bgMain.includes('emerald');
        const brandColor = isPaletteA ? [6, 78, 59] : [79, 70, 229];

        const setupNewPage = () => { doc.setFillColor(248, 250, 252); doc.rect(0, 0, 210, 297, 'F'); };
        const ensureSpace = (y, needed) => { if (y + needed > 280) { doc.addPage(); setupNewPage(); return 20; } return y; };
        const drawCard = (y, height) => { doc.setFillColor(255, 255, 255); doc.setDrawColor(226, 232, 240); doc.roundedRect(15, y, 180, height, 3, 3, 'FD'); };

        setupNewPage();
        doc.setFillColor(...brandColor);
        doc.rect(0, 0, 210, 45, 'F');
        doc.setTextColor(255, 255, 255);
        doc.setFontSize(22);
        doc.setFont("helvetica", "bold");
        doc.text("AIMIX Screening Report", 15, 22);
        doc.setFontSize(10);
        doc.setFont("helvetica", "normal");
        doc.setTextColor(200, 220, 255);
        doc.text("Point-of-Care Ultrasound AI Pipeline", 15, 28);

        drawCard(35, 22);
        doc.setTextColor(100, 116, 139);
        doc.setFontSize(9);
        doc.setFont("helvetica", "bold");
        doc.text("PATIENT ID", 20, 43);
        doc.text("DATE OF SCAN", 110, 43);
        doc.text("TIME OF SCAN", 160, 43);
        doc.setTextColor(15, 23, 42);
        doc.setFontSize(11);
        doc.setFont("helvetica", "normal");
        doc.text(patientId || "Anonymous", 20, 50);
        doc.text(currentDate, 110, 50);
        doc.text(currentTime, 160, 50);

        let cursorY = 65;
        doc.setFontSize(10);
        doc.setFont("helvetica", "normal");
        const subLines = doc.splitTextToSize(BANNER.sub, 170);
        const reasonBulletLines = referral.reasons.flatMap((r) => doc.splitTextToSize(`\u2022 ${r.label}`, 165));
        const bannerBoxHeight = 17 + subLines.length * 5 + (reasonBulletLines.length ? reasonBulletLines.length * 5 + 4 : 0);

        doc.setFillColor(...BANNER.pdf);
        doc.roundedRect(15, cursorY, 180, bannerBoxHeight, 3, 3, 'F');
        doc.setTextColor(255, 255, 255);
        doc.setFontSize(14);
        doc.setFont("helvetica", "bold");
        doc.text(BANNER.label, 20, cursorY + 10);
        doc.setFontSize(10);
        doc.setFont("helvetica", "normal");
        doc.text(subLines, 20, cursorY + 18);

        if (reasonBulletLines.length) {
          let reasonY = cursorY + 18 + subLines.length * 5 + 4;
          doc.setFontSize(9.5);
          reasonBulletLines.forEach((line) => { doc.text(line, 22, reasonY); reasonY += 5; });
        }
        cursorY += bannerBoxHeight + 8;

        const diagnosticsHeight = 80;
        cursorY = ensureSpace(cursorY, diagnosticsHeight + 10);
        drawCard(cursorY, diagnosticsHeight);
        doc.setTextColor(15, 23, 42);
        doc.setFontSize(12);
        doc.setFont("helvetica", "bold");
        doc.text("Key Results", 20, cursorY + 10);

        const addBoxedResult = (label, value, subText, x, y, width) => {
          const boxH = subText ? 22 : 18;
          doc.setFillColor(241, 245, 249);
          doc.roundedRect(x, y, width, boxH, 2, 2, 'F');
          doc.setTextColor(100, 116, 139);
          doc.setFontSize(9);
          doc.setFont("helvetica", "bold");
          doc.text(label, x + 4, y + 6);
          doc.setTextColor(15, 23, 42);
          doc.setFontSize(11);
          doc.setFont("helvetica", "normal");
          doc.text(String(value), x + 4, y + 14);
          if (subText) {
            doc.setTextColor(148, 163, 184);
            doc.setFontSize(7.5);
            doc.text(subText, x + 4, y + 19);
          }
          return boxH;
        };

        let diagY = cursorY + 16;
        const row1Height = Math.max(
          addBoxedResult("Gestational Age", gaTextDetails, confLabel, 20, diagY, 80),
          addBoxedResult("Fetal weight", efwTextDetails, confLabel, 105, diagY, 80)
        );
        diagY += row1Height + 4;
        addBoxedResult("Placenta", friendlyPlacentaPosition(data.placenta_position), null, 20, diagY, 80);
        addBoxedResult("Fetal position", friendlyFetalPosition(data.fetal_position), null, 105, diagY, 80);

        cursorY += diagnosticsHeight + 8;

        const chartImageBase64 = chartRef.current ? chartRef.current.getBase64Image() : null;
        if (chartImageBase64) {
          cursorY = ensureSpace(cursorY, 120);
          doc.setTextColor(15, 23, 42);
          doc.setFontSize(12);
          doc.setFont("helvetica", "bold");
          doc.text("Growth", 20, cursorY);
          drawCard(cursorY + 5, 105);
          doc.addImage(chartImageBase64, 'PNG', 20, cursorY + 10, 170, 95);
          cursorY += 120;
        }

        if (nurseFacingPlacenta) {
          const noteLines = doc.splitTextToSize(nurseFacingPlacenta, 170);
          const safetyLines = placentaSafetyNote ? doc.splitTextToSize(placentaSafetyNote, 170) : [];
          const boxH = 12 + noteLines.length * 4.5 + (safetyLines.length ? safetyLines.length * 4 + 3 : 0) + 4;
          cursorY = ensureSpace(cursorY, boxH + 5);
          doc.setFillColor(241, 245, 249);
          doc.setDrawColor(203, 213, 225);
          doc.roundedRect(15, cursorY, 180, boxH, 3, 3, 'FD');
          doc.setTextColor(15, 23, 42);
          doc.setFont("helvetica", "bold");
          doc.setFontSize(9);
          doc.text("Placenta model note", 20, cursorY + 8);
          doc.setFont("helvetica", "normal");
          doc.setFontSize(8.5);
          doc.setTextColor(51, 65, 85);
          doc.text(noteLines, 20, cursorY + 14);
          if (safetyLines.length) {
            doc.setFont("helvetica", "italic");
            doc.setTextColor(100, 116, 139);
            doc.text(safetyLines, 20, cursorY + 14 + noteLines.length * 4.5 + 3);
          }
          cursorY += boxH + 8;
        }

        cursorY = ensureSpace(cursorY, 20);
        doc.setTextColor(148, 163, 184);
        doc.setFontSize(10);
        doc.setFont("helvetica", "bold");
        doc.text("Extended AI Overview (supplementary \u2014 not a diagnosis)", 15, cursorY);
        cursorY += 6;

        const plainOverview = stripMarkdown(safeOverview);
        const overviewLines = doc.splitTextToSize(plainOverview, 180);
        doc.setFont("helvetica", "normal");
        doc.setFontSize(9);
        doc.setTextColor(100, 116, 139);
        overviewLines.forEach((line) => {
          cursorY = ensureSpace(cursorY, 6);
          doc.text(line, 15, cursorY);
          cursorY += 4.5;
        });

        const totalPages = doc.internal.getNumberOfPages();
        for (let p = 1; p <= totalPages; p++) {
          doc.setPage(p);
          doc.setTextColor(148, 163, 184);
          doc.setFontSize(8);
          doc.setFont("helvetica", "italic");
          doc.text("This report was automatically generated by the AIMIX Edge system.", 15, 290);
          doc.setFont("helvetica", "bold");
          doc.setTextColor(100, 116, 139);
          doc.text(`AIMIX AI \u00b7 Page ${p}/${totalPages}`, 195, 290, { align: 'right' });
        }

        const pdfBase64 = doc.output('datauristring').split(',')[1];
        let safeName = customFileName.replace(/[^a-zA-Z0-9_-]/g, '_');
        if (!safeName.toLowerCase().endsWith('.pdf')) safeName += '.pdf';

        const savedFile = await Filesystem.writeFile({
          path: safeName,
          data: pdfBase64,
          directory: Directory.Documents,
        });

        await Toast.show({ text: `Saved as ${safeName}`, duration: 'long', position: 'bottom' });

        try {
          await FileOpener.open({ filePath: savedFile.uri, contentType: 'application/pdf', openWithDefault: true });
        } catch (openError) {
          console.log("Direct open failed, falling back to share.", openError);
          await Share.share({ title: 'AIMIX Ultrasound Report', text: `AIMIX report for ${patientId || 'patient'}`, url: savedFile.uri, dialogTitle: 'Share report' });
        }
      } catch (error) {
        showError("Couldn't save the report", "We could not save the PDF report. Please try again.", error.message || JSON.stringify(error));
      } finally {
        setIsGeneratingPDF(false);
      }
    };

  const scanConfidence = confidenceLabel(data.confidence_band);
  const actionTitle = referral.shouldRefer ? 'REFER' : 'Continue routine care';
  const actionSub = referral.shouldRefer
    ? 'Follow your local referral protocol.'
    : 'No referral was flagged by this scan.';
  const actionReasons = referral.reasons.length > 0 ? referral.reasons : [];

  return (
    <>
      {data && (
        <HiddenGrowthChart ref={chartRef} patientData={data} referenceCurves={referenceData} />
      )}

      <div className="p-4 flex-grow flex flex-col gap-4 overflow-y-auto pb-18 mt-2">

        {/* 1. THE ONE THING THE MIDWIFE NEEDS FIRST (Split into Action and Why) */}
        <section className="flex flex-col gap-3" aria-live="polite">

          {/* Action Box */}
          <div className={`${BANNER.bg} text-white rounded-3xl p-5 shadow-sm`}>
            <div className="flex items-center gap-3">
              <div className="w-11 h-11 rounded-full bg-white/15 flex items-center justify-center shrink-0">
                <BANNER.Icon size={26} strokeWidth={2.5} />
              </div>
              <div>
                <p className="text-xs font-bold uppercase tracking-wide opacity-90">What to do?</p>
                <h2 className="text-2xl font-black leading-tight mt-0.5">{actionTitle}</h2>
              </div>
            </div>
            <p className="text-base font-semibold mt-4 leading-relaxed">{actionSub}</p>
          </div>

          {/* Why Box (Only shown if referral is needed) */}
          {referral.shouldRefer && actionReasons.length > 0 && (
            <div className={`rounded-3xl p-5 shadow-sm border ${isDarkMode ? 'bg-red-950/30 border-red-900/50' : 'bg-red-50 border-red-100'}`}>
              <div className="flex items-center gap-2 mb-3">
                <div className={`w-8 h-8 rounded-full flex items-center justify-center shrink-0 ${isDarkMode ? 'bg-red-900/50 text-red-200' : 'bg-red-100 text-red-700'}`}>
                  <HelpCircle size={18} strokeWidth={2.5} />
                </div>
                <h3 className={`font-black text-lg ${isDarkMode ? 'text-red-200' : 'text-red-800'}`}>Why?</h3>
              </div>

              <div className="space-y-2">
                {actionReasons.slice(0, 3).map((reason) => (
                  <div key={reason.id} className={`flex items-start gap-2 text-sm font-semibold leading-relaxed ${isDarkMode ? 'text-red-200/90' : 'text-red-800/90'}`}>
                    <span className={`mt-2 w-1.5 h-1.5 rounded-full shrink-0 ${isDarkMode ? 'bg-red-400' : 'bg-red-600'}`} />
                    <span>{reason.label}</span>
                  </div>
                ))}
              </div>
            </div>
          )}

        </section>

        {/* 2. KEY RESULTS */}
        <section className={`${theme.bgCard} rounded-3xl p-4 ${theme.cardShadow}`}>
          <div className="flex items-center justify-between mb-3">
            <h3 className={`${isDarkMode ? P.textLight : P.textMain} font-black text-lg flex items-center gap-2`}>
              <Activity size={19} /> Key results
            </h3>
            {scanConfidence && (
              <span className={`text-xs font-bold px-3 py-1.5 rounded-full ${
                scanConfidence === 'High'
                  ? (isDarkMode ? 'bg-emerald-950 text-emerald-200' : 'bg-emerald-50 text-emerald-800')
                  : scanConfidence === 'Low'
                    ? (isDarkMode ? 'bg-red-950 text-red-200' : 'bg-red-50 text-red-800')
                    : (isDarkMode ? 'bg-amber-950 text-amber-200' : 'bg-amber-50 text-amber-800')
              }`}>
                Scan confidence: {scanConfidence}
              </span>
            )}
          </div>

          <div className="space-y-3">
            <ResultRow
              label="Gestational age"
              value={gaValueUI}
              alert={referral.highGAUncertainty}
              theme={theme}
              isDarkMode={isDarkMode}
            />

            <ResultRow
              label="Fetal weight"
              value={efwValueUI}
              alert={referral.highEFWUncertainty || referral.abnormalGrowth}
              theme={theme}
              isDarkMode={isDarkMode}
            />

            <ResultRow
              label="Baby position"
              value={friendlyFetalPosition(data.fetal_position)}
              note={referral.nonCephalicLate ? 'Needs review under local protocol' : null}
              alert={referral.nonCephalicLate}
              onClick={() => setExpandedParam(expandedParam === 'fetal' ? null : 'fetal')}
              expanded={expandedParam === 'fetal'}
              theme={theme}
              isDarkMode={isDarkMode}
            >
              {!fetalImageError && (
                <div className="mt-4 pt-4 border-t border-black/10 dark:border-white/10">
                  <p className={`text-xs font-bold mb-2 flex items-center gap-2 ${referral.nonCephalicLate ? P.alertTextMain : theme.textSub}`}>
                    <Camera size={14} /> Check scan image
                  </p>
                  <img
                    src="/fetal_position.png"
                    alt="Fetal position scan image"
                    className="w-full h-auto max-h-64 object-contain rounded-xl border border-black/10 shadow-inner bg-black/5"
                    onError={() => setFetalImageError(true)}
                  />
                </div>
              )}
            </ResultRow>

            <ResultRow
              label="Placenta"
              value={friendlyPlacentaPosition(data.placenta_position)}
              note={referral.lowLyingLate ? 'Needs review under local protocol' : null}
              alert={referral.lowLyingLate}
              onClick={() => setExpandedParam(expandedParam === 'placenta' ? null : 'placenta')}
              expanded={expandedParam === 'placenta'}
              theme={theme}
              isDarkMode={isDarkMode}
            >
              <div className="mt-4 pt-4 border-t border-black/10 dark:border-white/10">
                <p className={`text-xs font-bold mb-2 flex items-center gap-2 ${referral.lowLyingLate ? P.alertTextMain : theme.textSub}`}>
                  <Camera size={14} /> Scan image: Placenta highlighted in yellow
                </p>
                <img
                  src={placentaTopFrameUrl || '/mock_image_placenta_roi.png'}
                  alt="Placenta scan image"
                  className="w-full h-auto max-h-64 object-contain rounded-xl border border-black/10 shadow-inner bg-black"
                  onError={(e) => {
                    if (!placentaImageError) {
                      setPlacentaImageError(true);
                      e.currentTarget.src = '/mock_image_placenta_roi.png';
                    }
                  }}
                />
                <p className={`text-xs mt-2 ${theme.textSub}`}>
                  {placentaScanCaption}
                </p>
              </div>
            </ResultRow>
          </div>
        </section>

        {/* 3. ONLY SHOW EXTRA DETAIL WHEN REQUESTED */}
        <section className={`${isDarkMode ? 'bg-gray-800/60 border-gray-700' : 'bg-gray-50 border-gray-200'} border rounded-3xl p-4`}>
          <button
            type="button"
            onClick={() => setIsOverviewExpanded(!isOverviewExpanded)}
            className="w-full flex items-center justify-between text-left min-h-[48px]"
          >
            <span className={`font-black text-base flex items-center gap-2 ${theme.textMain}`}>
              <Info size={17} /> More details
            </span>
            {isOverviewExpanded ? <ChevronUp size={20} className={theme.textSub} /> : <ChevronDown size={20} className={theme.textSub} />}
          </button>

          {isOverviewExpanded && (
            <div className={`mt-3 text-sm leading-relaxed ${theme.textSub}`}>
              {(referral.highGAUncertainty || referral.highEFWUncertainty) && (
                <div className={`mb-4 p-3 rounded-2xl ${isDarkMode ? 'bg-amber-950/40' : 'bg-amber-50'}`}>
                  <p className={`font-bold mb-1 ${isDarkMode ? 'text-amber-200' : 'text-amber-900'}`}>About the estimate</p>
                  <p>{referral.highGAUncertainty ? 'Pregnancy age is less certain. ' : ''}{referral.highEFWUncertainty ? 'Baby weight is less certain. ' : ''}Use local clinical protocol when deciding what to do next.</p>
                </div>
              )}

              <div className="prose prose-sm max-w-none dark:prose-invert">
                <ReactMarkdown
                  components={{
                    strong: ({node, ...props}) => <span className="font-bold" {...props} />,
                    p: ({node, ...props}) => <p className="mb-2 last:mb-0 break-words whitespace-pre-wrap" {...props} />,
                    ul: ({node, ...props}) => <ul className="list-disc ml-4 mb-2" {...props} />,
                    li: ({node, ...props}) => <li className="mb-1" {...props} />
                  }}
                >
                  {safeOverview}
                </ReactMarkdown>
              </div>

              <p className="text-xs italic mt-4 opacity-75">
                AI result for support only. Follow local clinical protocol.
              </p>
            </div>
          )}
        </section>
      </div>

      {/* 4. SIMPLE, CONSISTENT SAVE AREA */}
      <div className={`p-4 pt-3 ${theme.bgCard} shrink-0 rounded-t-3xl ${theme.footerShadow} flex flex-col gap-2 z-10`}>
        <button
          type="button"
          onClick={() => setShowNameModal(true)}
          disabled={isGeneratingPDF}
          className={`w-full min-h-[48px] font-bold py-3 flex items-center justify-center gap-2 text-base rounded-xl active:scale-95 transition-transform ${
            isGeneratingPDF ? 'opacity-50 cursor-wait' : ''
          } ${isDarkMode ? 'text-gray-200 bg-gray-700/60' : 'text-gray-700 bg-gray-100'}`}
        >
          <Download size={19} /> {isGeneratingPDF ? 'Making report…' : 'Save PDF report'}
        </button>

        {isViewingHistory ? (
          <button
            type="button"
            onClick={onBackToHistory}
            className={`w-full min-h-[56px] ${P.bgBadge} text-white font-black py-4 rounded-2xl shadow-sm flex items-center justify-center gap-3 text-lg active:scale-[0.99] transition-transform`}
          >
            <ArrowLeft size={22} /> Back to patient records
          </button>
        ) : (
          <button
            type="button"
            onClick={onFinish}
            className={`w-full min-h-[56px] ${P.bgBadge} text-white font-black py-4 rounded-2xl shadow-sm flex items-center justify-center gap-3 text-lg active:scale-[0.99] transition-transform`}
          >
            <Save size={22} /> Save result
          </button>
        )}
      </div>

      {/* --- REPORT NAME MODAL --- */}
      {showNameModal && (
        <div className="fixed inset-0 z-[9999] bg-black/60 backdrop-blur-sm flex items-center justify-center p-4">
          <div className={`${theme.bgCard} rounded-3xl w-full max-w-sm overflow-hidden flex flex-col shadow-2xl`}>
            <div className={`flex justify-between items-center p-5 border-b ${isDarkMode ? 'border-gray-700' : 'border-gray-100'}`}>
              <h3 className={`font-black text-xl ${theme.textMain}`}>Save PDF report</h3>
              <button
                type="button"
                onClick={() => setShowNameModal(false)}
                className={`p-3 rounded-full ${isDarkMode ? 'hover:bg-gray-700' : 'hover:bg-gray-100'} transition-colors`}
                aria-label="Close"
              >
                <X size={20} className={theme.textSub}/>
              </button>
            </div>
            <div className="p-5 flex flex-col gap-4">
              <div>
                <label className={`block text-sm font-bold mb-2 ${theme.textSub}`}>File name</label>
                <div className="flex items-center gap-2">
                  <input
                    type="text"
                    value={customFileName}
                    onChange={(e) => setCustomFileName(e.target.value)}
                    className={`flex-grow p-4 min-h-[52px] rounded-xl font-bold border ${isDarkMode ? 'bg-gray-900 border-gray-700 text-white' : 'bg-gray-50 border-gray-200 text-gray-900'} focus:outline-none`}
                    autoFocus
                  />
                  <span className={`font-bold ${theme.textSub}`}>.pdf</span>
                </div>
              </div>
              <button
                type="button"
                onClick={handleExtractReport}
                disabled={!customFileName.trim()}
                className={`w-full min-h-[52px] py-4 rounded-xl font-black text-white transition-transform active:scale-[0.99] ${!customFileName.trim() ? 'bg-gray-400' : P.bgMain}`}
              >
                Save PDF
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );

}