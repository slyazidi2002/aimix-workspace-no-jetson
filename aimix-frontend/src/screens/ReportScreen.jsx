import React, { useState, useRef, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';
import { Activity, AlertTriangle, CheckCircle, Download, Save, ArrowLeft, X, ChevronDown, ChevronUp, Info, HelpCircle, Camera, Loader2 } from 'lucide-react';
import { jsPDF } from "jspdf";
import { Filesystem, Directory } from '@capacitor/filesystem';
import { Share } from '@capacitor/share';
import { Toast } from '@capacitor/toast';
import HiddenGrowthChart, { GROWTH_REFERENCE_NAME, parseGrowthReferenceCsv } from '../components/HiddenGrowthChart';
// Growth chart reference: the sv3.1 bundle's CSV as it is (INTERGROWTH-21st standard for Hadlock EFW, 18+0 to
// 41+0 weeks, one row per day). "?raw" makes Vite bundle the file as text; it is parsed once, when the app loads.
import growthReferenceCsv from '../../assets/intergrowth21_hadlock_efw_standard.csv?raw';

const referenceData = parseGrowthReferenceCsv(growthReferenceCsv);
import { FileOpener } from '@capacitor-community/file-opener';
import { getPatientFileUrl, fetchOverview } from '../services/apiService';

// The AI overview is written on the AI device AFTER the report is shown (it is the slowest step). While it is
// "pending" the report asks for it every few seconds; it stops when it is done, failed, or after this long.
const OVERVIEW_POLL_MS = 3000;
const OVERVIEW_POLL_MAX_MS = 15 * 60 * 1000;
const OVERVIEW_NOT_READY_PDF_TEXT = "The AI overview was still being written when this report was saved.";

// =========================================================
// REFERRAL LOGIC (V3 UPDATED)
// =========================================================
// Fetal presentation is shown at any gestational age, but a non-cephalic baby is only a referral reason from this
// age (referral rule 3, same value as FETAL_POSITION_REFER_MIN_GA_WEEKS in main.py). Before it the baby is expected
// to turn, so "Not cephalic" is shown as information only.
const FETAL_POSITION_REFER_MIN_GA_WEEKS = 34;
// Placenta anterior/posterior is only assessed from this gestational age (the backend skips the model before it).
const PLACENTA_MIN_GA_WEEKS = 14;

function buildReferralAssessment(data) {
  // A non-cephalic baby from 34 weeks is a REFER (referral rule 3, set by the backend).
  // It is also checked here so results saved before the rule show REFER too.
  const nonCephalicLate = data.fetal_position === 'NON_CEPHALIC' && data.ga_weeks >= FETAL_POSITION_REFER_MIN_GA_WEEKS;
  const shouldRefer = data.recommended_action === 'REFER' || data.flag_refer === true || nonCephalicLate;
  const reasons = [];

  if (data.flag_uncertain) {
    reasons.push({
      id: 'high_uncertainty_ga',
      code: 'high_uncertainty_ga',
      label: 'Gestational age is uncertain'
    });
  }

  // SGA is NOT a reason: since the GA/EFW model sv3.1 it is a research-only output that is never shown and never
  // triggers a referral (flag_sga of results saved before then is ignored too).

  if (nonCephalicLate) {
      reasons.push({
        id: 'non_cephalic',
        code: 'non_cephalic',
        label: `Baby is not cephalic at ${FETAL_POSITION_REFER_MIN_GA_WEEKS}+ weeks`
      });
  }

  return {
    shouldRefer,
    reasons,
    highGAUncertainty: data.flag_uncertain,
    // No EFW or growth alert: the GA/EFW model's only referral flag is the GA uncertainty.
    nonCephalicLate
  };
}

// --- DISPLAY FORMATTING HELPERS ---
function formatWeeksAndDays(totalDays) {
  if (typeof totalDays !== 'number' || Number.isNaN(totalDays)) return null;
  const rounded = Math.round(totalDays);
  const weeks = Math.floor(rounded / 7);
  const days = rounded - weeks * 7;
  const w = `${weeks} ${weeks === 1 ? 'week' : 'weeks'}`;
  return days === 0 ? w : `${w} ${days} ${days === 1 ? 'day' : 'days'}`;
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
  if (b === 'MODERATE' || b === 'MEDIUM') return 'Medium';
  if (b === 'LOW') return 'Low';
  return `${b.charAt(0)}${b.slice(1).toLowerCase()}`;
}

// --- AI OVERVIEW IN THE PDF ---
// jsPDF's built-in Helvetica only has the WinAnsi (Western European) characters. Anything else prints as garbage
// (e.g. "σ" became "Ã"), so the overview is first rewritten into characters the font has.
const PDF_CHAR_REPLACEMENTS = {
  'σ': 'sigma', 'Σ': 'Sigma', 'μ': 'µ', '≥': '>=', '≤': '<=', '≠': '!=', '≈': '~', '→': '->', '←': '<-',
  '⇒': '=>', '−': '-', '‑': '-', '‐': '-', '•': '•', '✓': '', '✔': '', '✗': 'x', '⚠': '!', ' ': ' ',
  ' ': ' ', ' ': ' ', '​': '',
};
const WINANSI_EXTRA = new Set('€‚ƒ„…†‡ˆ‰Š‹ŒŽ‘’“”•–—˜™š›œžŸ');

function pdfSafeText(text) {
  return Array.from(String(text || '').normalize('NFC')).map((ch) => {
    if (PDF_CHAR_REPLACEMENTS[ch] !== undefined) return PDF_CHAR_REPLACEMENTS[ch];
    const code = ch.codePointAt(0);
    if (ch === '\n' || (code >= 0x20 && code <= 0x7e) || (code >= 0xa0 && code <= 0xff) || WINANSI_EXTRA.has(ch)) return ch;
    return '';                                   // emoji and other symbols the font cannot draw
  }).join('');
}

// "Some **bold** text" -> [{text:'Some ', bold:false}, {text:'bold', bold:true}, {text:' text', bold:false}]
function inlineRuns(line) {
  const runs = [];
  const re = /\*\*(.+?)\*\*|__(.+?)__/g;
  let last = 0;
  let m;
  while ((m = re.exec(line)) !== null) {
    if (m.index > last) runs.push({ text: line.slice(last, m.index), bold: false });
    runs.push({ text: m[1] ?? m[2], bold: true });
    last = m.index + m[0].length;
  }
  if (last < line.length) runs.push({ text: line.slice(last), bold: false });
  // single *italic* / _italic_ markers are dropped (no italic in the overview style)
  return runs.map((r) => ({ ...r, text: r.text.replace(/(^|[^*])\*(?!\s)([^*]+?)\*(?!\*)/g, '$1$2').replace(/`/g, '') }));
}

// Draws word by word, switching between normal and bold, wrapping at maxWidth. Returns the new y.
function drawRuns(doc, runs, x, y, maxWidth, { fontSize, lineHeight, color, indent = 0, ensureSpace }) {
  const words = [];
  runs.forEach((r) => r.text.split(/(\s+)/).forEach((w) => { if (w) words.push({ text: w, bold: r.bold }); }));
  let cx = x + indent;
  let first = true;
  doc.setFontSize(fontSize);
  doc.setTextColor(...color);
  y = ensureSpace(y, lineHeight + 1);
  for (const w of words) {
    const isSpace = /^\s+$/.test(w.text);
    doc.setFont('helvetica', w.bold ? 'bold' : 'normal');
    const width = doc.getTextWidth(isSpace ? ' ' : w.text);
    if (isSpace) {
      if (!first) cx += width;
      continue;
    }
    if (!first && cx + width > x + maxWidth) {        // wrap: continue under the text, not under the bullet
      y += lineHeight;
      y = ensureSpace(y, lineHeight + 1);
      cx = x + indent;
    }
    doc.text(w.text, cx, y);
    cx += width;
    first = false;
  }
  return y + lineHeight;
}

// The overview's markdown as it is shown in the app: paragraphs, **bold**, bullet and numbered lists, headings.
function drawMarkdownInPdf(doc, markdown, x, y, maxWidth, ensureSpace, color = [71, 85, 105]) {
  const fontSize = 9.5;
  const lineHeight = 4.8;
  const lines = pdfSafeText(markdown).replace(/\r\n?/g, '\n').split('\n');
  let gap = false;                                     // one blank line = paragraph spacing, never more
  for (const raw of lines) {
    const line = raw.trimEnd();
    if (!line.trim()) { if (!gap) { y += lineHeight * 0.6; gap = true; } continue; }
    gap = false;
    const heading = line.match(/^\s*#{1,6}\s+(.*)$/);
    const bullet = line.match(/^(\s*)[-*+•]\s+(.*)$/);
    const numbered = line.match(/^(\s*)(\d+)[.)]\s+(.*)$/);
    if (heading) {
      y = drawRuns(doc, [{ text: heading[1].replace(/\*\*/g, ''), bold: true }], x, y + 1.5, maxWidth,
        { fontSize: 10.5, lineHeight: 5.4, color: [15, 23, 42], ensureSpace });
    } else if (bullet || numbered) {
      const level = Math.min(2, Math.floor(((bullet ? bullet[1] : numbered[1]) || '').length / 2));
      const marker = bullet ? '•' : `${numbered[2]}.`;
      const text = bullet ? bullet[2] : numbered[3];
      const bx = x + 2 + level * 5;
      y = ensureSpace(y, lineHeight + 1);
      doc.setFont('helvetica', 'normal');
      doc.setFontSize(fontSize);
      doc.setTextColor(...color);
      doc.text(marker, bx, y);
      y = drawRuns(doc, inlineRuns(text), bx, y, maxWidth - (bx - x), { fontSize, lineHeight, color, indent: 5, ensureSpace });
    } else {
      y = drawRuns(doc, inlineRuns(line.trim()), x, y, maxWidth, { fontSize, lineHeight, color, ensureSpace });
    }
  }
  return y;
}

// Placenta anterior/posterior from the placenta A/P model. Low-lying placenta and previa are NOT assessed.
// Results saved before the model existed have no placenta_position -> "Not assessed".
function friendlyPlacentaPosition(value) {
  if (value === 'ANTERIOR') return 'Anterior';
  if (value === 'POSTERIOR') return 'Posterior';
  if (value === 'NOT_AVAILABLE') return 'Not available';
  return 'Not assessed';          // NOT_APPLICABLE (before 14 weeks) and results saved before the model existed
}

function friendlyFetalPosition(value) {
  if (value === 'CEPHALIC') return 'Cephalic';
  if (value === 'NON_CEPHALIC') return 'Not cephalic';
  if (value === 'NOT_APPLICABLE') return 'Not assessed';
  return 'Not clear';
}

// "Sweep 3, frame 85" for the placenta frame chosen by the frame selector
function placentaFrameCaption(frame) {
  if (!frame) return null;
  const parts = [];
  if (frame.sweep_number != null) parts.push(`Sweep ${frame.sweep_number}`);
  if (frame.frame_index != null) parts.push(`frame ${frame.frame_index}`);
  return parts.length ? parts.join(', ') : null;
}

// The frame image with its own error state, keyed by URL so another patient's report never inherits a
// previous "failed to load". No placeholder picture: a stand-in must never be mistaken for the patient's scan.
function PlacentaFrameImage({ url, caption, theme }) {
  const [failed, setFailed] = useState(false);
  return (
    <>
      {failed ? (
        <div className="w-full rounded-xl border border-black/10 p-4 text-sm text-center bg-black/5">
          <p className={theme.textSub}>The frame could not be loaded (is the AI device connected?). Review the sweeps directly.</p>
        </div>
      ) : (
        <img
          src={url}
          alt="Placenta scan frame"
          className="w-full h-auto max-h-64 object-contain rounded-xl border border-black/10 shadow-inner bg-black"
          onError={() => setFailed(true)}
        />
      )}
      {caption && !failed && <p className={`text-xs mt-2 ${theme.textSub}`}>{caption}</p>}
    </>
  );
}

// Downloads the selected frame so it can be embedded in the PDF.
async function loadImageForPdf(url) {
  const res = await fetch(url, { cache: 'no-store' });
  if (!res.ok) throw new Error(`Placenta frame HTTP ${res.status}`);
  const blob = await res.blob();
  const dataUrl = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
  const { w, h } = await new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve({ w: img.naturalWidth, h: img.naturalHeight });
    img.onerror = reject;
    img.src = dataUrl;
  });
  return { dataUrl, w, h };
}


// UPDATED: ResultRow now handles the topRightBadge
function ResultRow({ label, value, note, alert, good, onClick, expanded, children, theme, isDarkMode, topRightBadge }) {
  // Three tones: red = needs attention, green = checked and fine, grey = informational / not judged by the AI.
  const tone = alert ? 'alert' : good ? 'good' : 'neutral';
  const labelCls = { alert: isDarkMode ? 'text-red-200' : 'text-red-800', good: isDarkMode ? 'text-emerald-200' : 'text-emerald-800', neutral: theme.textSub }[tone];
  const valueCls = { alert: isDarkMode ? 'text-red-100' : 'text-red-700', good: isDarkMode ? 'text-emerald-100' : 'text-emerald-900', neutral: theme.textMain }[tone];
  const noteCls = { alert: isDarkMode ? 'text-red-200/80' : 'text-red-700/80', good: isDarkMode ? 'text-emerald-200/80' : 'text-emerald-800/80', neutral: theme.textSub }[tone];

  const content = (
    <>
      <div className="flex items-start justify-between gap-4 w-full">
        <div className="min-w-0 flex-1">
          <div className="flex justify-between items-start w-full gap-2">
            <p className={`font-semibold text-sm shrink-0 pt-0.5 ${labelCls}`}>{label}</p>
            {topRightBadge && (
              <div className="flex items-center flex-wrap justify-end gap-1.5">
                {topRightBadge}
              </div>
            )}
          </div>
          <p className={`font-black text-xl mt-1 leading-tight ${valueCls}`}>{value}</p>
          {note && <p className={`text-xs mt-1 leading-snug ${noteCls}`}>{note}</p>}
        </div>
        {onClick && <div className="shrink-0 pt-0.5">{expanded ? <ChevronUp size={20} className={theme.textSub} /> : <ChevronDown size={20} className={theme.textSub} />}</div>}
      </div>
      {expanded && children}
    </>
  );

  const toneBox = {
    alert: isDarkMode ? 'bg-red-950/50 border border-red-800' : 'bg-red-50 border border-red-200',
    good: isDarkMode ? 'bg-emerald-950/50 border border-emerald-800' : 'bg-emerald-50 border border-emerald-200',
    neutral: isDarkMode ? 'bg-gray-700/50 border border-gray-600/40' : 'bg-gray-100 border border-gray-200',
  }[tone];
  const className = `w-full text-left p-4 rounded-2xl transition-all ${toneBox}`;

  return onClick ? (
    <button type="button" onClick={onClick} className={`${className} active:scale-[0.99]`}>
      {content}
    </button>
  ) : (
    <div className={className}>{content}</div>
  );
}

export default function ReportScreen({ theme, P, isDarkMode, data, patientId, scanDate, onFinish, isViewingHistory, onBackToHistory, showError, onOverviewReady }) {
  const chartRef = useRef(null);
  const [expandedParam, setExpandedParam] = useState(null);
  const [isOverviewExpanded, setIsOverviewExpanded] = useState(false);
  const [isGeneratingPDF, setIsGeneratingPDF] = useState(false);

  // AI overview: may still be "pending" when the report opens (results saved before this update have no
  // overview_status and are treated as done).
  const [overviewText, setOverviewText] = useState(data?.ai_overview ?? null);
  const [overviewStatus, setOverviewStatus] = useState(data?.overview_status || 'done');
  useEffect(() => {                       // another report opened: start from its own overview
    setOverviewText(data?.ai_overview ?? null);
    setOverviewStatus(data?.overview_status || 'done');
  }, [data]);

  useEffect(() => {
    if (overviewStatus !== 'pending' || !patientId) return undefined;
    const examDate = data?.patient_date || scanDate;
    if (!examDate) return undefined;
    let stopped = false;
    const started = Date.now();
    const poll = async () => {
      if (stopped) return;
      const res = await fetchOverview(patientId, examDate);     // null = device not reachable: ask again later
      if (stopped) return;
      if (res && (res.status === 'done' || res.status === 'failed')) {
        setOverviewText(res.ai_overview);
        setOverviewStatus(res.status);
        if (onOverviewReady) onOverviewReady(res.ai_overview, res.status);   // so the saved record gets it
        return;
      }
      if (res && res.status === 'none') {                      // exam cleared or re-run on the device
        setOverviewStatus('failed');
        return;
      }
      if (Date.now() - started > OVERVIEW_POLL_MAX_MS) { setOverviewStatus('failed'); return; }
      timer = setTimeout(poll, OVERVIEW_POLL_MS);
    };
    let timer = setTimeout(poll, OVERVIEW_POLL_MS);
    return () => { stopped = true; clearTimeout(timer); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [overviewStatus, patientId, data?.patient_date, scanDate]);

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

  const overviewPending = overviewStatus === 'pending';
  const safeOverview = overviewText || (overviewPending ? OVERVIEW_NOT_READY_PDF_TEXT
    : overviewStatus === 'failed' ? "The AI overview could not be written for this exam." : "No clinical overview generated.");
  const referral = buildReferralAssessment(data);
  const positionNotAssessed = data.fetal_position === 'NOT_APPLICABLE';   // only results saved before this change
  // Not cephalic before 34 weeks: shown, but no referral (the baby is expected to turn)
  const nonCephalicEarly = data.fetal_position === 'NON_CEPHALIC' && !referral.nonCephalicLate;
  const positionNote = referral.nonCephalicLate
    ? `Not cephalic at ${FETAL_POSITION_REFER_MIN_GA_WEEKS}+ weeks: refer under local protocol`
    : nonCephalicEarly
      ? `Baby non cephalic, rescan recommended to assess presentation.`
      : positionNotAssessed ? 'Not assessed for this exam' : null;

  // --- PLAIN LANGUAGE VALUE TRANSLATIONS ---
  const gaTotalDays = typeof data.ga_days_exact === 'number' ? data.ga_days_exact : typeof data.ga_weeks === 'number' ? data.ga_weeks * 7 : null;
  // The 95% intervals are symmetric (point ± multiplier × sigma, sv3.1 aggregate_exam), so half the width is the "±"
  const gaHalfWidth = ciHalfWidth(data.ga_ci95_days);
  const efwHalfWidth = ciHalfWidth(data.efw_ci95_grams);

  const confLabel = confidenceLabel(data.ga_confidence);

  const baseGaText = formatWeeksAndDays(gaTotalDays) || (typeof data.ga_weeks === 'number' ? `${data.ga_weeks} weeks` : '—');
  const baseEfwKg = typeof data.efw_grams === 'number' ? `${(data.efw_grams / 1000).toFixed(1)} kg` : '—';

  // For the PDF fallback and specific uncertainty strings
  const baseEfwGrams = typeof data.efw_grams === 'number' ? `${Math.round(data.efw_grams)} g` : '—';
  const gaTextDetails = gaHalfWidth !== null ? `${baseGaText}  (± ${gaHalfWidth} days)` : baseGaText;
  const efwTextDetails = efwHalfWidth !== null ? `${baseEfwGrams}  (± ${efwHalfWidth} g)` : baseEfwGrams;

  // Render nodes for the UI that inline the ± directly into the main text
  const gaValueUI = gaHalfWidth !== null ? (
    <span>{baseGaText} <span className="text-base font-bold opacity-75 whitespace-nowrap ml-1">± {gaHalfWidth} days</span></span>
  ) : baseGaText;

  const efwValueUI = efwHalfWidth !== null ? (
    <span>{baseEfwKg} <span className="text-base font-bold opacity-75 whitespace-nowrap ml-1">± {Math.round(efwHalfWidth / 1000 * 10) / 10} kg</span></span>
  ) : baseEfwKg;



  // Placenta: only anterior / posterior is estimated; it never triggers a referral.
  const placentaAssessed = data.placenta_position === 'ANTERIOR' || data.placenta_position === 'POSTERIOR';
  // Frame chosen by the frame selector, saved on the AI device for this exam (placenta_ap_frame.jpg).
  // The exam date in the result picks the right folder, also for records opened from patient records.
  const placentaFrame = data.placenta_position_detail?.frame || null;
  const placentaExamDate = data.patient_date || scanDate;
  const placentaFrameUrl = placentaFrame?.image && patientId && placentaExamDate
    ? getPatientFileUrl(patientId, placentaExamDate, placentaFrame.image, `${placentaFrame.sweep || ''}-${placentaFrame.frame_index}`)
    : null;
  const placentaFrameText = placentaFrameCaption(placentaFrame);
  const placentaTooEarly = data.placenta_position === 'NOT_APPLICABLE';
  const placentaNote = placentaAssessed
    ? 'AI estimate. Low-lying placenta is not assessed: manual review required.'
    : placentaTooEarly
      ? `Only assessed from ${PLACENTA_MIN_GA_WEEKS} weeks of pregnancy. Low-lying placenta is not assessed.`
      : 'Low-lying placenta is not assessed: manual review required.';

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

        const diagnosticsHeight = 76;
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
          addBoxedResult("Fetal weight", efwTextDetails, null, 105, diagY, 80)
        );
        diagY += row1Height + 4;
        // Row 2: fetal position and placenta (the SGA probability is research-only since sv3.1: not in the report)
        Math.max(
          addBoxedResult("Fetal position", friendlyFetalPosition(data.fetal_position),
            referral.nonCephalicLate ? `Not cephalic at ${FETAL_POSITION_REFER_MIN_GA_WEEKS}+ weeks: refer`
              : nonCephalicEarly ? `Before ${FETAL_POSITION_REFER_MIN_GA_WEEKS} weeks: no referral needed` : null, 20, diagY, 80),
          addBoxedResult("Placenta (ant. / post.)", friendlyPlacentaPosition(data.placenta_position),
            placentaTooEarly ? `From ${PLACENTA_MIN_GA_WEEKS} weeks \u00b7 low-lying not assessed` : "Low-lying not assessed", 105, diagY, 80)
        );

        cursorY += diagnosticsHeight + 8;

        const chartImageBase64 = chartRef.current ? chartRef.current.getBase64Image() : null;
        if (chartImageBase64) {
          cursorY = ensureSpace(cursorY, 120);
          doc.setTextColor(15, 23, 42);
          doc.setFontSize(12);
          doc.setFont("helvetica", "bold");
          doc.text("Growth", 20, cursorY);
          drawCard(cursorY + 5, 111);
          doc.addImage(chartImageBase64, 'PNG', 20, cursorY + 10, 170, 95);
          doc.setTextColor(100, 116, 139);
          doc.setFontSize(7.5);
          doc.setFont("helvetica", "normal");
          doc.text(`Reference: ${GROWTH_REFERENCE_NAME} (Stirnemann 2020), 10th / 50th / 90th centiles. ` +
                   'Cross: AI estimate; shaded area: its 95% range. Information only, not a growth assessment.',
                   20, cursorY + 110, { maxWidth: 170 });
          cursorY += 126;
        }

        // Placenta frame chosen by the frame selector (for manual review)
        if (placentaFrameUrl) {
          try {
            const img = await loadImageForPdf(placentaFrameUrl);
            const scale = Math.min(170 / img.w, 90 / img.h);
            const imgW = img.w * scale;
            const imgH = img.h * scale;
            cursorY = ensureSpace(cursorY, imgH + 32);
            doc.setTextColor(15, 23, 42);
            doc.setFontSize(12);
            doc.setFont("helvetica", "bold");
            doc.text("Placenta scan frame", 20, cursorY);
            drawCard(cursorY + 5, imgH + 20);
            doc.addImage(img.dataUrl, 'JPEG', 20 + (170 - imgW) / 2, cursorY + 10, imgW, imgH);
            doc.setTextColor(100, 116, 139);
            doc.setFontSize(7.5);
            doc.setFont("helvetica", "normal");
            doc.text(
              `${placentaFrameText ? placentaFrameText + ' \u00b7 ' : ''}Selected by the AI for manual review. Low-lying placenta are not assessed.`,
              20, cursorY + 10 + imgH + 6
            );
            cursorY += imgH + 30;
          } catch (imgErr) {
            // The report is still useful without the image: say so instead of failing
            console.warn("Could not embed the placenta frame in the PDF:", imgErr);
            cursorY = ensureSpace(cursorY, 14);
            doc.setTextColor(100, 116, 139);
            doc.setFontSize(9);
            doc.setFont("helvetica", "italic");
            doc.text("Placenta scan frame could not be included. Review the sweeps directly.", 20, cursorY);
            cursorY += 12;
          }
        }

        cursorY = ensureSpace(cursorY, 24);
        doc.setTextColor(148, 163, 184);
        doc.setFontSize(10);
        doc.setFont("helvetica", "bold");
        doc.text("Extended AI Overview (supplementary \u2014 not a diagnosis)", 20, cursorY);
        cursorY += 7;

        // Same markdown as on screen (paragraphs, bold, lists, headings), in characters the PDF font can draw,
        // wrapped at the same 170 mm width and left edge as the cards above.
        cursorY = drawMarkdownInPdf(doc, safeOverview, 20, cursorY, 170, ensureSpace);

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

  const scanConfidence = confidenceLabel(data.ga_confidence);
  const actionTitle = referral.shouldRefer ? 'REFER' : 'Continue routine care';
  const actionSub = referral.shouldRefer
    ? 'Follow your local referral protocol.'
    : 'No referral was flagged by this scan.';
  const actionReasons = referral.reasons.length > 0 ? referral.reasons : [];

  const renderConfidenceBadge = () => {
    if (!scanConfidence) return null;
    return (
      <span className={`text-[10px] uppercase tracking-wider font-bold px-2.5 py-1 rounded-md ${
        scanConfidence === 'High'
          ? (isDarkMode ? 'bg-emerald-950 text-emerald-200' : 'bg-emerald-100 text-emerald-800')
          : scanConfidence === 'Low'
            ? (isDarkMode ? 'bg-red-950 text-red-200' : 'bg-red-100 text-red-800')
            : (isDarkMode ? 'bg-amber-950 text-amber-200' : 'bg-amber-50 text-amber-800')
      }`}>
        CONFIDENCE: {scanConfidence}
      </span>
    );
  };

  return (
    <>
      {data && (
        <HiddenGrowthChart ref={chartRef} patientData={data} referenceCurves={referenceData} />
      )}

      <div className="p-4 flex-grow flex flex-col gap-4 overflow-y-auto pb-18 mt-2">

        <section className="flex flex-col gap-3" aria-live="polite">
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

        <section className={`${theme.bgCard} rounded-3xl p-4 ${theme.cardShadow}`}>
          <div className="flex items-center justify-between mb-3">
            <h3 className={`${isDarkMode ? P.textLight : P.textMain} font-black text-lg flex items-center gap-2`}>
              <Activity size={19} /> Key results
            </h3>
            <span className={`text-xs font-black uppercase tracking-wide px-3 py-1.5 rounded-full ${isDarkMode ? 'bg-gray-100 text-gray-900' : `${P.bgMain} text-white`}`}>
              AI estimates
            </span>
          </div>

          <div className="space-y-3">
            <ResultRow
              label="Gestational Age"
              value={gaValueUI}
              alert={referral.highGAUncertainty}
              good={!referral.highGAUncertainty}
              theme={theme}
              isDarkMode={isDarkMode}
              topRightBadge={renderConfidenceBadge()}
            />

            <ResultRow
              label="Fetal Weight"
              value={efwValueUI}
              alert={false}
              theme={theme}
              isDarkMode={isDarkMode}
            />

            <ResultRow
              label="Fetal Position"
              value={friendlyFetalPosition(data.fetal_position)}
              note={positionNote}
              alert={referral.nonCephalicLate}
              good={data.fetal_position === 'CEPHALIC'}
              theme={theme}
              isDarkMode={isDarkMode}
            />

            <ResultRow
              label="Placenta"
              value={friendlyPlacentaPosition(data.placenta_position)}
              note={placentaNote}
              alert={false}
              onClick={placentaFrameUrl ? () => setExpandedParam(expandedParam === 'placenta' ? null : 'placenta') : undefined}
              expanded={expandedParam === 'placenta'}
              theme={theme}
              isDarkMode={isDarkMode}
            >
              <div className="mt-4 pt-4 border-t border-black/10 dark:border-white/10">
                <p className={`text-xs font-bold mb-2 flex items-center gap-2 ${theme.textSub}`}>
                  <Camera size={14} /> Frame most likely to show the placenta
                </p>
                <PlacentaFrameImage
                  key={placentaFrameUrl}
                  url={placentaFrameUrl}
                  caption={`${placentaFrameText ? placentaFrameText + '. ' : ''}Selected by the AI for manual review of the placenta.`}
                  theme={theme}
                />
              </div>
            </ResultRow>
          </div>
        </section>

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
              {referral.highGAUncertainty && (
                <div className={`mb-4 p-3 rounded-2xl ${isDarkMode ? 'bg-amber-950/40' : 'bg-amber-50'}`}>
                  <p className={`font-bold mb-1 ${isDarkMode ? 'text-amber-200' : 'text-amber-900'}`}>About the estimate</p>
                  <p>Pregnancy age is less certain. Use local clinical protocol when deciding what to do next.</p>
                </div>
              )}

              {overviewPending ? (
                <div className={`flex items-center gap-3 p-3 rounded-2xl ${isDarkMode ? 'bg-gray-700/50' : 'bg-white'}`} aria-live="polite">
                  <Loader2 size={20} className={`animate-spin shrink-0 ${P.textMain}`} />
                  <p>
                    <span className={`block font-bold ${theme.textMain}`}>Writing the AI overview…</span>
                    <span className={`block text-sm ${theme.textSub}`}>The results above are ready. This text will appear here in a moment.</span>
                  </p>
                </div>
              ) : (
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
              )}

              <p className="text-xs italic mt-4 opacity-75">
                AI result for support only. Follow local clinical protocol.
              </p>
            </div>
          )}
        </section>
      </div>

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
              {overviewPending && (
                <p role="note" className={`flex items-start gap-2 text-sm font-semibold p-3 rounded-xl ${isDarkMode ? 'bg-amber-900/30 text-amber-200' : 'bg-amber-50 text-amber-800'}`}>
                  <Loader2 size={16} className="animate-spin shrink-0 mt-0.5" />
                  <span>The AI overview is still being written. If you save now, the PDF will not include it.</span>
                </p>
              )}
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