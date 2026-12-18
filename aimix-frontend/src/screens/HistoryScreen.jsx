import React, { useState, useEffect } from 'react';
import { ClipboardList, AlertTriangle, CheckCircle, Search, Clock, ArrowLeft } from 'lucide-react';
import { getAllPatients } from '../services/dbService';

// --- Same formatting as ReportScreen.jsx, so a record reads the same in the list and in its report ---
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

function friendlyFetalPosition(value) {
  if (value === 'CEPHALIC') return 'Cephalic';
  if (value === 'NON_CEPHALIC') return 'Not cephalic';
  if (value === 'NOT_APPLICABLE') return 'Not assessed';
  return 'Not clear';
}

// Same labels as ReportScreen.jsx. Records saved before the placenta model have no value -> "Not assessed".
function friendlyPlacentaPosition(value) {
  if (value === 'ANTERIOR') return 'Anterior';
  if (value === 'POSTERIOR') return 'Posterior';
  if (value === 'NOT_AVAILABLE') return 'Not available';
  return 'Not assessed';          // NOT_APPLICABLE (before 14 weeks) or saved before the placenta model
}

// "34 weeks + 6 days ± 5 days"
function formatGestationalAge(report) {
  const totalDays = typeof report?.ga_days_exact === 'number'
    ? report.ga_days_exact
    : typeof report?.ga_weeks === 'number' ? report.ga_weeks * 7 : null;
  const base = formatWeeksAndDays(totalDays);
  if (!base) return '--';
  const half = ciHalfWidth(report?.ga_ci95_days);
  return half !== null ? `${base} \u00b1 ${half} days` : base;
}

// "2.4 kg ± 0.3 kg"
function formatFetalWeight(report) {
  if (typeof report?.efw_grams !== 'number') return '--';
  const base = `${(report.efw_grams / 1000).toFixed(1)} kg`;
  const half = ciHalfWidth(report?.efw_ci95_grams);
  return half !== null ? `${base} \u00b1 ${Math.round(half / 1000 * 10) / 10} kg` : base;
}

function formatScanDate(timestamp) {
  const d = new Date(timestamp);
  return timestamp && !Number.isNaN(d.getTime()) ? d.toLocaleDateString() : '--';
}

export default function HistoryScreen({ theme, P, isDarkMode, onBack, onSelectPatient, showError }) {
  const [history, setHistory] = useState([]);
  const [searchQuery, setSearchQuery] = useState('');

  useEffect(() => {
    const loadHistory = async () => {
      try {
          const data = await getAllPatients();
          setHistory(data);
        } catch (error) {
           showError(
            "Couldn't load patient records",
            "Your saved patients might not be available right now. Please try again.",
            error.message
          );
        }
    };
    loadHistory();
  }, []);

  const filteredHistory = history.filter((record) => {
    if (!searchQuery) return true;

    const lowerQuery = searchQuery.toLowerCase();
    return (
      (record.patientId && String(record.patientId).toLowerCase().includes(lowerQuery)) ||
      (record.patientAge && String(record.patientAge).toLowerCase().includes(lowerQuery))
    );
  });

  return (
    <div className="flex-grow flex flex-col overflow-y-auto pb-24">

      {/* STICKY HEADER ZONE */}
      <div className={`sticky top-0 z-20 px-4 pt-6 pb-4 flex flex-col gap-4 ${isDarkMode ? 'bg-gray-900/90' : 'bg-gray-50/90'} backdrop-blur-md`}>

        <div className="flex justify-between items-center">
          <div className="flex items-center gap-2">
            <button
              onClick={onBack}
              aria-label="Back to patient details"
              className={`p-2 -ml-2 rounded-full transition-colors active:scale-95 ${isDarkMode ? 'hover:bg-gray-800' : 'hover:bg-gray-200'} ${theme.textMain}`}
            >
              <ArrowLeft size={26} strokeWidth={2.5} />
            </button>
            <h2 className={`text-2xl font-bold ${isDarkMode ? 'text-gray-100' : P.textDark}`}>Patient records</h2>
          </div>
          <div className={`flex items-center gap-2 ${theme.textSub} text-xs font-bold px-3 py-1.5 rounded-full ${isDarkMode ? 'bg-gray-800' : 'bg-gray-200'}`}>
            <ClipboardList size={14} /> {filteredHistory.length}
          </div>
        </div>

        <div className="relative">
          <div className="absolute inset-y-0 left-0 pl-4 flex items-center pointer-events-none">
            <Search size={18} className={theme.inputIcon} />
          </div>
          <input
            type="text"
            placeholder="Search by ID or age..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className={`w-full pl-12 pr-4 py-3 ${theme.inputBg} rounded-xl shadow-sm focus:ring-2 text-sm ${theme.textMain} border-none outline-none`}
          />
        </div>
      </div>

      {/* THE SCROLLABLE LIST */}
      <div className="px-4 flex flex-col gap-5 pt-2">
        {filteredHistory.length === 0 ? (
          <div className={`flex flex-col items-center justify-center py-12 ${theme.textSub}`}>
            <ClipboardList size={48} className="mb-4 opacity-20" />
            <p>{searchQuery ? "No records match that search." : "No patient records yet."}</p>
          </div>
        ) : (
          filteredHistory.map((record, index) => {
            const report = record.reportData;
            // Same rule as the report screen: REFER when the backend says so, or when the baby is
            // non-cephalic from 34 weeks (referral rule 3; also covers records saved before it set REFER).
            const nonCephalicLate = report?.fetal_position === 'NON_CEPHALIC' && report?.ga_weeks >= 34;
            const shouldRefer = report?.recommended_action === 'REFER' || report?.flag_refer === true || nonCephalicLate;

            let badgeLabel = 'ROUTINE';
            let badgeStyle = P.successBg + ' text-white';
            let BadgeIcon = CheckCircle;

            if (shouldRefer) {
              badgeLabel = 'REFER';
              badgeStyle = P.alertBgMain + ' text-white';
              BadgeIcon = AlertTriangle;
            }

            return (
              <div
                key={`${record.patientId}-${record.timestamp ?? index}`}
                onClick={() => onSelectPatient(record)}
                className={`${theme.bgCard} rounded-2xl p-5 ${theme.cardShadow} flex flex-col gap-3 transition-all active:scale-[0.98] cursor-pointer hover:shadow-md border-2 border-transparent hover:${P.borderLight}`}
              >
                <div className="flex justify-between items-start">
                  <div>
                    <h3 className={`font-bold text-xl ${theme.textMain}`}>{record.patientId}</h3>
                    <p className={`text-xs ${theme.textSub} flex items-center gap-1.5 mt-1.5`}><Clock size={12}/> Scanned: {formatScanDate(record.timestamp)}</p>
                  </div>

                  <div className={`px-2.5 py-1.5 rounded-md text-[10px] tracking-wide font-bold flex items-center gap-1.5 ${badgeStyle}`}>
                    <BadgeIcon size={14}/> {badgeLabel}
                  </div>
                </div>

                <div className={`flex flex-wrap gap-y-4 w-full mt-3 pt-4 border-t ${isDarkMode ? 'border-gray-700' : 'border-gray-100'}`}>

                  <div className="flex flex-col gap-1 w-1/3">
                    <span className={`text-[10px] uppercase font-bold tracking-wider ${theme.textSub}`}>Age</span>
                    <span className={`font-bold text-base ${theme.textMain}`}>{record.patientAge || '--'}</span>
                  </div>

                  <div className="flex flex-col gap-1 w-1/3">
                    <span className={`text-[10px] uppercase font-bold tracking-wider ${theme.textSub}`}>BMI</span>
                    <span className={`font-bold text-base ${theme.textMain}`}>{record.bmi || '--'}</span>
                  </div>

                  <div className="flex flex-col gap-1 w-1/3 text-right">
                    <span className={`text-[10px] uppercase font-bold tracking-wider ${theme.textSub}`}>SFH</span>
                    <span className={`font-bold text-base ${theme.textMain}`}>
                      {record.fundusHeight ? `${record.fundusHeight}cm` : '--'}
                    </span>
                  </div>

                  <div className="flex flex-col gap-1 w-full">
                    <span className={`text-[10px] uppercase font-bold tracking-wider ${theme.textSub}`}>Gestational age</span>
                    <span className={`font-bold text-base ${theme.textMain}`}>{formatGestationalAge(report)}</span>
                  </div>

                  <div className="flex flex-col gap-1 w-1/2">
                    <span className={`text-[10px] uppercase font-bold tracking-wider ${theme.textSub}`}>Fetal weight</span>
                    <span className={`font-bold text-base whitespace-nowrap ${theme.textMain}`}>{formatFetalWeight(report)}</span>
                  </div>

                  <div className="flex flex-col gap-1 w-1/2 text-right">
                    <span className={`text-[10px] uppercase font-bold tracking-wider ${theme.textSub}`}>Fetal position</span>
                    <span className={`font-bold text-base whitespace-nowrap ${theme.textMain}`}>{friendlyFetalPosition(report?.fetal_position)}</span>
                  </div>

                  <div className="flex flex-col gap-1 w-1/2">
                    <span className={`text-[10px] uppercase font-bold tracking-wider ${theme.textSub}`}>Placenta</span>
                    <span className={`font-bold text-base whitespace-nowrap ${theme.textMain}`}>{friendlyPlacentaPosition(report?.placenta_position)}</span>
                  </div>

                  <div className="flex flex-col gap-1 w-1/2 text-right">
                    <span className={`text-[10px] uppercase font-bold tracking-wider ${theme.textSub}`}>EDD</span>
                    <span className={`font-bold text-base whitespace-nowrap ${theme.textMain}`}>{record.edd || '--'}</span>
                  </div>

                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
