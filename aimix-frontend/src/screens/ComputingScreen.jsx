import React, { useState, useEffect, useRef } from 'react';
import { Cpu, AlertTriangle, Activity, WifiOff } from 'lucide-react';
import { fetchPipelineStatus } from '../services/apiService';

// The backend reports its own internal stage names. We translate anything
// recognizable into plain language for the nurse, and fall back to a neutral
// "still working" message rather than showing a raw technical string.
const FRIENDLY_STAGES = [
  { match: /connect/i, text: 'Connecting to the AI device…' },
  { match: /upload|transfer|send/i, text: 'Sending scans to the AI device…' },
  { match: /placenta/i, text: 'Checking the placenta (anterior or posterior)…' },
  { match: /preprocess|prepare|load/i, text: 'Preparing the scans…' },
  { match: /fetal|position|breech/i, text: "Checking the fetal position…" },
  { match: /biometry|measure|weight|efw|ga\b/i, text: 'Taking measurements…' },
  { match: /infer|predict|model|run|pipeline/i, text: 'Reading the scans…' },
  { match: /report|summary|overview/i, text: 'Putting the report together…' },
  { match: /complete|done|finish/i, text: 'Finishing up…' },
];

function toFriendlyStatus(rawMessage) {
  if (!rawMessage) return 'Working on it…';
  const found = FRIENDLY_STAGES.find(({ match }) => match.test(rawMessage));
  return found ? found.text : 'Working on it…';
}

function formatWeeksAndDays(totalDays) {
  if (typeof totalDays !== 'number' || Number.isNaN(totalDays)) return null;
  const rounded = Math.round(totalDays);
  const weeks = Math.floor(rounded / 7);
  const days = rounded - weeks * 7;
  return days === 0 ? `${weeks} weeks` : `${weeks} weeks + ${days} days`;
}

// Turns whatever partial results the backend has revealed so far into a
// short, plain-language teaser list — only showing what's actually ready.
const FETAL_POSITION_LABELS = {
  CEPHALIC: 'Cephalic',
  NON_CEPHALIC: 'Non-cephalic',
  UNCERTAIN: 'Uncertain',
};
// Placenta anterior/posterior model (never low-lying / previa)
const PLACENTA_LABELS = {
  ANTERIOR: 'Anterior',
  POSTERIOR: 'Posterior',
};

function buildTeaserRows(partial) {
  if (!partial) return [];
  const rows = [];

  if (partial.ga_weeks != null) {
    rows.push({ label: 'Age', value: formatWeeksAndDays(partial.ga_weeks * 7) });
  }

  if (partial.efw_grams != null) {
    rows.push({ label: 'Weight', value: `${(partial.efw_grams / 1000).toFixed(1)} kg` });
  }

  if (partial.fetal_position && partial.fetal_position !== 'NOT_AVAILABLE') {
    rows.push({
      label: 'Position',
      value: FETAL_POSITION_LABELS[partial.fetal_position] || partial.fetal_position,
    });
  }

  // Only a real estimate is shown; NOT_AVAILABLE (model off or failed) is left for the report to explain
  if (PLACENTA_LABELS[partial.placenta_position]) {
    rows.push({ label: 'Placenta', value: PLACENTA_LABELS[partial.placenta_position] });
  }

  return rows;
}

export default function ComputingScreen({ theme, P, isDarkMode, fileCount, patientId, scanDate }) {
  const [currentStatus, setCurrentStatus] = useState("Getting started…");
  const [teaser, setTeaser] = useState({});
  const [connectionLost, setConnectionLost] = useState(false);
  const inFlight = useRef(false);

  useEffect(() => {
    let cancelled = false;
    let failures = 0;

    const fetchStatus = async () => {
      // Never stack requests: when the device is slow or unreachable they would pile up
      if (inFlight.current) return;
      inFlight.current = true;
      try {
        const data = await fetchPipelineStatus(patientId, scanDate);
        if (cancelled) return;
        // fetchPipelineStatus answers { status: 'error' } when the device can't be reached
        if (!data || data.status === 'error') throw new Error('No status received');
        failures = 0;
        setConnectionLost(false);
        if (data.message) setCurrentStatus(toFriendlyStatus(data.message));
        if (data.partial) setTeaser(data.partial);
      } catch (_) {
        if (cancelled) return;
        // A single missed poll is normal; several in a row (~7s) means the device is unreachable.
        // Keep polling: the screen recovers by itself as soon as the device is back.
        failures += 1;
        if (failures >= 3) setConnectionLost(true);
      } finally {
        inFlight.current = false;
      }
    };

    const interval = setInterval(fetchStatus, 2500);
    fetchStatus();

    return () => {
      cancelled = true;
      clearInterval(interval);
      inFlight.current = false;
    };
  }, [patientId, scanDate]);

  const teaserRows = buildTeaserRows(teaser);

  return (
    <div className="flex-grow flex flex-col items-center justify-center p-8 text-center transition-colors">

      {/* Animated Spinner */}
      <div className="relative w-32 h-32 mb-8 flex items-center justify-center">
        <div className={`absolute inset-0 border-[10px] ${isDarkMode ? 'border-gray-800' : 'border-gray-200'} rounded-full`}></div>
        <div className={`absolute inset-0 border-[10px] border-transparent border-t-current ${P.textMain} rounded-full animate-spin`}></div>
        <Cpu size={48} className={`${P.textMain} relative z-10`} />
      </div>

      {/* Dynamic Status Text */}
      <h2 className={`text-3xl font-bold ${isDarkMode ? 'text-gray-100' : P.textDark} mb-2 transition-opacity duration-300`}>
        Analyzing
      </h2>
      <p className={`${theme.textSub} mb-6 text-sm font-medium`}>
        Analyzing {fileCount} scan{fileCount === 1 ? '' : 's'}
      </p>

      {/* Real-Time Active Stage Indicator */}
      <div className={`w-full max-w-sm mb-12 p-4 rounded-2xl border ${isDarkMode ? 'bg-gray-800 border-gray-700' : 'bg-white border-gray-200'} shadow-sm flex items-center gap-3`}>
        <Activity size={20} className={`${P.textMain} animate-pulse shrink-0`} />
        <span className={`text-sm font-bold ${isDarkMode ? 'text-gray-200' : 'text-gray-700'} text-left`}>
          {currentStatus}
        </span>
      </div>

      {/* Shown only while the AI device can't be reached; disappears by itself when it's back */}
      {connectionLost && (
        <div className={`w-full max-w-sm mb-6 p-4 rounded-2xl flex items-center gap-3 text-left ${isDarkMode ? 'bg-gray-800 border border-gray-700' : 'bg-amber-50 border border-amber-200'}`}>
          <WifiOff size={20} className="text-amber-500 shrink-0" />
          <span className={`text-sm font-bold ${isDarkMode ? 'text-gray-200' : 'text-gray-700'}`}>
            The on-device AI is not answering. Trying again… Please keep the app open.
          </span>
        </div>
      )}

        {/* Results Teaser: fills in as each model finishes */}
        {teaserRows.length > 0 && (
          <div className="w-full max-w-sm mb-8">
            <p className={`text-xs font-black uppercase tracking-wide mb-2 text-left ${theme.textSub}`}>
              Estimates so far
            </p>
            <div className="flex flex-col gap-2">
              {teaserRows.map((row) => (
                <div
                  key={row.label}
                  className={`flex items-center justify-between gap-3 px-4 py-3 rounded-xl shadow-sm animate-in fade-in slide-in-from-bottom-2 duration-500 ${isDarkMode ? 'bg-gray-800 border border-gray-700' : 'bg-white border border-gray-200'}`}
                >
                  <span className={`text-sm font-bold ${theme.textSub}`}>{row.label}</span>
                  <span className={`text-base font-black whitespace-nowrap ${P.textMain}`}>{row.value}</span>
                </div>
              ))}
            </div>
          </div>
        )}

      {/* Warning Alert Box */}
      <div className={`${isDarkMode ? `bg-gray-800 border-l-4 ${P.alertBorder} shadow-lg` : `${P.alertBgLight} border-none`} p-5 rounded-2xl flex gap-4 text-left max-w-sm`}>
        <AlertTriangle className={`${P.alertTextMain} shrink-0 mt-1`} size={28} />
        <p className={`${isDarkMode ? 'text-gray-200' : P.alertTextDark} font-bold text-sm leading-relaxed`}>
          Please don't close the app or disconnect the tablet until this finishes.
        </p>
      </div>

    </div>
  );
}
