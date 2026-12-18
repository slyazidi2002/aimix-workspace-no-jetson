import React from 'react';
import { Sun, Moon, ClipboardList, Cable, Unplug } from 'lucide-react';

export default function Header({
  title,
  theme,
  P,
  isDarkMode,
  setIsDarkMode,
  isConnected,
  onOpenHistory,
  showHistoryIcon = true,
  onTitleClick,
  disableTitleClick,
  stepNumber,
  stepLabel,
  totalSteps = 4,
}) {
  return (
    <div
      className={`${theme.headerBg} text-white px-4 pb-4 sm:px-5 sm:pb-5 shadow-sm rounded-b-2xl flex flex-col shrink-0 z-10 transition-colors duration-300`}
      style={{ paddingTop: 'max(env(safe-area-inset-top), 1.25rem)' }}
    >
      <div className="flex justify-between items-center mb-3 gap-2">
        {/* BRAND TITLE */}
        <button
          onClick={onTitleClick}
          disabled={disableTitleClick}
          className={`flex items-center transition-all bg-transparent border-none text-left p-0 min-w-0 ${disableTitleClick ? 'cursor-default' : 'hover:opacity-90 active:scale-98 cursor-pointer'}`}
        >
          <h1 className={`text-2xl sm:text-3xl font-black tracking-tight leading-none m-0 truncate ${isDarkMode ? theme.textMain : 'text-white'}`}>
            {title}
          </h1>
        </button>

        {/* ICONS BLOCK */}
        <div className="flex items-center gap-1 sm:gap-2 shrink-0">
          {showHistoryIcon && (
            <button
              onClick={onOpenHistory}
              aria-label="Patient records"
              className="flex items-center justify-center p-1.5 sm:p-2 rounded-full hover:bg-white/20 transition-colors bg-white/10"
            >
              <ClipboardList size={20} className="sm:w-[22px] sm:h-[22px]" />
            </button>
          )}
          <button
            onClick={() => setIsDarkMode(!isDarkMode)}
            aria-label={isDarkMode ? 'Switch to light mode' : 'Switch to dark mode'}
            className="flex items-center justify-center p-1.5 sm:p-2 rounded-full hover:bg-white/20 transition-colors"
          >
            {isDarkMode ? <Sun size={20} className="sm:w-[22px] sm:h-[22px]" /> : <Moon size={20} className="sm:w-[22px] sm:h-[22px]" />}
          </button>
        </div>
      </div>

      {/* AI STATUS — the analysis engine runs inside this app (no cable any more) */}
      <div className="flex gap-2 text-xs font-bold">
        {isConnected ? (
          <div className="flex items-center gap-1.5 bg-white/10 px-3 py-1.5 rounded-full border border-white/20">
            <Cable size={14} className={P.successText} />
            <span>AI ready</span>
          </div>
        ) : (
          <div className="flex items-center gap-1.5 bg-red-500/20 px-3 py-1.5 rounded-full border border-red-500/50 text-red-100 animate-pulse">
            <Unplug size={14} className="text-red-300" />
            <span>AI starting…</span>
          </div>
        )}
      </div>

      {/* STEP PROGRESS — only shown while inside the main patient flow */}
      {stepNumber ? (
        <div className="mt-3">
          <div className="flex items-center gap-2">
            <div className="flex gap-1 flex-1">
              {Array.from({ length: totalSteps }, (_, i) => i + 1).map((n) => (
                <div
                  key={n}
                  className={`h-1.5 flex-1 rounded-full transition-colors ${n <= stepNumber ? 'bg-white' : 'bg-white/25'}`}
                />
              ))}
            </div>
            <span className="text-[11px] font-bold text-white/80 whitespace-nowrap">
              Step {stepNumber} of {totalSteps}
            </span>
          </div>
          {stepLabel && <p className="text-xs text-white/70 font-medium mt-1.5">{stepLabel}</p>}
        </div>
      ) : null}
    </div>
  );
}