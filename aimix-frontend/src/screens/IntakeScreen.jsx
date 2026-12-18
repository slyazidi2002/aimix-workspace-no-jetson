import React from 'react';
import { User, Calendar, Hash, ArrowRight, Ruler, Activity, Scale } from 'lucide-react';

export default function IntakeScreen({
    theme,
    P,
    isDarkMode,
    patientId,
    setPatientId,
    patientAge,
    setPatientAge,
    fundusHeight,
    setFundusHeight,
    weight,
    setWeight,
    height,
    setHeight,
    bmi,
    edd,
    setEdd,
    onStart,
    sweepCount,
    setSweepCount,
    showError,
    isJetsonConnected,
    scanDate,
    setScanDate
}) {
    // Weight and height are what's actually measured at the bedside — BMI is
    // calculated automatically from them (see App.jsx).
    const isReady = patientId && patientAge && fundusHeight && bmi;

    const handleStartClick = () => {
        if (!isJetsonConnected) {
            showError(
                "The AI is still starting",
                "The analysis engine runs on this phone and takes a few seconds to start after the app opens.\n\nWait until the top bar shows 'AI ready', then try again. If it doesn't appear within a minute, close the app completely and open it again.",
                "Health check of the on-device backend failed (http://127.0.0.1:8081/api/health). See logcat tags python.stdout / python.stderr / AIMIX-Backend."
            );
            return;
        }
        onStart();
    };

    return (
        <>
            <div className="p-6 flex-grow flex flex-col overflow-y-auto">
                <h2 className={`text-2xl font-bold ${isDarkMode ? 'text-gray-100' : P.textDark} mb-2 mt-2`}>Patient details</h2>
                <p className={`${theme.textSub} text-sm mb-8`}>Fill in these details to start the scan.</p>

                <div className="space-y-6">

                    {/* ROW 1: Hospital ID & Age */}
                    <div className="grid grid-cols-5 gap-4">
                        {/* Hospital ID */}
                        <div className="col-span-3">
                            <label className={`block text-sm font-bold ${theme.textLabel} mb-2 ml-1 truncate`}>Hospital ID</label>
                            <div className="relative">
                                <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none">
                                    <Hash size={18} className={theme.inputIcon} />
                                </div>
                                <input
                                    type="text"
                                    value={patientId}
                                    onChange={(e) => setPatientId(e.target.value.trim())}
                                    className={`w-full pl-10 pr-2 py-4 ${theme.inputBg} rounded-2xl shadow-sm focus:ring-2 text-sm font-bold ${theme.textMain} border-none outline-none`}
                                    placeholder="ID-123"
                                />
                            </div>
                        </div>

                        {/* Patient Age */}
                        <div className="col-span-2">
                            <label className={`block text-sm font-bold ${theme.textLabel} mb-2 ml-1 truncate`}>Age (Yrs)</label>
                            <div className="relative">
                                <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none">
                                    <User size={18} className={theme.inputIcon} />
                                </div>
                                <input
                                    type="number"
                                    value={patientAge}
                                    onChange={(e) => setPatientAge(e.target.value.trim())}
                                    className={`w-full pl-10 pr-2 py-4 ${theme.inputBg} rounded-2xl shadow-sm focus:ring-2 focus:ring-${P.bgBadge?.split('-')[1]}-500 text-sm font-bold ${theme.textMain} border-none transition-all ${isDarkMode ? '[color-scheme:dark]' : '[color-scheme:light]'}`}
                                    placeholder="e.g., 28"
                                />
                            </div>
                        </div>
                    </div>

                    {/* Date of Sweep (Full Width) */}
                    <div>
                        <label className={`block text-sm font-bold ${theme.textLabel} mb-2 ml-1`}>Date of scan</label>
                        <div className="relative">
                            <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none">
                                <Calendar size={18} className={theme.inputIcon} />
                            </div>
                            <input
                                type="date"
                                value={scanDate}
                                onChange={(e) => setScanDate(e.target.value.trim())}
                                className={`w-full pl-10 pr-2 py-4 [&::-webkit-calendar-picker-indicator]:mr-2 ${theme.inputBg} rounded-2xl shadow-sm focus:ring-2 text-sm font-bold ${theme.textMain} border-none transition-all ${isDarkMode ? '[color-scheme:dark]' : '[color-scheme:light]'}`}
                            />
                        </div>
                    </div>

                    {/* ROW 2: Weight & Height */}
                    <div className="grid grid-cols-2 gap-4">
                        {/* Weight */}
                        <div>
                            <label className={`block text-sm font-bold ${theme.textLabel} mb-2 ml-1 truncate`}>Weight (kg)</label>
                            <div className="relative">
                                <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none">
                                    <Scale size={18} className={theme.inputIcon} />
                                </div>
                                <input
                                    type="number"
                                    step="0.1"
                                    value={weight}
                                    onChange={(e) => setWeight(e.target.value.trim())}
                                    className={`w-full pl-10 pr-2 py-4 ${theme.inputBg} rounded-2xl shadow-sm focus:ring-2 focus:ring-${P.bgBadge?.split('-')[1]}-500 text-sm font-bold ${theme.textMain} border-none transition-all ${isDarkMode ? '[color-scheme:dark]' : '[color-scheme:light]'}`}
                                    placeholder="e.g., 62"
                                />
                            </div>
                        </div>

                        {/* Height */}
                        <div>
                            <label className={`block text-sm font-bold ${theme.textLabel} mb-2 ml-1 truncate`}>Height (cm)</label>
                            <div className="relative">
                                <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none">
                                    <Ruler size={18} className={theme.inputIcon} />
                                </div>
                                <input
                                    type="number"
                                    value={height}
                                    onChange={(e) => setHeight(e.target.value.trim())}
                                    className={`w-full pl-10 pr-2 py-4 ${theme.inputBg} rounded-2xl shadow-sm focus:ring-2 focus:ring-${P.bgBadge?.split('-')[1]}-500 text-sm font-bold ${theme.textMain} border-none transition-all ${isDarkMode ? '[color-scheme:dark]' : '[color-scheme:light]'}`}
                                    placeholder="e.g., 160"
                                />
                            </div>
                        </div>
                    </div>

                    {/* BMI (Single Row) */}
                    <div>
                        <label className={`block text-sm font-bold ${theme.textLabel} mb-2 ml-1`}>BMI (calculated)</label>
                        <div className="relative">
                            <div className="absolute inset-y-0 left-0 pl-4 flex items-center pointer-events-none">
                                <Activity size={20} className={theme.inputIcon} />
                            </div>
                            <div
                                className={`w-full pl-12 pr-4 py-4 rounded-2xl text-lg font-bold flex items-center ${isDarkMode ? 'bg-gray-900 text-gray-400' : 'bg-gray-100 text-gray-500'}`}
                            >
                                {bmi || '—'}
                            </div>
                        </div>
                    </div>

                    {/* Fundus Height (Full Width) */}
                    <div>
                        <label className={`block text-sm font-bold ${theme.textLabel} mb-2 ml-1`}>Fundus height (cm)</label>
                        <div className="relative">
                            <div className="absolute inset-y-0 left-0 pl-4 flex items-center pointer-events-none">
                                <Ruler size={20} className={theme.inputIcon} />
                            </div>
                            <input
                                type="number"
                                value={fundusHeight}
                                onChange={(e) => setFundusHeight(e.target.value.trim())}
                                className={`w-full pl-12 pr-2 py-4 ${theme.inputBg} rounded-2xl shadow-sm focus:ring-2 focus:ring-${P.bgBadge?.split('-')[1]}-500 text-sm font-bold ${theme.textMain} border-none transition-all ${isDarkMode ? '[color-scheme:dark]' : '[color-scheme:light]'}`}
                                placeholder="e.g., 24"
                            />
                        </div>
                        <p className={`${theme.textSub} text-xs mt-2 ml-1 font-medium`}>This decides how many scans we'll need (6 or 10).</p>
                    </div>

                    {/* Estimated Due Date (Full Width, Optional) */}
                    <div>
                        <label className={`block text-sm font-bold ${theme.textLabel} mb-2 ml-1`}>Estimated Due Date (Optional)</label>
                        <div className="relative">
                            <div className="absolute inset-y-0 left-0 pl-4 flex items-center pointer-events-none">
                                <Calendar size={20} className={theme.inputIcon} />
                            </div>
                            <input
                                type="date"
                                value={edd || ''}
                                onChange={(e) => setEdd(e.target.value)}
                                className={`w-full pl-12 pr-2 py-4 [&::-webkit-calendar-picker-indicator]:mr-2 ${theme.inputBg} rounded-2xl shadow-sm focus:ring-2 focus:ring-${P.bgBadge?.split('-')[1]}-500 text-sm font-bold ${theme.textMain} border-none transition-all ${isDarkMode ? '[color-scheme:dark]' : '[color-scheme:light]'}`}
                            />
                        </div>
                    </div>

                </div>
            </div>

            {/* Submit Button */}
            <div className={`p-5 ${theme.bgCard} shrink-0 rounded-t-3xl ${theme.footerShadow}`}>
                <button
                    onClick={handleStartClick}
                    disabled={!isReady}
                    className={`w-full font-bold py-5 rounded-2xl shadow-sm transition-all text-xl flex items-center justify-center gap-3 ${isReady ? `${P.bgBadge} text-white hover:opacity-90 active:scale-95` : `${isDarkMode ? 'bg-gray-700 text-gray-500' : 'bg-gray-200 text-gray-400'} cursor-not-allowed`}`}
                >
                    Start scanning <ArrowRight size={24} />
                </button>
            </div>
        </>
    );
}