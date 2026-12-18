import React, { useState, useRef, useEffect } from 'react';
import { Bot, X, Send, ShieldAlert } from 'lucide-react';
import { sendChatMessage, fetchChatHistoryFromJetson } from '../services/apiService';
import ReactMarkdown from 'react-markdown';


// Privacy notice (research protocol): nurses must never type identifiable information, about the patient or
// about themselves. Shown at the top of the chat for every patient; it does not block the chat (no "OK" needed)
// and can be closed with its X. Closing it hides it for THIS patient only (until the app is closed): the next
// patient gets it again.
const privacyNoticeKey = (patientId, scanDate) => `aimix_privacy_notice_closed_${patientId || 'none'}_${scanDate || ''}`;
const readNoticeClosed = (key) => {
  try { return sessionStorage.getItem(key) === '1'; } catch (e) { return false; }
};
const saveNoticeClosed = (key) => {
  try { sessionStorage.setItem(key, '1'); } catch (e) { /* storage unavailable: it just shows again next time */ }
};

// Typed text that looks like personal data: an e-mail address, or a phone / ID number (9+ digits, spaces or
// dashes allowed). Only used to remind the nurse; the message can still be sent after she checks it.
// Clinical numbers (1450 g, 32 weeks, 0.71) are too short to match.
const PERSONAL_DATA_PATTERN = /[^\s@]+@[^\s@]+\.[^\s@]+|\+?\d(?:[\s-]?\d){8,}/;

const GREETING_MESSAGE = {
  sender: 'bot',
  text: 'Hello! I am your **AIMIX** assistant. How can I help you with this scan?'
};

// 1. ADD THE TWO NEW PROPS AT THE END: currentScreen, activeSweep
export default function Chatbot({ isOpen, onClose, aiReportData, theme, P, isDarkMode, bottomOffset, patientId, scanDate, currentScreen, activeSweep }) {
    const [chatInput, setChatInput] = useState('');
    const [isAiTyping, setIsAiTyping] = useState(false);
    const [chatMessages, setChatMessages] = useState([GREETING_MESSAGE]);

    const chatScrollRef = useRef(null);

    const noticeKey = privacyNoticeKey(patientId, scanDate);
    const [privacyNoticeClosed, setPrivacyNoticeClosed] = useState(() => readNoticeClosed(noticeKey));
    // A new patient (or exam date) shows the notice again
    useEffect(() => { setPrivacyNoticeClosed(readNoticeClosed(noticeKey)); }, [noticeKey]);
    const closePrivacyNotice = () => { saveNoticeClosed(noticeKey); setPrivacyNoticeClosed(true); };
    const inputLooksPersonal = PERSONAL_DATA_PATTERN.test(chatInput);

    useEffect(() => {
        const syncHistory = async () => {
            if (!patientId) return;
            if (!scanDate) return;

            try {
                const dbHistory = await fetchChatHistoryFromJetson(patientId, scanDate);

                if (dbHistory && dbHistory.length > 0) {
                    setChatMessages([GREETING_MESSAGE, ...dbHistory]);
                }

                localStorage.setItem(`chat_${patientId}`, JSON.stringify(dbHistory));
            } catch (error) {
                console.warn("Backend unreachable, attempting to load from local storage.");
                const localHistory = localStorage.getItem(`chat_${patientId}`);
                if (localHistory) {
                    const parsed = JSON.parse(localHistory);
                    if (parsed.length > 0) {
                        setChatMessages(parsed);
                    }
                }
            }
        };

        syncHistory();
    }, [patientId, scanDate]); // Also added scanDate as a dependency just to be safe



    useEffect(() => {
        if (chatScrollRef.current) {
            chatScrollRef.current.scrollTop = chatScrollRef.current.scrollHeight;
        }
    }, [chatMessages, isAiTyping]);


    const handleSendMessage = async () => {
        if (!chatInput.trim()) return;

        const userText = chatInput;
        setChatInput('');
        setChatMessages((prev) => [...prev, { sender: 'user', text: userText }]);
        setIsAiTyping(true);

        try {
            // 2. PASS THE PROPS INTO THE API CALL
            const responseData = await sendChatMessage(
                userText,
                aiReportData || {},
                patientId,
                currentScreen,
                activeSweep
            );

            setIsAiTyping(false);

            setChatMessages((prev) => [
                ...prev,
                {
                    sender: 'bot',
                    text: responseData.reply || responseData,
                    sources: responseData.sources || []
                }
            ]);
        } catch (error) {
            setIsAiTyping(false);
            setChatMessages((prev) => [...prev, { sender: 'bot', text: "Sorry, I couldn't reach AIMIX. Please check the connection and try again." }]);
        }
    };

    if (!isOpen) {
        return (
            <button
                onClick={onClose}
                aria-label="Open AIMIX assistant"
                className={`fixed ${bottomOffset || 'bottom-32'} right-4 ${P.bgMain} text-white p-4 rounded-full shadow-lg hover:opacity-90 active:scale-95 z-50 border-2 border-transparent transition-all duration-300`}
            >
                <Bot size={30} />
            </button>
        );
    }

    return (
        <div className={`fixed inset-0 z-[60] ${theme.bgApp} flex flex-col animate-in slide-in-from-bottom-full duration-300`}>
            <div className={`${theme.headerBg} text-white p-5 shrink-0 rounded-b-2xl shadow-sm z-10 flex justify-between items-center`}>
                <div className="flex items-center gap-3">
                    <div className="bg-white/20 p-2 rounded-full"><Bot size={20} /></div>
                    <div>
                        <h3 className="font-bold text-lg leading-tight">AIMIX Assistant</h3>
                        <p className={`${isDarkMode ? 'text-gray-300' : 'text-white/70'} text-xs font-medium`}>Ask about this scan</p>
                    </div>
                </div>
                <button onClick={onClose} aria-label="Close assistant" className="hover:bg-white/20 p-2 rounded-full transition-colors"><X size={28} /></button>
            </div>

            {!privacyNoticeClosed && (
                <div
                    role="note"
                    className={`mx-4 mt-4 shrink-0 flex items-start gap-3 p-3.5 rounded-2xl border text-sm ${isDarkMode ? 'bg-amber-900/30 border-amber-800/60 text-amber-100' : 'bg-amber-50 border-amber-200 text-amber-900'}`}
                >
                    <ShieldAlert size={20} className="shrink-0 mt-0.5" />
                    <div className="flex-1 min-w-0">
                        <p className="font-bold leading-snug">Do not type personal information</p>
                        <p className="mt-1 leading-snug">
                            Never write names, phone numbers, addresses or ID numbers, neither the patient's nor your own.
                            The assistant already knows this scan's results. This tool is part of a research study.
                        </p>
                    </div>
                    <button
                        type="button"
                        onClick={closePrivacyNotice}
                        aria-label="Close privacy notice"
                        className="shrink-0 p-1.5 -m-1 rounded-full opacity-70 hover:opacity-100"
                    >
                        <X size={18} />
                    </button>
                </div>
            )}

            <div ref={chatScrollRef} className="p-4 overflow-y-auto overflow-x-hidden flex flex-col gap-5 flex-grow pt-6">
                {chatMessages.map((msg, index) => (
                    <div key={index} className={`flex w-full min-w-0 ${msg.sender === 'user' ? 'justify-end' : 'justify-start'}`}>

                        <div className={`flex items-start gap-2 max-w-[85%] min-w-0 ${msg.sender === 'user' ? 'flex-row-reverse' : ''}`}>

                            {msg.sender === 'bot' && (
                                <div className={`${isDarkMode ? 'bg-gray-800' : P.bgLight} ${P.textMain} p-2 rounded-full shrink-0 mt-1`}>
                                    <Bot size={16} />
                                </div>
                            )}

                            <div className={`${msg.sender === 'user' ? `${theme.userMsgBg} text-white rounded-tr-sm` : `${theme.botMsgBg} ${theme.textMain} rounded-tl-sm border border-transparent${isDarkMode ? 'border-gray-600' : ''}`} p-4 rounded-2xl shadow-sm text-base break-words overflow-hidden min-w-0 flex-1`}>
                                {msg.sender === 'user' ? (
                                    msg.text
                                ) : (
                                    <>
                                        <ReactMarkdown
                                            components={{
                                                strong: ({node, ...props}) => <span className="font-bold" {...props} />,
                                                p: ({node, ...props}) => <p className="mb-2 last:mb-0 break-words whitespace-pre-wrap" {...props} />,
                                                ul: ({node, ...props}) => <ul className="list-disc ml-4 mb-2" {...props} />,
                                                li: ({node, ...props}) => <li className="mb-1" {...props} />
                                            }}
                                        >
                                            {msg.text}
                                        </ReactMarkdown>

                                        {msg.sources && msg.sources.length > 0 && (
                                            <div className={`mt-3 pt-3 border-t ${isDarkMode ? 'border-gray-700' : 'border-gray-300'}`}>
                                                <p className={`text-[10px] font-semibold uppercase tracking-wider mb-2 ${isDarkMode ? 'text-gray-400' : 'text-gray-500'}`}>
                                                    Sources
                                                </p>
                                                <div className="flex flex-col gap-2">
                                                    {msg.sources.map((src, i) => (
                                                        <div key={i} className={`flex flex-col gap-1 p-2 rounded-md ${isDarkMode ? 'bg-gray-800 text-gray-200' : 'bg-white/80 text-gray-800'} shadow-sm min-w-0`}>
                                                            <div className="flex items-center justify-between text-xs font-semibold w-full min-w-0 gap-2">
                                                                <span className="truncate flex-1">{src.book}</span>
                                                                <span className={`shrink-0 text-[10px] font-mono px-1.5 py-0.5 rounded ${isDarkMode ? 'bg-gray-700 text-gray-200' : 'bg-gray-200 text-gray-700'}`}>
                                                                    Pg. {src.page}
                                                                </span>
                                                            </div>
                                                            {src.section && (
                                                                <div className={`text-[11px] italic ${isDarkMode ? 'text-gray-400' : 'text-gray-600'} truncate w-full`}>
                                                                    Section: {src.section}
                                                                </div>
                                                            )}
                                                        </div>
                                                    ))}
                                                </div>
                                            </div>
                                        )}
                                    </>
                                )}
                            </div>
                        </div>
                    </div>
                ))}

                {isAiTyping && (
                <div className="flex justify-start mb-4 animate-in fade-in slide-in-from-bottom-2 duration-300">
                    <div className={`p-4 rounded-2xl rounded-tl-sm flex gap-1.5 items-center ${theme.botMsgBg} ${theme.cardShadow} border ${isDarkMode ? 'border-gray-700' : 'border-transparent'}`}>
                    <div className={`w-2 h-2 rounded-full ${P.bgMain} animate-bounce`} style={{ animationDelay: '0ms' }}></div>
                    <div className={`w-2 h-2 rounded-full ${P.bgMain} animate-bounce`} style={{ animationDelay: '150ms' }}></div>
                    <div className={`w-2 h-2 rounded-full ${P.bgMain} animate-bounce`} style={{ animationDelay: '300ms' }}></div>
                    </div>
                </div>
                )}
            </div>

            <div className={`p-5 ${theme.bgCard} shrink-0 flex flex-col gap-2 pb-6 rounded-t-2xl ${theme.footerShadow} z-10`}>
                {inputLooksPersonal && (
                    <p className={`text-xs font-semibold flex items-center gap-1.5 px-2 ${isDarkMode ? 'text-amber-200' : 'text-amber-800'}`}>
                        <ShieldAlert size={14} className="shrink-0" />
                        This looks like personal data (a phone, ID number or e-mail). Please remove it before sending.
                    </p>
                )}
                <div className="flex gap-3 items-center">
                <input
                    type="text"
                    value={chatInput}
                    onChange={(e) => setChatInput(e.target.value)}
                    onKeyPress={(e) => e.key === 'Enter' && handleSendMessage()}
                    placeholder="Ask about the scan (no personal data)"
                    className={`flex-grow ${isDarkMode ? 'bg-gray-700 text-white' : 'bg-gray-100 text-gray-800'} rounded-full px-5 h-14 border-none outline-none focus:ring-2 focus:ring-${P.bgBadge.split('-')[1]}-500 transition-all`}
                />
                <button onClick={handleSendMessage} disabled={!chatInput.trim() || isAiTyping} className={`${!chatInput.trim() || isAiTyping ? 'bg-gray-400' : P.bgBadge} text-white h-14 w-14 flex items-center justify-center rounded-full transition-colors shadow-sm shrink-0`}>
                    <Send size={24} className={chatInput.trim() ? "ml-1" : ""} />
                </button>
                </div>
            </div>
        </div>
    );
}