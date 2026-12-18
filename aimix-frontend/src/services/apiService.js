// apiService.js
import { Capacitor } from '@capacitor/core';

// The AI backend (formerly on the Jetson) runs inside this app: embedded Python serving FastAPI on the phone's
// own loopback address (android/.../BackendService.java + python/aimix_launcher.py). It is never reachable from
// the network. Old Jetson setup (USB tethering): "http://192.168.42.129:8000".
const BACKEND_URL = "http://127.0.0.1:8081";
const JETSON_CABLE_IP = BACKEND_URL;   // legacy name used below

// =========================================================
// 0. SHARED HELPERS (timeouts + errors that keep the HTTP status)
// =========================================================
// fetch() never times out on its own: if the Jetson drops mid-request the call can hang forever
// and the app looks frozen. These time limits turn that into a normal (retryable) error.
const TIMEOUT_SHORT = 8000;      // status checks, session init, delete
const TIMEOUT_UPLOAD = 300000;   // copy + QC on the phone's CPU (slower than the Jetson)

const fetchWithTimeout = async (url, options = {}, timeoutMs = TIMEOUT_SHORT) => {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
        return await fetch(url, { ...options, signal: controller.signal });
    } catch (error) {
        // The request to the AI device itself failed (no HTTP answer). Marked so the screens can tell it
        // apart from problems on the tablet (reading the file, a plugin error), which are not connection problems.
        error.fromDevice = true;
        error.status = null;
        throw error;
    } finally {
        clearTimeout(timer);
    }
};

// Error carrying the HTTP status and the backend's `detail` text (e.g. "SESSION_LOST: ...").
// status === null means "no answer from the device" (network drop / timeout).
// `response` mirrors the axios shape so the screens can read error.response.status.
const buildHttpError = async (response, fallbackMessage) => {
    let detail = '';
    try {
        const data = await response.json();
        detail = typeof data?.detail === 'string' ? data.detail : JSON.stringify(data?.detail ?? '');
    } catch (_) { /* body wasn't JSON */ }
    const error = new Error(detail || fallbackMessage);
    error.fromDevice = true;   // the AI device answered, with an error
    error.status = response.status;
    error.detail = detail;
    error.response = { status: response.status, data: { detail } };
    return error;
};

const isNetworkError = (error) => error && error.status == null && !error.isLocal;

// =========================================================
// 1. UPLOAD A SINGLE FILE (Streams safely using Capacitor)
// =========================================================
// Update the upload function to include the slot index
export const uploadSingleSweepToJetson = async (file, patientId, slotIndex) => {
    try {
        const formData = new FormData();
        formData.append('patient_id', patientId);
        formData.append('slot_index', slotIndex); // NEW: Tell Jetson which slot

        let fileBlob;
        if (file.path || file.uri) {
            try {
                const nativePath = file.path || file.uri;
                const webSafeUrl = Capacitor.isNativePlatform() ? Capacitor.convertFileSrc(nativePath) : nativePath;
                const fileResponse = await fetch(webSafeUrl);
                fileBlob = await fileResponse.blob();
            } catch (localError) {
                // Problem reading the file on the TABLET: retrying won't help
                localError.isLocal = true;
                throw localError;
            }
        } else {
            fileBlob = file;
        }

        formData.append("file", fileBlob, file.name || "sweep.mp4");

        const response = await fetchWithTimeout(`${JETSON_CABLE_IP}/api/upload_single`, { method: 'POST', body: formData }, TIMEOUT_UPLOAD);
        if (!response.ok) throw await buildHttpError(response, "Single file upload failed");
        return await response.json();
    } catch (error) {
        throw error;
    }
};

// Update the delete function to specify the slot
export const deleteSweepFromJetson = async (patientId, fileName, slotIndex) => {
    try {
        const response = await fetchWithTimeout(`${JETSON_CABLE_IP}/api/delete_sweep`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ patient_id: patientId, file_name: fileName, slot_index: slotIndex }),
        });

        if (!response.ok) throw await buildHttpError(response, "Failed to delete sweep from Jetson");
        return await response.json();
    } catch (error) {
        throw error;
    }
};

// =========================================================
// CHECK EXISTING SWEEPS ON THE JETSON
// =========================================================
export const checkUploadedSweeps = async (patientId, scanDate) => {
    try {
        const response = await fetchWithTimeout(`${JETSON_CABLE_IP}/api/check_sweeps/${patientId}/${scanDate}`);
        if (!response.ok) return { count: 0, slots: {} };
        return await response.json();
    } catch (error) {
        return { count: 0, slots: {} };
    }
};

// =========================================================
// 2. TRIGGER THE AI COMPUTE
// =========================================================
export const computePatientSweeps = async (patientId, scanDate) => {
    try {
        const response = await fetch(`${JETSON_CABLE_IP}/api/compute`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ patient_id: patientId, patient_date: scanDate }),
        });

        if (!response.ok) {
            const httpError = await buildHttpError(response, `Server Error: ${response.status}`);
            // 409 ALREADY_RUNNING: an analysis for this patient is already in progress
            // (e.g. the request was repeated after a connection drop) -> just wait for it.
            if (httpError.status === 409 && /ALREADY_RUNNING/.test(httpError.detail)) {
                return await waitForComputeResult(patientId, scanDate);
            }
            throw httpError;
        }

        const jsonResult = await response.json();

        if (jsonResult.status === "error") {
            throw new Error(jsonResult.message || "Unknown AI Processing Error");
        }

        return jsonResult.data;

    } catch (error) {
        // The connection dropped while the analysis was running. The Jetson keeps working and saves
        // the result, so ask for it instead of failing.
        if (isNetworkError(error)) {
            console.warn("Compute connection lost; waiting for the saved result…", error);
            return await waitForComputeResult(patientId, scanDate);
        }
        console.error("Compute failed:", error);
        throw error;
    }
};

// Result saved by the Jetson for the last analysis: { status: 'done' | 'running' | 'none', data? }.
// Returns null when the device can't be reached right now.
export const fetchComputeResult = async (patientId, scanDate) => {
    try {
        const response = await fetchWithTimeout(`${JETSON_CABLE_IP}/api/result/${patientId}/${scanDate}`);
        if (!response.ok) return null;
        return await response.json();
    } catch (error) {
        return null;
    }
};

// AI overview written in the background after the report: { status: 'pending' | 'done' | 'failed' | 'none',
// ai_overview }. Returns null when the device can't be reached right now (the caller just asks again later).
export const fetchOverview = async (patientId, scanDate) => {
    try {
        const response = await fetchWithTimeout(
            `${JETSON_CABLE_IP}/api/overview/${encodeURIComponent(patientId)}/${encodeURIComponent(scanDate)}`);
        if (!response.ok) return null;
        return await response.json();
    } catch (error) {
        return null;
    }
};

// Polls until the analysis finishes. Keeps going through connection drops; gives up if the device
// says nothing is running and nothing was saved (it restarted / crashed) or after maxWaitMs.
export const waitForComputeResult = async (patientId, scanDate, maxWaitMs = 20 * 60 * 1000) => {
    const started = Date.now();
    let noneInARow = 0;
    while (Date.now() - started < maxWaitMs) {
        await new Promise((resolve) => setTimeout(resolve, 3000));
        const result = await fetchComputeResult(patientId, scanDate);
        if (!result) { noneInARow = 0; continue; }           // device unreachable: keep waiting
        if (result.status === 'done' && result.data) return result.data;
        if (result.status === 'running') { noneInARow = 0; continue; }
        if (result.interrupted) {                             // the device restarted mid-analysis: no need to wait
            throw new Error(result.message || "The analysis was interrupted (the AI device restarted). Please run it again.");
        }
        noneInARow += 1;                                      // 'none'
        if (noneInARow >= 2) {
            throw new Error("The analysis was interrupted (the AI device may have restarted). Please run it again.");
        }
    }
    throw new Error("The AI device is taking too long to answer. Please check the connection and try again.");
};

// =========================================================
// 3. CHATBOT AND HEALTH CHECKS (Unchanged)
// =========================================================
// Returns the backend's { status, reply, sources, code } on success.
// `code` is null for a normal answer, or "CTX_MISMATCH" / "CTX_MISSING" when the chat refused to answer
// because the result it was given doesn't belong to this patient or is missing (still HTTP 200).
// On failure it returns a plain string, as before, but the text now says what really went wrong:
//   - no answer from the device (network drop, timeout)  -> connection message
//   - HTTP 422: the app sent a request the backend rejects  -> app problem, not a cable problem
//   - any other HTTP error (500...)                         -> device problem, try again
const TIMEOUT_CHAT = 120000;   // generous: the phone's CPU is slower than the Jetson (the LLM is mocked in phase 1)

export const sendChatMessage = async (userMessage, patientContext, patientId, currentScreen, activeSweep) => {
    let response;
    try {
        response = await fetchWithTimeout(`${JETSON_CABLE_IP}/api/chat`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                message: userMessage,
                patient_id: patientId,
                context: patientContext ?? null,
                current_screen: currentScreen,
                active_sweep: activeSweep ?? null
            }),
        }, TIMEOUT_CHAT);
    } catch (error) {
        // No HTTP answer at all: cable unplugged, Jetson off, or the request timed out
        console.error("Chat failed (no answer from the device):", error);
        return "The on-device AI is not answering (it may still be starting). Please wait a few seconds and try again.";
    }

    if (!response.ok) {
        const httpError = await buildHttpError(response, `Jetson Chat Error: ${response.status}`);
        console.error(`Chat failed with HTTP ${response.status}:`, httpError.detail || httpError.message);
        if (response.status === 422) {
            // The backend rejected the request itself (e.g. missing message or patient ID): an app bug.
            return "The app sent an incomplete question to the AI device. Please close the chat, reopen it and try again. If it keeps happening, report it to support.";
        }
        return "The AI device had a problem answering. Please wait a moment and try again.";
    }

    try {
        return await response.json();
    } catch (error) {
        console.error("Chat failed (unreadable answer):", error);
        return "The AI device had a problem answering. Please wait a moment and try again.";
    }
};


export const fetchChatHistoryFromJetson = async (patientId, scanDate) => {
    try {
        const response = await fetch(`${JETSON_CABLE_IP}/api/chat_history/${patientId}/${scanDate}`, {
            method: 'GET',
            headers: { 'Accept': 'application/json' },
        });
        if (!response.ok) throw new Error(`HTTP error! status: ${response.status}`);
        const data = await response.json();
        return data.history || [];
    } catch (error) {
        console.error("Failed to fetch chat history:", error);
        throw error;
    }
};


export const checkJetsonConnection = async () => {
    try {
        const controller = new AbortController();
        const id = setTimeout(() => controller.abort(), 2000);
        
        const response = await fetch(`${JETSON_CABLE_IP}/api/health`, {
            method: 'GET',
            signal: controller.signal
        });
        clearTimeout(id);
        
        return response.ok;
    } catch (error) {
        return false;
    }
};

// =========================================================
// 4. REAL-TIME PIPELINE STATUS (POLLING)
// =========================================================
export const fetchPipelineStatus = async (patientId, scanDate) => {
    try {
        const response = await fetchWithTimeout(`${JETSON_CABLE_IP}/api/status/${patientId}/${scanDate}`, {}, 5000);
        if (!response.ok) return { status: "success", message: "Initializing Pipeline..." };
        return await response.json();
    } catch (error) {
        return { status: "error", message: "Connecting to Jetson..." };
    }
};

// =========================================================
// PATIENT SESSION FILES (e.g. the selected placenta frame)
// =========================================================
// Builds a URL for a file written into a patient's session dir on the
// Jetson (main.py's GET /api/patients/{patient_id}/{patient_date}/files/{filename}).
// For the placenta these are the frames chosen by the frame selector:
//   placenta_best_frame.jpg            overall selected frame (stable name)
//   placenta_<sweep>_frame_<idx>.jpg   top candidates of each sweep
//   placenta_candidates.json           scores / indices of all candidates
// The exact names are listed in the compute result's `placenta_frames`.
// `version` is optional: it only goes in the query string, so a recomputed frame that
// reuses the same file name is never served from the webview cache.
// This does NOT fetch anything itself; it just returns the URL so
// components can lazy-load it directly in an <img src>.
export const getPatientFileUrl = (patientId, scanDate, filename, version = null) => {
    const base = `${JETSON_CABLE_IP}/api/patients/${encodeURIComponent(patientId)}/${encodeURIComponent(scanDate)}/files/${encodeURIComponent(filename)}`;
    return version != null && version !== '' ? `${base}?v=${encodeURIComponent(version)}` : base;
};

// =========================================================
// WIPE OLD FOLDERS ON NEW SESSION
// =========================================================
// WIPE OLD FOLDERS ON NEW SESSION (or just set the path if clear=false)
export const initPatientSessionOnJetson = async (patientSessionId, patientSessionDate, clear = false) => {
    try {
        const response = await fetchWithTimeout(`${JETSON_CABLE_IP}/api/init_session`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                patient_id: patientSessionId,
                patient_date: patientSessionDate,
                clear: clear // Send the flag
            }),
        });
        if (!response.ok) throw await buildHttpError(response, "Failed to initialize session.");
        return await response.json();
    } catch (error) {
        throw error;
    }
};