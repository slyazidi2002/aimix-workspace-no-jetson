// src/services/dbService.js

const DB_NAME = 'AimixOfflineDB';
const DB_VERSION = 1;
const STORE_NAME = 'patients';

const getDB = () => {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, DB_VERSION);

    request.onupgradeneeded = (event) => {
      const db = event.target.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        // We use the patient's hospital ID as the primary key
        db.createObjectStore(STORE_NAME, { keyPath: 'patientId' });
      }
    };

    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
};

export const savePatientReport = async (patientRecord) => {
  const db = await getDB();
  return new Promise((resolve, reject) => {
    const transaction = db.transaction(STORE_NAME, 'readwrite');
    const store = transaction.objectStore(STORE_NAME);
    
    // Add a timestamp so we know when the scan happened
    patientRecord.timestamp = new Date().toISOString();
    
    const request = store.put(patientRecord);
    request.onsuccess = () => resolve(true);
    request.onerror = () => reject(request.error);
  });
};

export const getAllPatients = async () => {
  const db = await getDB();
  return new Promise((resolve, reject) => {
    const transaction = db.transaction(STORE_NAME, 'readonly');
    const store = transaction.objectStore(STORE_NAME);
    const request = store.getAll();
    
    request.onsuccess = () => {
      // Sort so newest scans are at the top
      const sorted = request.result.sort((a, b) => new Date(b.timestamp) - new Date(a.timestamp));
      resolve(sorted);
    };
    request.onerror = () => reject(request.error);
  });
};
// The AI overview is written on the AI device after the report. A record saved while it was still "pending"
// gets the finished overview here, as soon as the app has it. Only the overview fields of THAT exam are changed:
// the stored record must still be the same analysis (same overview_job_id; one record is kept per patient, so a
// newer exam of the same patient must never receive an older overview), and its timestamp is left as it is.
// Resolves true if the record was updated, false if there was nothing to update.
export const updatePatientOverview = async (patientId, overviewJobId, aiOverview, overviewStatus) => {
  if (!patientId || !overviewJobId) return false;
  const db = await getDB();
  return new Promise((resolve, reject) => {
    const transaction = db.transaction(STORE_NAME, 'readwrite');
    const store = transaction.objectStore(STORE_NAME);
    const request = store.get(patientId);
    request.onsuccess = () => {
      const record = request.result;
      const report = record?.reportData;
      if (!report || report.overview_job_id !== overviewJobId || report.overview_status !== 'pending') {
        resolve(false);
        return;
      }
      record.reportData = { ...report, ai_overview: aiOverview, overview_status: overviewStatus };
      const put = store.put(record);            // same key (patientId): replaces the record, no duplicate
      put.onsuccess = () => resolve(true);
      put.onerror = () => reject(put.error);
    };
    request.onerror = () => reject(request.error);
  });
};
