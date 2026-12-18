// Recording order of DICOM sweeps, read from the DICOM header (no library needed).
//
// Batch upload must put the sweeps in protocol order (V1..VK, H1..HK): the fetal position model gives
// each slot its own weights, so a wrong order silently changes the result. The file name of a DICOM says
// nothing reliable about the recording time (e.g. "1793613507595_2_25_<random UID>_03.dcm": the 13-digit
// number is the share/upload time, the rest is a random UID), so the order comes from inside the file:
//
//   1. recording time: AcquisitionDateTime, else AcquisitionDate + AcquisitionTime,
//      else ContentDate + ContentTime                         (tags 0008,002A / 0008,0022+0032 / 0008,0023+0033)
//   2. InstanceNumber (0020,0013): the device's running number of each recording in the exam
//   3. the file's modified date on the tablet                  (only when 1 and 2 can't separate two files)
//   4. the file name                                           (last resort)
//
// Only the first MB of each file is read (the header is at the start). Explicit and implicit VR little endian
// are supported, including sequences of undefined length; anything unreadable just gives no key (-> 3, 4).

export const HEADER_BYTES = 1 << 20;
const UNDEFINED = 0xffffffff;
const LONG_VRS = new Set(['OB', 'OD', 'OF', 'OL', 'OV', 'OW', 'SQ', 'SV', 'UC', 'UN', 'UR', 'UT', 'UV']);
const IMPLICIT_LE = '1.2.840.10008.1.2';
const BIG_ENDIAN = '1.2.840.10008.1.2.2';

const WANTED = {
  '0002,0010': 'transferSyntax',
  '0008,0022': 'acquisitionDate',
  '0008,0023': 'contentDate',
  '0008,002A': 'acquisitionDateTime',
  '0008,0032': 'acquisitionTime',
  '0008,0033': 'contentTime',
  '0020,0013': 'instanceNumber',
};

const hex4 = (n) => n.toString(16).toUpperCase().padStart(4, '0');

/** Parse the order-relevant tags from the start of a DICOM file (ArrayBuffer). Returns {} if not DICOM. */
export function parseDicomOrderTags(buffer) {
  const dv = new DataView(buffer);
  const n = dv.byteLength;
  const text = (off, len) => {
    let s = '';
    for (let i = 0; i < len && off + i < n; i++) s += String.fromCharCode(dv.getUint8(off + i));
    return s.replace(/[\0\s]+$/, '').trim();
  };
  if (n < 132 || text(128, 4) !== 'DICM') return {};

  const out = {};
  let explicit = true;          // the file meta group (0002) is always explicit VR little endian
  let metaDone = false;

  // Reads one element header at pos; returns null at the end of the buffer
  const readHeader = (pos, isExplicit) => {
    if (pos + 8 > n) return null;
    const group = dv.getUint16(pos, true);
    const element = dv.getUint16(pos + 2, true);
    if (group === 0xfffe) {                                    // item / delimiters: tag + 4-byte length, no VR
      return { group, element, vr: null, length: dv.getUint32(pos + 4, true), valueAt: pos + 8 };
    }
    if (isExplicit) {
      const vr = text(pos + 4, 2);
      if (LONG_VRS.has(vr)) {
        if (pos + 12 > n) return null;
        return { group, element, vr, length: dv.getUint32(pos + 8, true), valueAt: pos + 12 };
      }
      return { group, element, vr, length: dv.getUint16(pos + 6, true), valueAt: pos + 8 };
    }
    return { group, element, vr: null, length: dv.getUint32(pos + 4, true), valueAt: pos + 8 };
  };

  // Skips the content of an element of undefined length (a sequence): returns the position after its delimiter
  const skipUndefined = (pos, isExplicit) => {
    while (pos < n) {
      const h = readHeader(pos, isExplicit);
      if (!h) return n;
      if (h.group === 0xfffe && h.element === 0xe0dd) return h.valueAt;          // sequence delimiter
      if (h.group === 0xfffe && h.element === 0xe00d) { pos = h.valueAt; continue; }   // item delimiter
      if (h.group === 0xfffe && h.element === 0xe000) {                          // item
        pos = h.length === UNDEFINED ? h.valueAt : h.valueAt + h.length;
        continue;
      }
      pos = h.length === UNDEFINED ? skipUndefined(h.valueAt, isExplicit) : h.valueAt + h.length;
    }
    return n;
  };

  let pos = 132;
  while (pos < n) {
    if (!metaDone && dv.getUint16(pos, true) !== 0x0002) {     // end of the file meta group
      metaDone = true;
      if (out.transferSyntax === BIG_ENDIAN) return out;      // retired, never seen from ultrasound: give up
      explicit = out.transferSyntax !== IMPLICIT_LE;
    }
    const h = readHeader(pos, explicit);
    if (!h) break;
    if (h.group > 0x0020 && metaDone) break;                   // past the tags we need (tags are in order)
    const key = `${hex4(h.group)},${hex4(h.element)}`;
    if (WANTED[key] && h.length !== UNDEFINED && h.valueAt + h.length <= n) {
      out[WANTED[key]] = text(h.valueAt, h.length);
    }
    pos = h.length === UNDEFINED ? skipUndefined(h.valueAt, explicit) : h.valueAt + h.length;
  }
  return out;
}

// DICOM DA "YYYYMMDD" + TM "HHMMSS.ffffff" (also "HHMM", "HH", old "HH:MM:SS") -> seconds, or null
const toSeconds = (date, time) => {
  const t = (time || '').replace(/:/g, '');
  if (!/^\d{2}/.test(t)) return null;
  const hh = Number(t.slice(0, 2)), mm = Number(t.slice(2, 4) || 0), ss = Number(t.slice(4) || 0);
  if ([hh, mm, ss].some(Number.isNaN)) return null;
  let day = 0;
  if (/^\d{8}$/.test(date || '')) day = Date.UTC(+date.slice(0, 4), +date.slice(4, 6) - 1, +date.slice(6, 8)) / 1000;
  return day + hh * 3600 + mm * 60 + ss;
};

/** {time, timeSource, instanceNumber} from parsed tags; missing values are null. */
export function dicomOrderKey(tags) {
  let time = null, timeSource = null;
  const dt = (tags.acquisitionDateTime || '').split(/[+-]/)[0];   // drop a "+0100" timezone suffix
  if (/^\d{8}\d{2}/.test(dt)) { time = toSeconds(dt.slice(0, 8), dt.slice(8)); timeSource = 'AcquisitionDateTime'; }
  if (time === null && tags.acquisitionTime) {
    time = toSeconds(tags.acquisitionDate, tags.acquisitionTime); timeSource = time === null ? null : 'AcquisitionTime';
  }
  if (time === null && tags.contentTime) {
    time = toSeconds(tags.contentDate, tags.contentTime); timeSource = time === null ? null : 'ContentTime';
  }
  const inst = parseInt(tags.instanceNumber, 10);
  return { time, timeSource, instanceNumber: Number.isNaN(inst) ? null : inst };
}

/** Reads the order key of a DICOM Blob/File (first MB only). Never throws: an unreadable file gives nulls. */
export async function readDicomOrderKey(blob) {
  try {
    const buffer = await blob.slice(0, HEADER_BYTES).arrayBuffer();
    return dicomOrderKey(parseDicomOrderTags(buffer));
  } catch (e) {
    return { time: null, timeSource: null, instanceNumber: null };
  }
}

/**
 * Sorts entries {key, modifiedAt, name, ...} oldest first: recording time, then InstanceNumber, then the
 * file's modified date, then the name (numeric-aware). Returns { sorted, basis } where basis says what decided
 * the order: 'dicom' when every neighbouring pair was separated by the recording time or the InstanceNumber,
 * 'file date' / 'name' when a weaker criterion had to be used for at least one pair (the app warns then).
 */
export function sortByDicomOrder(entries, compareNames) {
  const decide = (a, b) => {
    const ka = a.key || {}, kb = b.key || {};
    if (ka.time != null && kb.time != null && ka.time !== kb.time) return [ka.time - kb.time, 'dicom'];
    if (ka.instanceNumber != null && kb.instanceNumber != null && ka.instanceNumber !== kb.instanceNumber) {
      return [ka.instanceNumber - kb.instanceNumber, 'dicom'];
    }
    if (a.modifiedAt && b.modifiedAt && a.modifiedAt !== b.modifiedAt) return [a.modifiedAt - b.modifiedAt, 'file date'];
    return [compareNames(a.name, b.name), 'name'];
  };
  const sorted = [...entries].sort((a, b) => decide(a, b)[0]);
  const rank = { dicom: 0, 'file date': 1, name: 2 };
  let basis = 'dicom';
  for (let i = 1; i < sorted.length; i++) {
    const used = decide(sorted[i - 1], sorted[i])[1];
    if (rank[used] > rank[basis]) basis = used;
  }
  return { sorted, basis };
}

/**
 * Reads only the first `bytes` of a file served at `url` (the tablet's local file server, via
 * Capacitor.convertFileSrc), instead of the whole 40-60 MB scan:
 *   1. asks for a byte range (HTTP Range). If the server honours it (status 206) only that part is transferred.
 *   2. if the server ignores Range (status 200, whole file), reads the response as a stream and stops after
 *      `bytes`, cancelling the rest, so the full file is still never loaded into memory.
 *   3. if streaming isn't available either, falls back to reading the whole response.
 * Returns { blob, method } where method is 'range' | 'stream' | 'full' (logged, to see what the tablet supports).
 */
export async function fetchHeaderBytes(url, bytes = HEADER_BYTES) {
  const res = await fetch(url, { headers: { Range: `bytes=0-${bytes - 1}` } });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  if (res.status === 206) return { blob: await res.blob(), method: 'range' };

  if (res.body && typeof res.body.getReader === 'function') {
    const reader = res.body.getReader();
    const chunks = [];
    let total = 0;
    try {
      while (total < bytes) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        total += value.byteLength;
      }
    } finally {
      reader.cancel().catch(() => {});          // stop transferring the rest of the file
    }
    return { blob: new Blob(chunks).slice(0, bytes), method: 'stream' };
  }
  return { blob: (await res.blob()).slice(0, bytes), method: 'full' };
}
