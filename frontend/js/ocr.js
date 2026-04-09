/**
 * ocr.js — Tesseract.js wrapper for hand-drawn text recognition.
 *
 * Usage:
 *   import { initOCR, recognizeCanvas } from './ocr.js';
 *   await initOCR();                         // start loading in background
 *   const text = await recognizeCanvas(el);  // returns string | null
 */

let _worker = null;
let _status = 'idle';   // idle | loading | ready | error

export function ocrStatus() { return _status; }
export function ocrReady()  { return _status === 'ready'; }

export async function initOCR() {
  if (_status !== 'idle') return;
  _status = 'loading';
  try {
    if (!window.Tesseract) {
      console.warn('[OCR] Tesseract.js not found — skipping OCR');
      _status = 'error';
      return;
    }
    _worker = await window.Tesseract.createWorker('eng', 1, {
      logger: () => {}   // suppress verbose progress logs
    });
    // PSM 7 = single text line (best for hand-written names on one line)
    // Whitelist letters only — eliminates garbage symbol outputs
    await _worker.setParameters({
      tessedit_pageseg_mode: 7,
      tessedit_char_whitelist: 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz ',
    });
    _status = 'ready';
    console.log('[OCR] Tesseract ready ✓ (PSM 7 — single line mode)');
  } catch (e) {
    console.warn('[OCR] init failed:', e);
    _status = 'error';
  }
}

/**
 * Recognise text drawn on a canvas element.
 * @param  {HTMLCanvasElement} canvas  White background, black strokes
 * @returns {Promise<string|null>}     Lowercase alpha string or null
 */
export async function recognizeCanvas(canvas) {
  if (_status !== 'ready' || !_worker) return null;
  try {
    const { data } = await _worker.recognize(canvas);
    // Very permissive threshold — hand-drawn text is noisy; filter later in brush
    if (data.confidence < 12) return null;
    const clean = data.text.trim().toLowerCase().replace(/[^a-z ]/g, '').trim();
    if (clean.length > 0) console.log(`[OCR] "${clean}" (conf ${Math.round(data.confidence)})`);
    return clean.length > 0 ? clean : null;
  } catch (e) {
    console.warn('[OCR] recognize error:', e);
    return null;
  }
}
