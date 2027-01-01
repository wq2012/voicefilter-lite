/**
 * Pure-JavaScript audio DSP matching vflite/audio_frontend.py & vflite/speakers.py.
 *
 * Implements:
 *   - Radix-2 Cooley-Tukey FFT/IFFT (N = 512)
 *   - Exact CausalSTFT (win=400, hop=160, n_fft=512, periodic Hann + COLA dual synthesis)
 *   - Complex power-law compression / decompression (p = 0.3, eps = 1e-7)
 *   - FlaxSpeaker 80-Mel Slaney filterbank + adaptive noise-floor VAD + mean-only CMVN
 *   - WebAudio 16 kHz mono decoding/resampling, PCM16 WAV encoding, and Magma spectrograms
 */

export const SAMPLE_RATE = 16000;
export const N_FFT = 512;
export const N_FREQS = N_FFT / 2 + 1; // 257
export const WIN_LENGTH = 400;
export const HOP_LENGTH = 160;
export const PAD_LEFT = WIN_LENGTH - HOP_LENGTH; // 240
export const POWER_COMP = 0.3;
export const EPS = 1e-7;

// Precompute bit-reversal & twiddle tables for N=512
const BIT_REV = new Uint16Array(N_FFT);
const COS_FWD = new Float64Array(N_FFT / 2);
const SIN_FWD = new Float64Array(N_FFT / 2);
(() => {
  const bits = 9; // log2(512)
  for (let i = 0; i < N_FFT; i++) {
    let x = i;
    let r = 0;
    for (let b = 0; b < bits; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    BIT_REV[i] = r;
  }
  for (let k = 0; k < N_FFT / 2; k++) {
    const ang = (-2.0 * Math.PI * k) / N_FFT;
    COS_FWD[k] = Math.cos(ang);
    SIN_FWD[k] = Math.sin(ang);
  }
})();

export function fft512(re, im, inverse = false) {
  // Bit-reversal permutation in-place
  for (let i = 0; i < N_FFT; i++) {
    const j = BIT_REV[i];
    if (j > i) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }
  const sign = inverse ? -1.0 : 1.0;
  for (let len = 2; len <= N_FFT; len <<= 1) {
    const half = len >> 1;
    const step = N_FFT / len;
    for (let i = 0; i < N_FFT; i += len) {
      for (let j = 0; j < half; j++) {
        const twIdx = j * step;
        const wr = COS_FWD[twIdx];
        const wi = sign * SIN_FWD[twIdx];
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wr - im[i + j + half] * wi;
        const vIm = re[i + j + half] * wi + im[i + j + half] * wr;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
      }
    }
  }
  if (inverse) {
    const invN = 1.0 / N_FFT;
    for (let i = 0; i < N_FFT; i++) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

// Periodic Hann analysis window + exact periodic COLA dual synthesis window
const ANALYSIS_WIN = new Float32Array(WIN_LENGTH);
const SYNTHESIS_WIN = new Float32Array(WIN_LENGTH);
(() => {
  const w = new Float64Array(WIN_LENGTH);
  for (let n = 0; n < WIN_LENGTH; n++) {
    w[n] = 0.5 - 0.5 * Math.cos((2.0 * Math.PI * n) / WIN_LENGTH);
    ANALYSIS_WIN[n] = w[n];
  }
  const denom = new Float64Array(WIN_LENGTH);
  const maxShift = Math.ceil(WIN_LENGTH / HOP_LENGTH);
  for (let k = -maxShift; k <= maxShift; k++) {
    const shift = k * HOP_LENGTH;
    const srcStart = Math.max(0, -shift);
    const srcEnd = Math.min(WIN_LENGTH, WIN_LENGTH - shift);
    const dstStart = Math.max(0, shift);
    for (let idx = 0; idx < srcEnd - srcStart; idx++) {
      const val = w[srcStart + idx];
      denom[dstStart + idx] += val * val;
    }
  }
  for (let n = 0; n < WIN_LENGTH; n++) {
    SYNTHESIS_WIN[n] = w[n] / Math.max(denom[n], 1e-8);
  }
})();

/**
 * Exact Causal STFT matching vflite.audio_frontend.CausalSTFT.stft().
 * Returns { numFrames, re: Float32Array(T*257), im: Float32Array(T*257) }.
 */
export function causalStft(wav) {
  const origLen = wav.length;
  if (origLen === 0) {
    return { numFrames: 0, re: new Float32Array(0), im: new Float32Array(0) };
  }
  const rem = origLen % HOP_LENGTH;
  const padRight = (HOP_LENGTH - rem) % HOP_LENGTH;
  const padded = new Float32Array(PAD_LEFT + origLen + padRight);
  padded.set(wav, PAD_LEFT);

  const numFrames = Math.floor((padded.length - WIN_LENGTH) / HOP_LENGTH) + 1;
  const outRe = new Float32Array(numFrames * N_FREQS);
  const outIm = new Float32Array(numFrames * N_FREQS);
  const bufRe = new Float64Array(N_FFT);
  const bufIm = new Float64Array(N_FFT);

  for (let t = 0; t < numFrames; t++) {
    const start = t * HOP_LENGTH;
    bufRe.fill(0);
    bufIm.fill(0);
    for (let n = 0; n < WIN_LENGTH; n++) {
      bufRe[n] = padded[start + n] * ANALYSIS_WIN[n];
    }
    fft512(bufRe, bufIm, false);
    const base = t * N_FREQS;
    for (let f = 0; f < N_FREQS; f++) {
      outRe[base + f] = bufRe[f];
      outIm[base + f] = bufIm[f];
    }
  }
  return { numFrames, re: outRe, im: outIm };
}

/**
 * Exact Causal COLA iSTFT matching vflite.audio_frontend.CausalSTFT.istft().
 */
export function causalIstft(numFrames, re, im, origLength = null) {
  if (numFrames === 0) return new Float32Array(0);
  const totalLen = (numFrames - 1) * HOP_LENGTH + WIN_LENGTH;
  const out = new Float32Array(totalLen);
  const bufRe = new Float64Array(N_FFT);
  const bufIm = new Float64Array(N_FFT);

  for (let t = 0; t < numFrames; t++) {
    const base = t * N_FREQS;
    bufRe[0] = re[base];
    bufIm[0] = 0.0;
    bufRe[N_FFT / 2] = re[base + N_FFT / 2];
    bufIm[N_FFT / 2] = 0.0;
    for (let f = 1; f < N_FFT / 2; f++) {
      const r = re[base + f];
      const imv = im[base + f];
      bufRe[f] = r;
      bufIm[f] = imv;
      bufRe[N_FFT - f] = r;
      bufIm[N_FFT - f] = -imv;
    }
    fft512(bufRe, bufIm, true);
    const start = t * HOP_LENGTH;
    for (let n = 0; n < WIN_LENGTH; n++) {
      out[start + n] += bufRe[n] * SYNTHESIS_WIN[n];
    }
  }

  const targetLen = origLength != null ? origLength : numFrames * HOP_LENGTH;
  const aligned = new Float32Array(targetLen);
  const avail = Math.min(targetLen, Math.max(0, out.length - PAD_LEFT));
  for (let i = 0; i < avail; i++) {
    aligned[i] = out[PAD_LEFT + i];
  }
  return aligned;
}

export function compressComplexSpec(numFrames, re, im, power = POWER_COMP, eps = EPS) {
  const n = numFrames * N_FREQS;
  const out = new Float32Array(n * 2);
  const exp = power - 1.0;
  for (let i = 0; i < n; i++) {
    const r = re[i];
    const imv = im[i];
    const mag = Math.hypot(r, imv);
    const scale = Math.pow(Math.max(mag, eps), exp);
    out[i * 2] = r * scale;
    out[i * 2 + 1] = imv * scale;
  }
  return out;
}

export function decompressComplexSpec(numFrames, compRI, power = POWER_COMP, eps = EPS) {
  const n = numFrames * N_FREQS;
  const re = new Float32Array(n);
  const im = new Float32Array(n);
  const invExp = 1.0 / power - 1.0;
  const eps2 = eps * eps;
  for (let i = 0; i < n; i++) {
    const r = compRI[i * 2];
    const imv = compRI[i * 2 + 1];
    const magC = Math.sqrt(r * r + imv * imv + eps2);
    const invScale = Math.pow(Math.max(magC, eps), invExp);
    re[i] = r * invScale;
    im[i] = imv * invScale;
  }
  return { re, im };
}

export function stftMagnitude(numFrames, re, im) {
  const n = numFrames * N_FREQS;
  const mag = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    mag[i] = Math.hypot(re[i], im[i]);
  }
  return mag;
}

export function compressMagSpec(mag, power = POWER_COMP, eps = EPS) {
  const out = new Float32Array(mag.length);
  for (let i = 0; i < mag.length; i++) {
    out[i] = Math.pow(Math.max(mag[i], eps), power);
  }
  return out;
}

export function decompressMagWithNoisyPhase(numFrames, enhCompMag, noisyRe, noisyIm, power = POWER_COMP, eps = EPS) {
  const n = numFrames * N_FREQS;
  const re = new Float32Array(n);
  const im = new Float32Array(n);
  const linMag = new Float32Array(n);
  const invP = 1.0 / power;
  for (let i = 0; i < n; i++) {
    const lm = Math.pow(Math.max(enhCompMag[i], eps), invP);
    linMag[i] = lm;
    const nMag = Math.max(Math.hypot(noisyRe[i], noisyIm[i]), eps);
    const scale = lm / nMag;
    re[i] = noisyRe[i] * scale;
    im[i] = noisyIm[i] * scale;
  }
  return { re, im, linMag };
}

// Slaney 80-Mel filterbank matching FlaxSpeaker (fmin=20, fmax=7600, slaney norm)
const FLAX_N_MELS = 80;
const FLAX_MEL_FB = (() => {
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / fSp;
  const logStep = Math.log(6.4) / 27.0;
  const hzToMel = (hz) => (hz >= minLogHz ? minLogMel + Math.log(hz / minLogHz) / logStep : hz / fSp);
  const melToHz = (m) => (m >= minLogMel ? minLogHz * Math.exp(logStep * (m - minLogMel)) : fSp * m);

  const minMel = hzToMel(20.0);
  const maxMel = hzToMel(7600.0);
  const melF = new Float64Array(FLAX_N_MELS + 2);
  for (let i = 0; i < FLAX_N_MELS + 2; i++) {
    const m = minMel + ((maxMel - minMel) * i) / (FLAX_N_MELS + 1);
    melF[i] = melToHz(m);
  }
  const fftFreqs = new Float64Array(N_FREQS);
  for (let f = 0; f < N_FREQS; f++) {
    fftFreqs[f] = ((SAMPLE_RATE / 2.0) * f) / (N_FREQS - 1);
  }
  // Row-major (N_FREQS, FLAX_N_MELS)
  const fb = new Float32Array(N_FREQS * FLAX_N_MELS);
  for (let m = 0; m < FLAX_N_MELS; m++) {
    const f0 = melF[m];
    const f1 = melF[m + 1];
    const f2 = melF[m + 2];
    const d0 = Math.max(f1 - f0, 1e-12);
    const d1 = Math.max(f2 - f1, 1e-12);
    const enorm = 2.0 / Math.max(f2 - f0, 1e-12);
    for (let f = 0; f < N_FREQS; f++) {
      const freq = fftFreqs[f];
      const lower = (freq - f0) / d0;
      const upper = (f2 - freq) / d1;
      const w = Math.max(0.0, Math.min(lower, upper)) * enorm;
      fb[f * FLAX_N_MELS + m] = w;
    }
  }
  return fb;
})();

function percentileLinear(arr, q) {
  const sorted = Float64Array.from(arr).sort();
  if (sorted.length === 0) return 0;
  const idx = (q / 100.0) * (sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (idx - lo) * (sorted[hi] - sorted[lo]);
}

/**
 * Extract FlaxSpeaker log-Mel + adaptive VAD + mean-only CMVN matching
 * vflite.speakers._extract_flaxspeaker_log_mel().
 */
export function extractFlaxSpeakerFeatures(wav) {
  if (!wav || wav.length === 0) {
    return { numFrames: 1, data: new Float32Array(FLAX_N_MELS) };
  }
  // 1. Peak normalization
  let peak = 0;
  for (let i = 0; i < wav.length; i++) {
    const a = Math.abs(wav[i]);
    if (a > peak) peak = a;
  }
  const x = new Float32Array(wav.length);
  if (peak > 1e-8) {
    const invP = 1.0 / peak;
    for (let i = 0; i < wav.length; i++) x[i] = wav[i] * invP;
  } else {
    x.set(wav);
  }

  // 2. Pre-emphasis (0.97)
  const emph = new Float32Array(x.length);
  emph[0] = x[0];
  for (let i = 1; i < x.length; i++) {
    emph[i] = x[i] - 0.97 * x[i - 1];
  }

  // 3. Causal STFT power + Slaney 80-Mel + log(mel + 1e-6)
  const { numFrames, re, im } = causalStft(emph);
  const feats = new Float32Array(numFrames * FLAX_N_MELS);
  const energyDb = new Float64Array(numFrames);

  for (let t = 0; t < numFrames; t++) {
    const fBase = t * N_FREQS;
    let sumPow = 0.0;
    const pow = new Float32Array(N_FREQS);
    for (let f = 0; f < N_FREQS; f++) {
      const r = re[fBase + f];
      const imv = im[fBase + f];
      const p = r * r + imv * imv;
      pow[f] = p;
      sumPow += p;
    }
    energyDb[t] = 10.0 * Math.log10(Math.max(sumPow / N_FREQS, 1e-12));

    const mBase = t * FLAX_N_MELS;
    for (let m = 0; m < FLAX_N_MELS; m++) {
      let acc = 0.0;
      for (let f = 0; f < N_FREQS; f++) {
        acc += pow[f] * FLAX_MEL_FB[f * FLAX_N_MELS + m];
      }
      feats[mBase + m] = Math.log(Math.max(acc, 0.0) + 1e-6);
    }
  }

  // 4. Adaptive energy VAD
  let keptIndices = null;
  if (numFrames > 4) {
    let maxDb = -Infinity;
    for (let t = 0; t < numFrames; t++) {
      if (energyDb[t] > maxDb) maxDb = energyDb[t];
    }
    const noiseFloor = percentileLinear(energyDb, 15.0);
    const thresh = Math.max(maxDb - 26.0, noiseFloor + 4.5);
    const active = [];
    for (let t = 0; t < numFrames; t++) {
      if (energyDb[t] >= thresh) active.push(t);
    }
    if (active.length >= Math.max(8, Math.floor(0.1 * numFrames))) {
      keptIndices = active;
    }
  }

  const outFrames = keptIndices ? keptIndices.length : numFrames;
  const outFeats = new Float32Array(outFrames * FLAX_N_MELS);
  if (keptIndices) {
    for (let i = 0; i < outFrames; i++) {
      const srcBase = keptIndices[i] * FLAX_N_MELS;
      outFeats.set(feats.subarray(srcBase, srcBase + FLAX_N_MELS), i * FLAX_N_MELS);
    }
  } else {
    outFeats.set(feats);
  }

  // 5. Mean-only CMVN
  const mean = new Float64Array(FLAX_N_MELS);
  for (let t = 0; t < outFrames; t++) {
    const base = t * FLAX_N_MELS;
    for (let m = 0; m < FLAX_N_MELS; m++) mean[m] += outFeats[base + m];
  }
  for (let m = 0; m < FLAX_N_MELS; m++) mean[m] /= outFrames;
  for (let t = 0; t < outFrames; t++) {
    const base = t * FLAX_N_MELS;
    for (let m = 0; m < FLAX_N_MELS; m++) outFeats[base + m] -= mean[m];
  }

  return { numFrames: outFrames, data: outFeats };
}

export function l2Normalize(vec) {
  let sumSq = 0.0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
  const inv = 1.0 / Math.max(Math.sqrt(sumSq), 1e-8);
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] * inv;
  return out;
}

/**
 * Decode any audio Blob/ArrayBuffer (WAV, MP3, FLAC, OGG, WebM) to 16 kHz mono Float32Array.
 */
export async function decodeAudioBufferTo16k(arrayBuffer) {
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const ctx = new Ctx();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const nCh = decoded.numberOfChannels;
    const srcLen = decoded.length;
    const mono = new Float32Array(srcLen);
    for (let c = 0; c < nCh; c++) {
      const ch = decoded.getChannelData(c);
      for (let i = 0; i < srcLen; i++) mono[i] += ch[i] / nCh;
    }
    if (decoded.sampleRate === SAMPLE_RATE) {
      return mono;
    }
    const targetLen = Math.max(1, Math.round((srcLen * SAMPLE_RATE) / decoded.sampleRate));
    const off = new OfflineAudioContext(1, targetLen, SAMPLE_RATE);
    const srcBuf = off.createBuffer(1, srcLen, decoded.sampleRate);
    srcBuf.copyToChannel(mono, 0);
    const node = off.createBufferSource();
    node.buffer = srcBuf;
    node.connect(off.destination);
    node.start(0);
    const rendered = await off.startRendering();
    return new Float32Array(rendered.getChannelData(0));
  } finally {
    await ctx.close().catch(() => {});
  }
}

/**
 * Fast exact PCM16 WAV parser (avoids AudioContext resampler drift on 16 kHz WAVs).
 */
export function parsePcm16WavIf16k(arrayBuffer) {
  if (arrayBuffer.byteLength < 44) return null;
  const dv = new DataView(arrayBuffer);
  const riff = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  const wave = String.fromCharCode(dv.getUint8(8), dv.getUint8(9), dv.getUint8(10), dv.getUint8(11));
  if (riff !== "RIFF" || wave !== "WAVE") return null;

  let pos = 12;
  let fmt = null;
  let dataOffset = -1;
  let dataSize = 0;
  while (pos + 8 <= arrayBuffer.byteLength) {
    const id = String.fromCharCode(
      dv.getUint8(pos), dv.getUint8(pos + 1), dv.getUint8(pos + 2), dv.getUint8(pos + 3)
    );
    const sz = dv.getUint32(pos + 4, true);
    if (id === "fmt ") {
      fmt = {
        audioFormat: dv.getUint16(pos + 8, true),
        numChannels: dv.getUint16(pos + 10, true),
        sampleRate: dv.getUint32(pos + 12, true),
        bitsPerSample: dv.getUint16(pos + 22, true),
      };
    } else if (id === "data") {
      dataOffset = pos + 8;
      dataSize = Math.min(sz, arrayBuffer.byteLength - dataOffset);
      break;
    }
    pos += 8 + sz + (sz % 2);
  }
  if (!fmt || dataOffset < 0 || fmt.audioFormat !== 1 || fmt.bitsPerSample !== 16 || fmt.sampleRate !== SAMPLE_RATE) {
    return null;
  }
  const totalSamples = Math.floor(dataSize / (2 * fmt.numChannels));
  const out = new Float32Array(totalSamples);
  const inv = 1.0 / 32768.0;
  for (let i = 0; i < totalSamples; i++) {
    let s = 0;
    for (let c = 0; c < fmt.numChannels; c++) {
      s += dv.getInt16(dataOffset + (i * fmt.numChannels + c) * 2, true) * inv;
    }
    out[i] = s / fmt.numChannels;
  }
  return out;
}

export async function loadAnyAudioTo16k(arrayBuffer) {
  const exact = parsePcm16WavIf16k(arrayBuffer);
  if (exact) return exact;
  return decodeAudioBufferTo16k(arrayBuffer);
}

/**
 * Encode Float32Array (16 kHz mono) into a standard PCM16 WAV Blob.
 */
export function encodeWav16k(samples, sampleRate = SAMPLE_RATE) {
  const n = samples.length;
  const buf = new ArrayBuffer(44 + n * 2);
  const dv = new DataView(buf);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  dv.setUint32(4, 36 + n * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true);
  dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, sampleRate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  writeStr(36, "data");
  dv.setUint32(40, n * 2, true);

  let off = 44;
  for (let i = 0; i < n; i++) {
    const clamped = Math.max(-1.0, Math.min(1.0, samples[i]));
    dv.setInt16(off, clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767), true);
    off += 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}

export function computeRmsDb(wav) {
  if (!wav || wav.length === 0) return -120;
  let sum = 0;
  for (let i = 0; i < wav.length; i++) sum += wav[i] * wav[i];
  return 10.0 * Math.log10(sum / wav.length + 1e-12);
}

// Perceptual Magma-inspired 256-entry RGB lookup table
const MAGMA_LUT = (() => {
  const stops = [
    [0.0, [4, 3, 18]],
    [0.18, [34, 17, 78]],
    [0.38, [96, 24, 114]],
    [0.58, [168, 49, 108]],
    [0.76, [227, 94, 82]],
    [0.9, [252, 172, 107]],
    [1.0, [252, 248, 191]],
  ];
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255.0;
    let s0 = stops[0];
    let s1 = stops[stops.length - 1];
    for (let k = 0; k < stops.length - 1; k++) {
      if (t >= stops[k][0] && t <= stops[k + 1][0]) {
        s0 = stops[k];
        s1 = stops[k + 1];
        break;
      }
    }
    const f = (t - s0[0]) / Math.max(s1[0] - s0[0], 1e-9);
    lut[i * 3] = Math.round(s0[1][0] + f * (s1[1][0] - s0[1][0]));
    lut[i * 3 + 1] = Math.round(s0[1][1] + f * (s1[1][1] - s0[1][1]));
    lut[i * 3 + 2] = Math.round(s0[1][2] + f * (s1[1][2] - s0[1][2]));
  }
  return lut;
})();

/**
 * Draw crisp log-magnitude spectrogram on an HTMLCanvasElement.
 * Shares a common peak dB reference across Mixture & Extracted so suppression is visually honest!
 */
export function drawSpectrogram(canvas, numFrames, magSpec, refPeakDb = null) {
  const ctx = canvas.getContext("2d");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssW = canvas.clientWidth || 640;
  const cssH = canvas.clientHeight || 132;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const w = cssW;
  const h = cssH;
  ctx.fillStyle = "#080714";
  ctx.fillRect(0, 0, w, h);
  if (numFrames <= 0 || !magSpec || magSpec.length === 0) return -40;

  let peakDb = refPeakDb;
  if (peakDb == null) {
    peakDb = -120;
    for (let i = 0; i < magSpec.length; i++) {
      const db = 20.0 * Math.log10(Math.max(magSpec[i], 1e-7));
      if (db > peakDb) peakDb = db;
    }
  }
  const minDb = peakDb - 72.0;
  const invRange = 255.0 / 72.0;

  // Render onto an offscreen (numFrames x 192) bitmap, then draw smoothly onto canvas
  const binsToShow = N_FREQS; // 0..8000 Hz
  const off = document.createElement("canvas");
  off.width = numFrames;
  off.height = binsToShow;
  const octx = off.getContext("2d");
  const img = octx.createImageData(numFrames, binsToShow);
  const d = img.data;

  for (let t = 0; t < numFrames; t++) {
    const base = t * N_FREQS;
    for (let f = 0; f < binsToShow; f++) {
      const db = 20.0 * Math.log10(Math.max(magSpec[base + f], 1e-7));
      const cIdx = Math.max(0, Math.min(255, Math.round((db - minDb) * invRange)));
      const row = binsToShow - 1 - f;
      const pIdx = (row * numFrames + t) * 4;
      d[pIdx] = MAGMA_LUT[cIdx * 3];
      d[pIdx + 1] = MAGMA_LUT[cIdx * 3 + 1];
      d[pIdx + 2] = MAGMA_LUT[cIdx * 3 + 2];
      d[pIdx + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, 0, 0, w, h);

  // Subtle frequency guide labels (2k, 4k, 6k Hz)
  ctx.font = "500 10px 'JetBrains Mono', monospace";
  ctx.fillStyle = "rgba(255,255,255,0.62)";
  for (const khz of [2, 4, 6]) {
    const y = h * (1.0 - khz / 8.0);
    ctx.fillText(`${khz}kHz`, 6, y - 3);
    ctx.fillStyle = "rgba(255,255,255,0.14)";
    ctx.fillRect(0, y, w, 1);
    ctx.fillStyle = "rgba(255,255,255,0.62)";
  }
  return peakDb;
}
