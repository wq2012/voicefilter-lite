/**
 * Pure-browser ONNX Runtime Web (WASM) engine for VoiceFilter-Lite (vflite) + FlaxSpeaker.
 *
 * Downloads INT8 ONNX checkpoints directly from Hugging Face Hub over CORS,
 * caches compiled InferenceSessions in memory, and runs end-to-end speaker enrollment
 * + target speaker extraction / V2 Joint AEC completely on the visitor's CPU.
 */

import {
  N_FREQS,
  SAMPLE_RATE,
  causalIstft,
  causalStft,
  compressComplexSpec,
  compressMagSpec,
  computeRmsDb,
  decompressComplexSpec,
  decompressMagWithNoisyPhase,
  extractFlaxSpeakerFeatures,
  l2Normalize,
  stftMagnitude,
} from "./dsp.js";

const sessionCache = new Map();

async function fetchModelBytesWithProgress(url, onProgress) {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Model download failed (HTTP ${resp.status}) for ${url}`);
  }
  const total = Number(resp.headers.get("content-length") || 0);
  if (!resp.body || !total) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    if (onProgress) onProgress(buf.byteLength, buf.byteLength);
    return buf;
  }
  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    if (onProgress) onProgress(loaded, total);
  }
  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const ch of chunks) {
    merged.set(ch, offset);
    offset += ch.byteLength;
  }
  return merged;
}

export function configureOrtEnv(wasmPaths = null) {
  if (typeof window.ort === "undefined") {
    throw new Error("onnxruntime-web failed to load. Please check network connectivity.");
  }
  // Single-threaded WASM works everywhere without COOP/COEP SharedArrayBuffer headers
  window.ort.env.wasm.numThreads = 1;
  if (wasmPaths) {
    window.ort.env.wasm.wasmPaths = wasmPaths;
  }
}

export async function getOrLoadSession(cacheKey, url, onStatus) {
  if (sessionCache.has(cacheKey)) {
    return sessionCache.get(cacheKey);
  }
  if (onStatus) onStatus({ stage: "download", label: cacheKey, loaded: 0, total: 0 });
  const bytes = await fetchModelBytesWithProgress(url, (loaded, total) => {
    if (onStatus) onStatus({ stage: "download", label: cacheKey, loaded, total });
  });
  if (onStatus) onStatus({ stage: "compile", label: cacheKey });
  const sess = await window.ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
  });
  sessionCache.set(cacheKey, sess);
  return sess;
}

export function isSessionCached(cacheKey) {
  return sessionCache.has(cacheKey);
}

/**
 * Extract L2-normalized 256-D speaker embedding via FlaxSpeaker Base-Diar INT8 ONNX.
 */
export async function embedSpeakerAudio(wav16k, speakerSpec, onStatus) {
  const sess = await getOrLoadSession(speakerSpec.id, speakerSpec.url, onStatus);
  const { numFrames, data } = extractFlaxSpeakerFeatures(wav16k);
  const featTensor = new window.ort.Tensor("float32", data, [1, numFrames, 80]);
  const out = await sess.run({ [sess.inputNames[0]]: featTensor });
  const rawEmb = out[sess.outputNames[0]].data;
  return l2Normalize(rawEmb);
}

/**
 * Full in-browser VoiceFilter-Lite V1 / V2 Joint AEC enhancement pipeline.
 */
export async function runVoiceFilterInBrowser({
  mixtureWav,
  enrolledWavs,
  refWav = null,
  modelSpec,
  speakerSpec,
  onStatus = null,
}) {
  if (!mixtureWav || mixtureWav.length === 0) {
    throw new Error("Please provide a non-empty noisy mixture audio clip.");
  }
  if (!enrolledWavs || enrolledWavs.length === 0) {
    throw new Error("Please provide at least one target speaker enrollment clip.");
  }

  // 1. Extract 1..6 enrolled speaker embeddings via FlaxSpeaker Base INT8
  const tEmb0 = performance.now();
  const kMax = 6;
  const kCount = Math.min(enrolledWavs.length, kMax);
  const spkEmbs = new Float32Array(kMax * 256);
  const spkMask = new Float32Array(kMax);
  for (let k = 0; k < kCount; k++) {
    if (onStatus) onStatus({ stage: "embed", index: k + 1, total: kCount });
    const emb = await embedSpeakerAudio(enrolledWavs[k], speakerSpec, onStatus);
    spkEmbs.set(emb, k * 256);
    spkMask[k] = 1.0;
  }
  const embedMs = performance.now() - tEmb0;

  // 2. Load & compile target VoiceFilter-Lite INT8 ONNX model (cached after 1st run)
  const vflSess = await getOrLoadSession(modelSpec.id, modelSpec.url, onStatus);

  // 3. Causal STFT + feature compression
  if (onStatus) onStatus({ stage: "infer", modelId: modelSpec.id });
  const tInf0 = performance.now();
  const origLen = mixtureWav.length;
  const noisySpec = causalStft(mixtureWav);
  const T = noisySpec.numFrames;
  const noisyMag = stftMagnitude(T, noisySpec.re, noisySpec.im);

  const feeds = {
    speaker_embs: new window.ort.Tensor("float32", spkEmbs, [1, kMax, 256]),
    speaker_mask: new window.ort.Tensor("float32", spkMask, [1, kMax]),
  };

  if (modelSpec.output_mode === "waveform_crm") {
    const noisyComp = compressComplexSpec(T, noisySpec.re, noisySpec.im);
    feeds.noisy_features = new window.ort.Tensor("float32", noisyComp, [1, T, N_FREQS, 2]);
    if (modelSpec.enable_aec) {
      let refAligned = new Float32Array(origLen);
      if (refWav && refWav.length > 0) {
        refAligned.set(refWav.subarray(0, Math.min(origLen, refWav.length)), 0);
      }
      const refSpec = causalStft(refAligned);
      const refComp = compressComplexSpec(T, refSpec.re, refSpec.im);
      feeds.ref_features = new window.ort.Tensor("float32", refComp, [1, T, N_FREQS, 2]);
    }
  } else if (modelSpec.output_mode === "stft_mag") {
    const noisyMagComp = compressMagSpec(noisyMag);
    feeds.noisy_features = new window.ort.Tensor("float32", noisyMagComp, [1, T, N_FREQS]);
  } else {
    throw new Error(`Unsupported browser output_mode: ${modelSpec.output_mode}`);
  }

  // Zero-initialized causal streaming state tensors
  for (const st of modelSpec.state_inputs || []) {
    const size = st.shape.reduce((a, b) => a * b, 1);
    feeds[st.name] =
      st.dtype === "int32"
        ? new window.ort.Tensor("int32", new Int32Array(size), st.shape)
        : new window.ort.Tensor("float32", new Float32Array(size), st.shape);
  }

  // 4. Execute neural network in browser WASM
  const outputs = await vflSess.run(feeds);
  const enhRaw = outputs.enhanced.data;

  // 5. Decompress & exact COLA-normalized Overlap-Add iSTFT
  let enhancedWav;
  let enhancedMag;
  if (modelSpec.output_mode === "waveform_crm") {
    const { re: enhRe, im: enhIm } = decompressComplexSpec(T, enhRaw);
    enhancedWav = causalIstft(T, enhRe, enhIm, origLen);
    enhancedMag = stftMagnitude(T, enhRe, enhIm);
  } else {
    const { re: enhRe, im: enhIm, linMag } = decompressMagWithNoisyPhase(
      T,
      enhRaw,
      noisySpec.re,
      noisySpec.im
    );
    enhancedWav = causalIstft(T, enhRe, enhIm, origLen);
    enhancedMag = linMag;
  }

  const tseMs = performance.now() - tInf0;
  const durationSec = origLen / SAMPLE_RATE;
  const rtf = tseMs / 1000.0 / Math.max(durationSec, 1e-6);
  const rmsDeltaDb = computeRmsDb(enhancedWav) - computeRmsDb(mixtureWav);

  return {
    enhancedWav,
    numFrames: T,
    noisyMag,
    enhancedMag,
    embedMs,
    tseMs,
    rtf,
    durationSec,
    rmsDeltaDb,
    numEnrolled: kCount,
  };
}
