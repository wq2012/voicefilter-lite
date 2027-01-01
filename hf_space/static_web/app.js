/**
 * VoiceFilter-Lite (vflite) Static Space UI controller.
 *
 * Unifies:
 *   1. Instant 6-scenario held-out showcase with synced A/B playback, dual Magma
 *      spectrograms, real Streaming Zipformer & Nemotron-0.6B transcripts, and
 *      one-click live browser WASM verification.
 *   2. Full in-browser ONNX Runtime Web studio supporting file uploads, mic
 *      recording, 1-4 multi-user speaker enrollments, V2 Joint AEC far-end
 *      reference audio, and WAV download.
 */

import {
  causalStft,
  computeRmsDb,
  drawSpectrogram,
  encodeWav16k,
  loadAnyAudioTo16k,
  stftMagnitude,
} from "./dsp.js";
import {
  configureOrtEnv,
  isSessionCached,
  runVoiceFilterInBrowser,
} from "./inference.js";

const ORT_BASE = window.__VFL_ORT_BASE__ || "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";

let ortReadyPromise = null;
function ensureOrtLoaded() {
  if (ortReadyPromise) return ortReadyPromise;
  ortReadyPromise = new Promise((resolve, reject) => {
    if (typeof window.ort !== "undefined") {
      configureOrtEnv(ORT_BASE);
      resolve();
      return;
    }
    const script = document.createElement("script");
    script.src = `${ORT_BASE}ort.min.js`;
    script.async = true;
    script.onload = () => {
      try {
        configureOrtEnv(ORT_BASE);
        resolve();
      } catch (e) {
        reject(e);
      }
    };
    script.onerror = () => reject(new Error(`Failed to load ONNX Runtime Web from ${script.src}`));
    document.head.appendChild(script);
  });
  return ortReadyPromise;
}

const state = {
  samples: [],
  modelSpecs: null,
  activeSampleId: null,
  scAbMode: "noisy", // "noisy" | "enh"
  stAbMode: "enh",
  studioMixWav: null,
  studioMixUrl: null,
  studioRefWav: null,
  studioRefUrl: null,
  studioEnhUrl: null,
  studioEnrolls: [], // [{ id, wav, url, name }]
  nextEnrollId: 1,
  activeRecorder: null,
};

const $ = (id) => document.getElementById(id);

function formatMetricBadge(metric) {
  if (!metric) return "";
  if (metric.type === "sisdr") {
    return `${metric.gain_db >= 0 ? "+" : ""}${metric.gain_db.toFixed(1)} dB SI-SDRi`;
  }
  return `-${metric.supp_db.toFixed(1)} dB Suppressed`;
}

function setTranscriptEl(el, text, targetPresent) {
  if (!text || text.trim() === "") {
    el.textContent = targetPresent ? "(empty)" : "(silence — 0 false alarm words)";
    el.className = targetPresent ? "" : "asr-empty";
  } else {
    el.textContent = text;
    el.className = "";
  }
}

/* ---------------------------------------------------------------------------
 * Synced A/B Audio Switching Helper
 * ------------------------------------------------------------------------- */
function switchSyncedAudio(player, nextSrc, btnNoisy, btnEnh, mode) {
  const wasPlaying = !player.paused && !player.ended && player.currentTime > 0;
  const savedTime = player.currentTime || 0;
  btnNoisy.className = mode === "noisy" ? "ab-btn active-noisy" : "ab-btn";
  btnEnh.className = mode === "enh" ? "ab-btn active-clean" : "ab-btn";
  if (player.getAttribute("data-src") === nextSrc) return;

  player.setAttribute("data-src", nextSrc);
  player.src = nextSrc;
  const onMeta = () => {
    player.removeEventListener("loadedmetadata", onMeta);
    if (savedTime > 0 && Number.isFinite(player.duration) && savedTime < player.duration) {
      player.currentTime = savedTime;
    }
    if (wasPlaying) {
      player.play().catch(() => {});
    }
  };
  player.addEventListener("loadedmetadata", onMeta);
  player.load();
}

/* ---------------------------------------------------------------------------
 * Panel 1: Held-Out Showcase
 * ------------------------------------------------------------------------- */
function renderScenarioButtons() {
  const grid = $("scenario-grid");
  grid.innerHTML = "";
  for (const s of state.samples) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `scenario-btn${s.id === state.activeSampleId ? " active" : ""}`;
    btn.dataset.id = s.id;
    btn.innerHTML = `
      <div class="scenario-top">
        <span class="scenario-name">${s.title}</span>
        <span class="metric-pill">${formatMetricBadge(s.metric)}</span>
      </div>
      <div class="scenario-desc">${s.subtitle}</div>
    `;
    btn.addEventListener("click", () => selectShowcaseSample(s.id));
    grid.appendChild(btn);
  }
}

async function selectShowcaseSample(sampleId) {
  const sample = state.samples.find((x) => x.id === sampleId);
  if (!sample) return;
  state.activeSampleId = sampleId;
  renderScenarioButtons();

  $("sc-title").textContent = sample.title;
  $("sc-subtitle").textContent = sample.subtitle;
  $("sc-model-tag").textContent = `${sample.recommended_model} · INT8 ONNX`;
  $("sc-metric-tag").textContent = formatMetricBadge(sample.metric);

  const gtEl = $("sc-gt-line");
  if (sample.target_present) {
    gtEl.innerHTML = `<strong>Reference:</strong> ${sample.ground_truth}`;
  } else {
    gtEl.innerHTML = `<strong>Reference:</strong> <em>Target speaker absent (expected silence)</em>`;
  }
  setTranscriptEl($("sc-zipf-before"), sample.asr.zipformer_before, true);
  setTranscriptEl($("sc-nemo-before"), sample.asr.nemotron_before, true);
  setTranscriptEl($("sc-zipf-after"), sample.asr.zipformer_after, sample.target_present);
  setTranscriptEl($("sc-nemo-after"), sample.asr.nemotron_after, sample.target_present);

  // Reset A/B player to Original Mixture initially so listeners hear the dramatic improvement
  state.scAbMode = "noisy";
  const player = $("sc-player");
  player.pause();
  player.currentTime = 0;
  player.removeAttribute("data-src");
  switchSyncedAudio(player, sample.mix_url, $("sc-ab-noisy"), $("sc-ab-enh"), "noisy");

  // Auxiliary tracks: enrollments, optional far-end ref, optional clean oracle
  const aux = $("sc-aux-tracks");
  aux.innerHTML = "";
  sample.enroll_urls.forEach((url, idx) => {
    const div = document.createElement("div");
    div.className = "aux-track";
    div.innerHTML = `<label>Enrolled Speaker #${idx + 1}</label><audio controls preload="none" src="${url}"></audio>`;
    aux.appendChild(div);
  });
  if (sample.ref_url) {
    const div = document.createElement("div");
    div.className = "aux-track";
    div.innerHTML = `<label>Far-End Loudspeaker Reference (V2 AEC)</label><audio controls preload="none" src="${sample.ref_url}"></audio>`;
    aux.appendChild(div);
  }
  if (sample.clean_url) {
    const div = document.createElement("div");
    div.className = "aux-track";
    div.innerHTML = `<label>Oracle Clean Target Reference</label><audio controls preload="none" src="${sample.clean_url}"></audio>`;
    aux.appendChild(div);
  }

  // Fetch & draw exact synchronized Magma spectrograms with shared dB peak
  try {
    const [mixBuf, enhBuf] = await Promise.all([
      fetch(sample.mix_url).then((r) => r.arrayBuffer()),
      fetch(sample.enhanced_url).then((r) => r.arrayBuffer()),
    ]);
    if (state.activeSampleId !== sampleId) return;
    const [mixWav, enhWav] = await Promise.all([
      loadAnyAudioTo16k(mixBuf),
      loadAnyAudioTo16k(enhBuf),
    ]);
    const mixStft = causalStft(mixWav);
    const enhStft = causalStft(enhWav);
    const mixMag = stftMagnitude(mixStft.numFrames, mixStft.re, mixStft.im);
    const enhMag = stftMagnitude(enhStft.numFrames, enhStft.re, enhStft.im);
    const peakDb = drawSpectrogram($("sc-canvas-mix"), mixStft.numFrames, mixMag, null);
    drawSpectrogram($("sc-canvas-enh"), enhStft.numFrames, enhMag, peakDb);
    $("sc-mix-rms").textContent = `${computeRmsDb(mixWav).toFixed(1)} dBFS · ${sample.duration_sec}s`;
    $("sc-enh-rms").textContent = `${computeRmsDb(enhWav).toFixed(1)} dBFS`;
  } catch (err) {
    console.warn("Spectrogram draw failed:", err);
  }
}

/* ---------------------------------------------------------------------------
 * Panel 2: Live In-Browser Studio (Upload / Mic / Preset -> ONNX WASM)
 * ------------------------------------------------------------------------- */
function setTab(mode) {
  const isShowcase = mode === "showcase";
  $("tab-showcase").classList.toggle("active", isShowcase);
  $("tab-showcase").setAttribute("aria-selected", String(isShowcase));
  $("tab-studio").classList.toggle("active", !isShowcase);
  $("tab-studio").setAttribute("aria-selected", String(!isShowcase));
  $("panel-showcase").classList.toggle("panel-hidden", !isShowcase);
  $("panel-studio").classList.toggle("panel-hidden", isShowcase);
}

function getSelectedModelSpec() {
  const id = $("studio-model-select").value;
  return state.modelSpecs.models.find((m) => m.id === id) || state.modelSpecs.models[0];
}

function refreshModelMetadataUI() {
  const spec = getSelectedModelSpec();
  if (!spec) return;
  $("studio-model-desc").textContent =
    `${spec.description} (${spec.size_mb}, ${spec.causal ? "Strict Causal" : "Non-Causal"}, ~${spec.wasm_speed} browser WASM).`;
  const spkCached = isSessionCached(state.modelSpecs.speaker_encoder.id);
  const modCached = isSessionCached(spec.id);
  $("studio-cache-hint").textContent =
    spkCached && modCached ? "Cached in browser memory (instant)" : `Downloads ${spec.size_mb} once from HF Hub`;
  $("ref-hint").textContent = spec.enable_aec
    ? "Recommended for V2 Joint AEC (cancels far-end echo)"
    : "Ignored unless V2 Joint AEC model is selected";
  $("ref-group").style.opacity = spec.enable_aec ? "1" : "0.65";
}

function setSlotPreview(audioEl, url) {
  audioEl.src = url;
  audioEl.classList.remove("panel-hidden");
}

function revokeUrl(url) {
  if (url && url.startsWith("blob:")) URL.revokeObjectURL(url);
}

async function startStopMicRecording(buttonEl, onAudioReady) {
  if (state.activeRecorder && state.activeRecorder.button === buttonEl) {
    state.activeRecorder.recorder.stop();
    return;
  }
  if (state.activeRecorder) {
    state.activeRecorder.recorder.stop();
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showStudioError("Microphone recording is unavailable in this browser context.");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const chunks = [];
    const rec = new MediaRecorder(stream);
    state.activeRecorder = { recorder: rec, button: buttonEl, stream };
    buttonEl.classList.add("recording");
    buttonEl.textContent = "Stop";

    rec.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) chunks.push(ev.data);
    };
    rec.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      buttonEl.classList.remove("recording");
      buttonEl.textContent = "Record";
      state.activeRecorder = null;
      try {
        const blob = new Blob(chunks, { type: rec.mimeType || "audio/webm" });
        const wav = await loadAnyAudioTo16k(await blob.arrayBuffer());
        const wavBlob = encodeWav16k(wav);
        onAudioReady(wav, URL.createObjectURL(wavBlob), `Mic recording (${(wav.length / 16000).toFixed(1)}s)`);
      } catch (e) {
        showStudioError(`Failed to decode recording: ${e.message}`);
      }
    };
    rec.start();
  } catch (e) {
    showStudioError(`Microphone permission denied or unavailable: ${e.message}`);
  }
}

function renderEnrollSlots() {
  const container = $("enroll-slots-container");
  container.innerHTML = "";
  state.studioEnrolls.forEach((slot, idx) => {
    const div = document.createElement("div");
    div.className = `audio-slot${slot.wav ? " filled" : ""}`;
    div.innerHTML = `
      <div class="slot-row">
        <span class="slot-file-label">${slot.name || `Speaker #${idx + 1}: no audio loaded`}</span>
        <div class="slot-actions">
          <label class="file-btn">Upload<input type="file" accept="audio/*" /></label>
          <button class="btn btn-rec" type="button">Record</button>
          ${state.studioEnrolls.length > 1 ? '<button class="btn btn-secondary rm-btn" type="button" style="padding:5px 8px;font-size:0.76rem;">×</button>' : ""}
        </div>
      </div>
      <audio controls class="${slot.url ? "" : "panel-hidden"}" ${slot.url ? `src="${slot.url}"` : ""} style="width:100%;height:32px;"></audio>
    `;
    const fileInput = div.querySelector('input[type="file"]');
    fileInput.addEventListener("change", async (ev) => {
      const f = ev.target.files && ev.target.files[0];
      if (!f) return;
      try {
        clearStudioError();
        const wav = await loadAnyAudioTo16k(await f.arrayBuffer());
        revokeUrl(slot.url);
        slot.wav = wav;
        slot.url = URL.createObjectURL(encodeWav16k(wav));
        slot.name = `Spk #${idx + 1}: ${f.name} (${(wav.length / 16000).toFixed(1)}s)`;
        renderEnrollSlots();
      } catch (e) {
        showStudioError(`Could not decode ${f.name}: ${e.message}`);
      }
    });
    const recBtn = div.querySelector(".btn-rec");
    recBtn.addEventListener("click", () => {
      startStopMicRecording(recBtn, (wav, url, name) => {
        revokeUrl(slot.url);
        slot.wav = wav;
        slot.url = url;
        slot.name = `Spk #${idx + 1}: ${name}`;
        renderEnrollSlots();
      });
    });
    const rmBtn = div.querySelector(".rm-btn");
    if (rmBtn) {
      rmBtn.addEventListener("click", () => {
        revokeUrl(slot.url);
        state.studioEnrolls = state.studioEnrolls.filter((x) => x.id !== slot.id);
        renderEnrollSlots();
      });
    }
    container.appendChild(div);
  });
  $("add-enroll-btn").disabled = state.studioEnrolls.length >= 4;
}

function addEnrollSlot(initial = null) {
  if (state.studioEnrolls.length >= 4) return;
  state.studioEnrolls.push({
    id: state.nextEnrollId++,
    wav: initial ? initial.wav : null,
    url: initial ? initial.url : null,
    name: initial ? initial.name : "",
  });
  renderEnrollSlots();
}

function showStudioError(msg) {
  const el = $("studio-error");
  el.textContent = msg;
  el.classList.remove("panel-hidden");
}

function clearStudioError() {
  $("studio-error").classList.add("panel-hidden");
}

function updateProgress(text, pct) {
  $("studio-progress").classList.remove("panel-hidden");
  $("studio-progress-text").textContent = text;
  $("studio-progress-fill").style.width = `${Math.max(0, Math.min(100, pct))}%`;
}

async function loadPresetIntoStudio(sampleId, autoRun = false) {
  const sample = state.samples.find((x) => x.id === sampleId);
  if (!sample) return;
  clearStudioError();
  $("studio-model-select").value = sample.recommended_model;
  $("studio-preset-select").value = sample.id;
  refreshModelMetadataUI();

  // Load mixture
  const mixBuf = await fetch(sample.mix_url).then((r) => r.arrayBuffer());
  const mixWav = await loadAnyAudioTo16k(mixBuf);
  revokeUrl(state.studioMixUrl);
  state.studioMixWav = mixWav;
  state.studioMixUrl = URL.createObjectURL(encodeWav16k(mixWav));
  $("slot-mix").classList.add("filled");
  $("label-mix").textContent = `${sample.id}_mix.wav (${(mixWav.length / 16000).toFixed(1)}s)`;
  setSlotPreview($("preview-mix"), state.studioMixUrl);

  // Load enrollments
  state.studioEnrolls.forEach((s) => revokeUrl(s.url));
  state.studioEnrolls = [];
  for (let i = 0; i < sample.enroll_urls.length; i++) {
    const u = sample.enroll_urls[i];
    const wav = await loadAnyAudioTo16k(await fetch(u).then((r) => r.arrayBuffer()));
    state.studioEnrolls.push({
      id: state.nextEnrollId++,
      wav,
      url: URL.createObjectURL(encodeWav16k(wav)),
      name: `Spk #${i + 1}: preset enroll_${i + 1}.wav (${(wav.length / 16000).toFixed(1)}s)`,
    });
  }
  renderEnrollSlots();

  // Load optional far-end ref
  revokeUrl(state.studioRefUrl);
  if (sample.ref_url) {
    const refWav = await loadAnyAudioTo16k(await fetch(sample.ref_url).then((r) => r.arrayBuffer()));
    state.studioRefWav = refWav;
    state.studioRefUrl = URL.createObjectURL(encodeWav16k(refWav));
    $("slot-ref").classList.add("filled");
    $("label-ref").textContent = `${sample.id}_ref.wav (${(refWav.length / 16000).toFixed(1)}s)`;
    setSlotPreview($("preview-ref"), state.studioRefUrl);
    $("clear-ref").classList.remove("panel-hidden");
  } else {
    state.studioRefWav = null;
    state.studioRefUrl = null;
    $("slot-ref").classList.remove("filled");
    $("label-ref").textContent = "Optional (far-end echo playback)";
    $("preview-ref").classList.add("panel-hidden");
    $("clear-ref").classList.add("panel-hidden");
  }

  if (autoRun) {
    await executeStudioInference();
  }
}

async function executeStudioInference() {
  clearStudioError();
  const enrolledWavs = state.studioEnrolls.filter((s) => s.wav).map((s) => s.wav);
  if (!state.studioMixWav) {
    showStudioError("Please upload, record, or load a noisy mixture audio clip first.");
    return null;
  }
  if (enrolledWavs.length === 0) {
    showStudioError("Please provide at least one target speaker enrollment audio clip.");
    return null;
  }

  const runBtn = $("run-studio-btn");
  runBtn.disabled = true;
  try {
    updateProgress("Loading ONNX Runtime Web (WASM)…", 6);
    await ensureOrtLoaded();
    const modelSpec = getSelectedModelSpec();
    const speakerSpec = state.modelSpecs.speaker_encoder;

    const result = await runVoiceFilterInBrowser({
      mixtureWav: state.studioMixWav,
      enrolledWavs,
      refWav: modelSpec.enable_aec ? state.studioRefWav : null,
      modelSpec,
      speakerSpec,
      onStatus: (ev) => {
        if (ev.stage === "download") {
          const mbLoaded = (ev.loaded / 1e6).toFixed(1);
          const mbTotal = ev.total ? (ev.total / 1e6).toFixed(1) : "?";
          const pct = ev.total ? 10 + (ev.loaded / ev.total) * 55 : 25;
          updateProgress(`Downloading ${ev.label} (${mbLoaded} / ${mbTotal} MB)…`, pct);
        } else if (ev.stage === "compile") {
          updateProgress(`Compiling ${ev.label} WASM session…`, 72);
        } else if (ev.stage === "embed") {
          updateProgress(`Extracting speaker embedding ${ev.index}/${ev.total}…`, 80);
        } else if (ev.stage === "infer") {
          updateProgress(`Running ${ev.modelId} in browser WASM…`, 90);
        }
      },
    });

    updateProgress("Done — rendered audio & spectrograms.", 100);
    refreshModelMetadataUI();

    revokeUrl(state.studioEnhUrl);
    const enhBlob = encodeWav16k(result.enhancedWav);
    state.studioEnhUrl = URL.createObjectURL(enhBlob);

    $("tele-embed").textContent = `${result.embedMs.toFixed(0)} ms`;
    $("tele-tse").textContent = `${result.tseMs.toFixed(0)} ms`;
    $("tele-rtf").textContent = `${result.rtf.toFixed(2)}×`;
    $("tele-rms").textContent = `${result.rmsDeltaDb >= 0 ? "+" : ""}${result.rmsDeltaDb.toFixed(1)} dB`;
    $("studio-out-sub").textContent =
      `${modelSpec.id} · ${result.durationSec.toFixed(2)}s audio · ${result.numEnrolled} enrolled speaker(s) · computed locally in WASM.`;

    const dlBtn = $("download-wav-btn");
    dlBtn.href = state.studioEnhUrl;
    dlBtn.download = `vflite_${modelSpec.id}.wav`;
    dlBtn.classList.remove("panel-hidden");

    $("studio-ab-bar").classList.remove("panel-hidden");
    state.stAbMode = "enh";
    const stPlayer = $("st-player");
    stPlayer.pause();
    stPlayer.currentTime = 0;
    stPlayer.removeAttribute("data-src");
    switchSyncedAudio(stPlayer, state.studioEnhUrl, $("st-ab-noisy"), $("st-ab-enh"), "enh");

    const peakDb = drawSpectrogram($("st-canvas-mix"), result.numFrames, result.noisyMag, null);
    drawSpectrogram($("st-canvas-enh"), result.numFrames, result.enhancedMag, peakDb);
    $("st-mix-rms").textContent = `${computeRmsDb(state.studioMixWav).toFixed(1)} dBFS`;
    $("st-enh-rms").textContent = `${computeRmsDb(result.enhancedWav).toFixed(1)} dBFS`;

    setTimeout(() => $("studio-progress").classList.add("panel-hidden"), 1400);
    return result;
  } catch (err) {
    console.error(err);
    showStudioError(`Inference error: ${err && err.message ? err.message : String(err)}`);
    $("studio-progress").classList.add("panel-hidden");
    return null;
  } finally {
    runBtn.disabled = false;
  }
}

/* ---------------------------------------------------------------------------
 * Bootstrap & Event Wiring
 * ------------------------------------------------------------------------- */
async function init() {
  // Copy pip install button
  $("copy-install-btn").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText("pip install vflite");
      $("copy-install-tag").textContent = "Copied!";
      setTimeout(() => ($("copy-install-tag").textContent = "Copy"), 1500);
    } catch {
      $("copy-install-tag").textContent = "pip install vflite";
    }
  });

  // Tabs
  $("tab-showcase").addEventListener("click", () => setTab("showcase"));
  $("tab-studio").addEventListener("click", () => setTab("studio"));

  // Showcase A/B switcher
  $("sc-ab-noisy").addEventListener("click", () => {
    const s = state.samples.find((x) => x.id === state.activeSampleId);
    if (!s) return;
    state.scAbMode = "noisy";
    switchSyncedAudio($("sc-player"), s.mix_url, $("sc-ab-noisy"), $("sc-ab-enh"), "noisy");
  });
  $("sc-ab-enh").addEventListener("click", () => {
    const s = state.samples.find((x) => x.id === state.activeSampleId);
    if (!s) return;
    state.scAbMode = "enh";
    switchSyncedAudio($("sc-player"), s.enhanced_url, $("sc-ab-noisy"), $("sc-ab-enh"), "enh");
  });

  // Studio A/B switcher
  $("st-ab-noisy").addEventListener("click", () => {
    if (!state.studioMixUrl) return;
    state.stAbMode = "noisy";
    switchSyncedAudio($("st-player"), state.studioMixUrl, $("st-ab-noisy"), $("st-ab-enh"), "noisy");
  });
  $("st-ab-enh").addEventListener("click", () => {
    if (!state.studioEnhUrl) return;
    state.stAbMode = "enh";
    switchSyncedAudio($("st-player"), state.studioEnhUrl, $("st-ab-noisy"), $("st-ab-enh"), "enh");
  });

  // Verify live in browser button
  $("sc-rerun-wasm-btn").addEventListener("click", async () => {
    const sid = state.activeSampleId;
    if (!sid) return;
    $("sc-player").pause();
    setTab("studio");
    await loadPresetIntoStudio(sid, true);
  });

  // Studio file inputs & recorders
  $("file-mix").addEventListener("change", async (ev) => {
    const f = ev.target.files && ev.target.files[0];
    if (!f) return;
    try {
      clearStudioError();
      const wav = await loadAnyAudioTo16k(await f.arrayBuffer());
      revokeUrl(state.studioMixUrl);
      state.studioMixWav = wav;
      state.studioMixUrl = URL.createObjectURL(encodeWav16k(wav));
      $("slot-mix").classList.add("filled");
      $("label-mix").textContent = `${f.name} (${(wav.length / 16000).toFixed(1)}s)`;
      setSlotPreview($("preview-mix"), state.studioMixUrl);
    } catch (e) {
      showStudioError(`Could not decode ${f.name}: ${e.message}`);
    }
  });
  $("rec-mix").addEventListener("click", () => {
    startStopMicRecording($("rec-mix"), (wav, url, name) => {
      revokeUrl(state.studioMixUrl);
      state.studioMixWav = wav;
      state.studioMixUrl = url;
      $("slot-mix").classList.add("filled");
      $("label-mix").textContent = name;
      setSlotPreview($("preview-mix"), url);
    });
  });

  $("file-ref").addEventListener("change", async (ev) => {
    const f = ev.target.files && ev.target.files[0];
    if (!f) return;
    try {
      clearStudioError();
      const wav = await loadAnyAudioTo16k(await f.arrayBuffer());
      revokeUrl(state.studioRefUrl);
      state.studioRefWav = wav;
      state.studioRefUrl = URL.createObjectURL(encodeWav16k(wav));
      $("slot-ref").classList.add("filled");
      $("label-ref").textContent = `${f.name} (${(wav.length / 16000).toFixed(1)}s)`;
      setSlotPreview($("preview-ref"), state.studioRefUrl);
      $("clear-ref").classList.remove("panel-hidden");
    } catch (e) {
      showStudioError(`Could not decode ${f.name}: ${e.message}`);
    }
  });
  $("rec-ref").addEventListener("click", () => {
    startStopMicRecording($("rec-ref"), (wav, url, name) => {
      revokeUrl(state.studioRefUrl);
      state.studioRefWav = wav;
      state.studioRefUrl = url;
      $("slot-ref").classList.add("filled");
      $("label-ref").textContent = name;
      setSlotPreview($("preview-ref"), url);
      $("clear-ref").classList.remove("panel-hidden");
    });
  });
  $("clear-ref").addEventListener("click", () => {
    revokeUrl(state.studioRefUrl);
    state.studioRefWav = null;
    state.studioRefUrl = null;
    $("slot-ref").classList.remove("filled");
    $("label-ref").textContent = "Optional (far-end echo playback)";
    $("preview-ref").classList.add("panel-hidden");
    $("clear-ref").classList.add("panel-hidden");
  });

  $("add-enroll-btn").addEventListener("click", () => addEnrollSlot());
  $("studio-model-select").addEventListener("change", refreshModelMetadataUI);
  $("studio-preset-select").addEventListener("change", (ev) => {
    if (ev.target.value) loadPresetIntoStudio(ev.target.value, false);
  });
  $("run-studio-btn").addEventListener("click", executeStudioInference);

  // Load samples.json and model_specs.json
  const [samples, specs] = await Promise.all([
    fetch("samples/samples.json").then((r) => r.json()),
    fetch("model_specs.json").then((r) => r.json()),
  ]);
  state.samples = samples;
  state.modelSpecs = specs;

  // Populate model selector & preset selector
  const modelSel = $("studio-model-select");
  modelSel.innerHTML = "";
  for (const m of specs.models) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = `${m.label} — ${m.size_mb}`;
    modelSel.appendChild(opt);
  }
  const presetSel = $("studio-preset-select");
  for (const s of samples) {
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = `${s.title} (${formatMetricBadge(s.metric)})`;
    presetSel.appendChild(opt);
  }

  addEnrollSlot();
  refreshModelMetadataUI();
  if (samples.length > 0) {
    await selectShowcaseSample(samples[0].id);
  }

  // Expose minimal verification hook for automated end-to-end parity tests
  window.__VFLITE_APP__ = {
    state,
    setTab,
    selectShowcaseSample,
    loadPresetIntoStudio,
    executeStudioInference,
  };
}

init().catch((err) => {
  console.error("Failed to initialize VoiceFilter-Lite Static Space:", err);
  $("sc-title").textContent = "Initialization error";
  $("sc-subtitle").textContent = err.message;
});
