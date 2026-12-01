/**
 * Main Application Controller & High-DPI Canvas Renderer
 * Renders:
 * - Orthogonal Dual Epicycles: Top X_N(t) chain + Left Y_N(t) chain + dashed orthogonal projection lines
 * - Complex 2D Epicycles: Single chain of rotating phasors z_N(t)
 * - Traced glowing copper path + subtle ghost target silhouette
 * - Interactive Freehand drawing & Live FFT Spectrum editor
 */

import {
  DEFAULT_SAMPLES,
  resampleAndNormalizePath,
  computeFourierDecomposition,
  getApproximationErrorPercent,
  reconstructCurveForN
} from './fft.js';
import { PRESET_CATALOG } from './presets.js';
import {
  stitchStrokesIntoContinuousPath,
  vectorizeImageToPath,
  sampleSvgPathString,
  evaluateParametricEquations,
  PARAMETRIC_PRESETS
} from './vectorizer.js';

const stageCanvas = document.getElementById('stageCanvas');
const ctx = stageCanvas.getContext('2d');
const spectrumCanvas = document.getElementById('spectrumCanvas');
const sctx = spectrumCanvas.getContext('2d');

// UI Elements
const telemetryN = document.getElementById('telemetryN');
const telemetryErr = document.getElementById('telemetryErr');
const topProgressFill = document.getElementById('topProgressFill');
const nSlider = document.getElementById('nSlider');
const nSliderReadout = document.getElementById('nSliderReadout');
const quickNChips = document.getElementById('quickNChips');
const autoSweepBtn = document.getElementById('autoSweepBtn');
const playPauseBtn = document.getElementById('playPauseBtn');
const restartCycleBtn = document.getElementById('restartCycleBtn');
const modeOrthogonalBtn = document.getElementById('modeOrthogonalBtn');
const modeComplexBtn = document.getElementById('modeComplexBtn');
const speedSlider = document.getElementById('speedSlider');
const speedReadout = document.getElementById('speedReadout');
const ghostOpacitySlider = document.getElementById('ghostOpacitySlider');
const ghostOpacityReadout = document.getElementById('ghostOpacityReadout');
const epicycleOpacitySlider = document.getElementById('epicycleOpacitySlider');
const epicycleOpacityReadout = document.getElementById('epicycleOpacityReadout');
const sortByRadiusChk = document.getElementById('sortByRadiusChk');
const showFullClosedChk = document.getElementById('showFullClosedChk');
const activePresetBadge = document.getElementById('activePresetBadge');
const presetGrid = document.getElementById('presetGrid');
const drawerToggleBtn = document.getElementById('drawerToggleBtn');
const drawerToggleLabel = document.getElementById('drawerToggleLabel');

// Manual input elements
const startFreehandBtn = document.getElementById('startFreehandBtn');
const drawModeBanner = document.getElementById('drawModeBanner');
const finishDrawBtn = document.getElementById('finishDrawBtn');
const clearDrawBtn = document.getElementById('clearDrawBtn');
const cancelDrawBtn = document.getElementById('cancelDrawBtn');
const parametricPresetChips = document.getElementById('parametricPresetChips');
const paramXInput = document.getElementById('paramXInput');
const paramYInput = document.getElementById('paramYInput');
const applyParametricBtn = document.getElementById('applyParametricBtn');
const imageUploadInput = document.getElementById('imageUploadInput');
const svgPathTextarea = document.getElementById('svgPathTextarea');
const applySvgPathBtn = document.getElementById('applySvgPathBtn');
const manualStatusMsg = document.getElementById('manualStatusMsg');

// Spectrum & Coefficient Tweaker elements
const selectedHarmonicBadge = document.getElementById('selectedHarmonicBadge');
const coeffEditKLabel = document.getElementById('coeffEditKLabel');
const editKSlider = document.getElementById('editKSlider');
const editKVal = document.getElementById('editKVal');
const akSlider = document.getElementById('akSlider');
const bkSlider = document.getElementById('bkSlider');
const ckSlider = document.getElementById('ckSlider');
const dkSlider = document.getElementById('dkSlider');
const akVal = document.getElementById('akVal');
const bkVal = document.getElementById('bkVal');
const ckVal = document.getElementById('ckVal');
const dkVal = document.getElementById('dkVal');
const zeroAllButFirstBtn = document.getElementById('zeroAllButFirstBtn');

// Application State
const state = {
  presetId: 'dragonfly',
  decomp: null,
  N: 1536,
  maxN: DEFAULT_SAMPLES >> 1,
  mode: 'orthogonal', // 'orthogonal' | 'complex'
  isPlaying: true,
  autoSweepN: false,
  sweepAcc: 0,
  speed: 1.0,
  ghostOpacity: 0.38,
  epicycleOpacity: 0.85,
  sortByRadius: true,
  showFullClosedLoop: false,
  timePhase: 0, // [0, 2*PI)
  tracedPoints: [],
  cachedClosedCurve: [],
  selectedK: 1,
  // Freehand drawing mode
  isDrawingMode: false,
  isPointerDown: false,
  freehandStrokes: [],
  currentStroke: []
};

// Resize canvas for crisp Retina / High-DPI display
function resizeStage() {
  const dpr = window.devicePixelRatio || 1;
  stageCanvas.width = Math.floor(window.innerWidth * dpr);
  stageCanvas.height = Math.floor(window.innerHeight * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
window.addEventListener('resize', resizeStage);
resizeStage();

// Compute stage layout coordinates dynamically based on viewport and drawer state
function getStageLayout() {
  const w = window.innerWidth;
  const h = window.innerHeight;
  const drawerCollapsed = document.body.classList.contains('drawer-collapsed');
  const usableW = drawerCollapsed ? w : Math.max(480, w - 380);

  if (state.mode === 'orthogonal') {
    // Matches the reference screenshot layout:
    // Drawing sits in the lower-right quadrant of the stage
    // Top X-epicycle chain sits directly above the drawing center
    // Left Y-epicycle chain sits directly to the left of the drawing center
    const drawRadius = Math.min(usableW * 0.23, h * 0.235);
    const drawCx = usableW * 0.63;
    const drawCy = h * 0.61;
    const xChainCx = drawCx;
    const xChainCy = h * 0.23;
    const yChainCx = usableW * 0.21;
    const yChainCy = drawCy;

    return {
      usableW,
      h,
      drawCx,
      drawCy,
      drawRadius,
      xChainCx,
      xChainCy,
      yChainCx,
      yChainCy
    };
  } else {
    // Complex 2D single-chain mode: centered in the usable stage
    const drawRadius = Math.min(usableW * 0.34, h * 0.34);
    const drawCx = usableW * 0.52;
    const drawCy = h * 0.50;
    return {
      usableW,
      h,
      drawCx,
      drawCy,
      drawRadius,
      xChainCx: drawCx,
      xChainCy: drawCy,
      yChainCx: drawCx,
      yChainCy: drawCy
    };
  }
}

// Update N and refresh telemetry + precomputed closed curve
function setHarmonicCount(newN, resetTrace = false) {
  if (!state.decomp) return;
  const clamped = Math.max(1, Math.min(Math.round(newN), state.decomp.maxN));
  state.N = clamped;
  nSlider.value = clamped;
  nSliderReadout.textContent = `${clamped} / ${state.decomp.maxN}`;
  telemetryN.textContent = clamped;

  const errPct = getApproximationErrorPercent(state.decomp, clamped);
  telemetryErr.textContent = `${errPct.toFixed(2)}%`;

  // Highlight matching quick chip
  quickNChips.querySelectorAll('.chip').forEach(chip => {
    chip.classList.toggle('active', Number(chip.dataset.n) === clamped);
  });

  state.cachedClosedCurve = reconstructCurveForN(state.decomp, clamped, 2048);
  if (resetTrace) {
    state.tracedPoints = [];
    state.timePhase = 0;
  }
  drawSpectrumChart();
}

// Load a raw 2D point list into the FFT engine
function loadRawPathIntoFFT(rawPoints, targetN = state.N, label = 'Custom Shape') {
  const normalized = resampleAndNormalizePath(rawPoints, DEFAULT_SAMPLES, true);
  state.decomp = computeFourierDecomposition(normalized);
  state.maxN = state.decomp.maxN;
  nSlider.max = state.maxN;
  activePresetBadge.textContent = label;
  state.timePhase = 0;
  state.tracedPoints = [];
  setHarmonicCount(targetN, true);
  syncHarmonicEditorSliders(state.selectedK);
}

// Load preset by ID
function selectPreset(presetId) {
  const item = PRESET_CATALOG.find(p => p.id === presetId) || PRESET_CATALOG[0];
  state.presetId = item.id;
  document.querySelectorAll('.preset-card').forEach(el => {
    el.classList.toggle('active', el.dataset.id === item.id);
  });
  const pts = item.generator();
  loadRawPathIntoFFT(pts, item.defaultN, item.name);
}

// Populate Preset Cards
function initPresetsUI() {
  presetGrid.innerHTML = '';
  for (const preset of PRESET_CATALOG) {
    const card = document.createElement('button');
    card.className = `preset-card ${preset.id === state.presetId ? 'active' : ''}`;
    card.dataset.id = preset.id;
    card.innerHTML = `
      <div class="preset-card-title">${preset.name}</div>
      <div class="preset-card-sub">${preset.subtitle}</div>
    `;
    card.addEventListener('click', () => {
      if (state.isDrawingMode) exitFreehandDrawingMode();
      selectPreset(preset.id);
    });
    presetGrid.appendChild(card);
  }

  // Parametric chips
  parametricPresetChips.innerHTML = '';
  for (const pp of PARAMETRIC_PRESETS) {
    const chip = document.createElement('button');
    chip.className = 'chip';
    chip.textContent = pp.name;
    chip.addEventListener('click', () => {
      paramXInput.value = pp.x;
      paramYInput.value = pp.y;
      runParametricEquations();
    });
    parametricPresetChips.appendChild(chip);
  }
}

// Draw the FFT Amplitude Spectrum Bar Chart
function drawSpectrumChart() {
  if (!state.decomp) return;
  const w = spectrumCanvas.width;
  const h = spectrumCanvas.height;
  sctx.clearRect(0, 0, w, h);

  const displayBins = 48;
  let maxAmp = 1e-5;
  for (let k = 1; k <= displayBins; k++) {
    const hm = state.decomp.harmonics[k];
    if (hm.rx > maxAmp) maxAmp = hm.rx;
    if (hm.ry > maxAmp) maxAmp = hm.ry;
  }

  const barGroupW = (w - 16) / displayBins;
  for (let k = 1; k <= displayBins; k++) {
    const hm = state.decomp.harmonics[k];
    const x0 = 8 + (k - 1) * barGroupW;
    const isActiveN = k <= state.N;
    const isSelected = k === state.selectedK;

    if (isSelected) {
      sctx.fillStyle = 'rgba(232, 168, 124, 0.22)';
      sctx.fillRect(x0 - 1, 0, barGroupW + 2, h);
    }

    // Power-law compression (gamma 0.6) so higher harmonics remain visible
    const hx = Math.pow(hm.rx / maxAmp, 0.65) * (h - 22);
    const hy = Math.pow(hm.ry / maxAmp, 0.65) * (h - 22);

    sctx.fillStyle = isActiveN ? '#f0f0f5' : 'rgba(255,255,255,0.2)';
    sctx.fillRect(x0, h - 14 - hx, Math.max(1.5, barGroupW * 0.42), hx);

    sctx.fillStyle = isActiveN ? '#e8a87c' : 'rgba(232,168,124,0.22)';
    sctx.fillRect(x0 + barGroupW * 0.45, h - 14 - hy, Math.max(1.5, barGroupW * 0.42), hy);
  }

  // Cutoff marker line if N <= displayBins
  if (state.N <= displayBins) {
    const cutX = 8 + state.N * barGroupW;
    sctx.strokeStyle = '#ff6b4a';
    sctx.lineWidth = 1.5;
    sctx.beginPath();
    sctx.moveTo(cutX, 0);
    sctx.lineTo(cutX, h - 14);
    sctx.stroke();
  }

  sctx.fillStyle = '#9e9a95';
  sctx.font = '10px monospace';
  sctx.fillText('k=1', 8, h - 3);
  sctx.fillText('k=24', w * 0.48, h - 3);
  sctx.fillText('k=48', w - 34, h - 3);
}

// Sync manual coefficient sliders with state.decomp.harmonics[k]
function syncHarmonicEditorSliders(k) {
  if (!state.decomp) return;
  const clampedK = Math.max(1, Math.min(64, k));
  state.selectedK = clampedK;
  editKSlider.value = clampedK;
  editKVal.textContent = clampedK;
  selectedHarmonicBadge.textContent = `k = ${clampedK}`;
  coeffEditKLabel.textContent = `Harmonic k = ${clampedK}`;

  const hm = state.decomp.harmonics[clampedK];
  akSlider.value = hm.ak;
  bkSlider.value = hm.bk;
  ckSlider.value = hm.ck;
  dkSlider.value = hm.dk;
  akVal.textContent = hm.ak.toFixed(3);
  bkVal.textContent = hm.bk.toFixed(3);
  ckVal.textContent = hm.ck.toFixed(3);
  dkVal.textContent = hm.dk.toFixed(3);
  drawSpectrumChart();
}

function updateSelectedHarmonicCoefficients() {
  if (!state.decomp) return;
  const k = state.selectedK;
  const hm = state.decomp.harmonics[k];
  hm.ak = parseFloat(akSlider.value);
  hm.bk = parseFloat(bkSlider.value);
  hm.ck = parseFloat(ckSlider.value);
  hm.dk = parseFloat(dkSlider.value);
  hm.rx = Math.hypot(hm.ak, hm.bk);
  hm.phix = Math.atan2(-hm.bk, hm.ak);
  hm.ry = Math.hypot(hm.ck, hm.dk);
  hm.phiy = Math.atan2(hm.ck, hm.dk);
  hm.energy = hm.ak ** 2 + hm.bk ** 2 + hm.ck ** 2 + hm.dk ** 2;

  akVal.textContent = hm.ak.toFixed(3);
  bkVal.textContent = hm.bk.toFixed(3);
  ckVal.textContent = hm.ck.toFixed(3);
  dkVal.textContent = hm.dk.toFixed(3);

  // Recompute prefix energy
  let total = 0;
  for (let i = 1; i <= state.decomp.maxN; i++) {
    total += state.decomp.harmonics[i].energy;
    state.decomp.energyPrefixSum[i] = total;
  }
  state.decomp.totalEnergy = Math.max(total, 1e-12);
  state.cachedClosedCurve = reconstructCurveForN(state.decomp, state.N, 2048);
  state.tracedPoints = [];
  drawSpectrumChart();
}

/**
 * Core Frame Render Loop:
 * Renders the Dual Orthogonal Epicycles (X on top, Y on left) or Single Complex Epicycle chain,
 * dashed projection lines, ghost reference silhouette, and glowing copper traced artwork.
 */
let lastTimestamp = performance.now();

function renderFrame(now) {
  const dt = Math.min(0.05, (now - lastTimestamp) / 1000);
  lastTimestamp = now;

  const w = window.innerWidth;
  const h = window.innerHeight;
  ctx.clearRect(0, 0, w, h);

  const layout = getStageLayout();

  // If in Freehand Drawing Mode, render the user's strokes and grid guide
  if (state.isDrawingMode) {
    renderFreehandCanvas(layout);
    requestAnimationFrame(renderFrame);
    return;
  }

  if (!state.decomp) {
    requestAnimationFrame(renderFrame);
    return;
  }

  // Advance phase angle t in [0, 2*pi]
  if (state.isPlaying) {
    // Base cycle duration ~ 14 seconds at 1.0x speed
    const angularVel = (2 * Math.PI / 14.0) * state.speed;
    const prevPhase = state.timePhase;
    state.timePhase += angularVel * dt;

    if (state.timePhase >= 2 * Math.PI) {
      state.timePhase %= (2 * Math.PI);
      // Keep the full traced curve visible or loop cleanly
      state.tracedPoints = [];
    }

    // Auto-Sweep N mode
    if (state.autoSweepN) {
      state.sweepAcc += dt * state.speed;
      if (state.sweepAcc > 0.14) {
        state.sweepAcc = 0;
        const step = state.N < 30 ? 1 : state.N < 150 ? 4 : state.N < 600 ? 16 : 48;
        const nextN = state.N >= state.maxN ? 1 : Math.min(state.maxN, state.N + step);
        setHarmonicCount(nextN, false);
      }
    }
  }

  // Update top progress bar
  topProgressFill.style.width = `${((state.timePhase / (2 * Math.PI)) * 100).toFixed(1)}%`;

  const R = layout.drawRadius;
  const drawCx = layout.drawCx;
  const drawCy = layout.drawCy;

  // 1. Render Ghost Target Reference Silhouette (dark slate-teal as in the reference image)
  if (state.ghostOpacity > 0.01) {
    const orig = state.decomp.originalPoints;
    ctx.save();
    ctx.beginPath();
    for (let i = 0; i < orig.length; i++) {
      const px = drawCx + orig[i].x * R;
      const py = drawCy + orig[i].y * R;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.strokeStyle = `rgba(110, 132, 138, ${state.ghostOpacity * 0.72})`;
    ctx.lineWidth = 1.25;
    ctx.stroke();
    ctx.restore();
  }

  // Optional complete N-harmonic closed loop preview
  if (state.showFullClosedLoop && state.cachedClosedCurve.length > 0) {
    ctx.save();
    ctx.beginPath();
    for (let i = 0; i < state.cachedClosedCurve.length; i++) {
      const p = state.cachedClosedCurve[i];
      const px = drawCx + p.x * R;
      const py = drawCy + p.y * R;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.strokeStyle = 'rgba(232, 168, 124, 0.25)';
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.restore();
  }

  // 2. Evaluate Epicycles at current t = state.timePhase
  const t = state.timePhase;
  let penX = drawCx;
  let penY = drawCy;

  if (state.mode === 'orthogonal') {
    // Prepare X and Y harmonic lists up to state.N
    const activeHarmonics = [];
    for (let k = 1; k <= state.N; k++) {
      activeHarmonics.push(state.decomp.harmonics[k]);
    }

    const xList = state.sortByRadius
      ? activeHarmonics.slice().sort((a, b) => b.rx - a.rx)
      : activeHarmonics;
    const yList = state.sortByRadius
      ? activeHarmonics.slice().sort((a, b) => b.ry - a.ry)
      : activeHarmonics;

    // --- TOP X-EPICYCLE CHAIN ---
    // Centered at (xChainCx + a0*R, xChainCy) so its horizontal tip equals drawCx + x_N(t)*R
    let curXx = layout.xChainCx + state.decomp.a0 * R;
    let curXy = layout.xChainCy;

    ctx.save();
    for (let i = 0; i < xList.length; i++) {
      const h = xList[i];
      const rad = h.rx * R;
      if (rad < 0.15) {
        const ang = h.k * t + h.phix;
        curXx += rad * Math.cos(ang);
        curXy += rad * Math.sin(ang);
        continue;
      }

      const ang = h.k * t + h.phix;
      const nextXx = curXx + rad * Math.cos(ang);
      const nextXy = curXy + rad * Math.sin(ang);

      // Draw circle (limit circle stroke calls to top 180 visible circles for 60fps performance)
      if (i < 180 && rad > 0.45) {
        ctx.beginPath();
        ctx.arc(curXx, curXy, rad, 0, 2 * Math.PI);
        const alpha = (i === 0 ? 0.85 : Math.max(0.18, 0.62 - i * 0.004)) * state.epicycleOpacity;
        ctx.strokeStyle = `rgba(235, 238, 242, ${alpha})`;
        ctx.lineWidth = i < 3 ? 1.4 : 0.85;
        ctx.stroke();
      }

      // Draw radius vector arm
      if (i < 120) {
        ctx.beginPath();
        ctx.moveTo(curXx, curXy);
        ctx.lineTo(nextXx, nextXy);
        ctx.strokeStyle = `rgba(255, 255, 255, ${0.75 * state.epicycleOpacity})`;
        ctx.lineWidth = i < 2 ? 1.5 : 0.9;
        ctx.stroke();
      }

      curXx = nextXx;
      curXy = nextXy;
    }
    ctx.restore();

    // --- LEFT Y-EPICYCLE CHAIN ---
    // Centered at (yChainCx, yChainCy + c0*R) so its vertical tip equals drawCy + y_N(t)*R
    let curYx = layout.yChainCx;
    let curYy = layout.yChainCy + state.decomp.c0 * R;

    ctx.save();
    for (let i = 0; i < yList.length; i++) {
      const h = yList[i];
      const rad = h.ry * R;
      if (rad < 0.15) {
        const ang = h.k * t + h.phiy;
        curYx += rad * Math.cos(ang);
        curYy += rad * Math.sin(ang);
        continue;
      }

      const ang = h.k * t + h.phiy;
      const nextYx = curYx + rad * Math.cos(ang);
      const nextYy = curYy + rad * Math.sin(ang);

      // Warm gold-cream tint on left Y-epicycles matching reference screenshot!
      if (i < 180 && rad > 0.45) {
        ctx.beginPath();
        ctx.arc(curYx, curYy, rad, 0, 2 * Math.PI);
        const alpha = (i === 0 ? 0.9 : Math.max(0.18, 0.65 - i * 0.004)) * state.epicycleOpacity;
        ctx.strokeStyle = `rgba(245, 224, 158, ${alpha})`;
        ctx.lineWidth = i < 3 ? 1.45 : 0.85;
        ctx.stroke();
      }

      if (i < 120) {
        ctx.beginPath();
        ctx.moveTo(curYx, curYy);
        ctx.lineTo(nextYx, nextYy);
        ctx.strokeStyle = `rgba(248, 232, 178, ${0.75 * state.epicycleOpacity})`;
        ctx.lineWidth = i < 2 ? 1.5 : 0.9;
        ctx.stroke();
      }

      curYx = nextYx;
      curYy = nextYy;
    }
    ctx.restore();

    penX = curXx;
    penY = curYy;

    // --- DASHED ORTHOGONAL PROJECTION LINES ---
    ctx.save();
    ctx.setLineDash([9, 9]);
    ctx.lineWidth = 1.25;
    ctx.strokeStyle = 'rgba(235, 238, 245, 0.68)';

    // Vertical projection line from Top X-epicycle tip down to (penX, penY)
    ctx.beginPath();
    ctx.moveTo(curXx, curXy);
    ctx.lineTo(penX, penY);
    ctx.stroke();

    // Horizontal projection line from Left Y-epicycle tip right to (penX, penY)
    ctx.beginPath();
    ctx.moveTo(curYx, curYy);
    ctx.lineTo(penX, penY);
    ctx.stroke();
    ctx.restore();
  } else {
    // --- SINGLE COMPLEX 2D EPICYCLE CHAIN ---
    let cx = drawCx + state.decomp.a0 * R;
    let cy = drawCy + state.decomp.c0 * R;
    const maxTerms = Math.min(state.N * 2, state.decomp.complexEpicycles.length);

    ctx.save();
    for (let i = 0; i < maxTerms; i++) {
      const ep = state.decomp.complexEpicycles[i];
      if (Math.abs(ep.freq) > state.N) continue;
      const rad = ep.amp * R;
      const ang = ep.freq * t + ep.phase;
      const nx = cx + rad * Math.cos(ang);
      const ny = cy + rad * Math.sin(ang);

      if (i < 180 && rad > 0.45) {
        ctx.beginPath();
        ctx.arc(cx, cy, rad, 0, 2 * Math.PI);
        const alpha = (i === 0 ? 0.85 : Math.max(0.15, 0.58 - i * 0.003)) * state.epicycleOpacity;
        ctx.strokeStyle = `rgba(244, 184, 134, ${alpha})`;
        ctx.lineWidth = i < 3 ? 1.4 : 0.85;
        ctx.stroke();
      }

      if (i < 120 && rad > 0.25) {
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(nx, ny);
        ctx.strokeStyle = `rgba(255, 235, 210, ${0.75 * state.epicycleOpacity})`;
        ctx.lineWidth = 1.0;
        ctx.stroke();
      }

      cx = nx;
      cy = ny;
    }
    ctx.restore();
    penX = cx;
    penY = cy;
  }

  // Record current normalized traced point
  if (state.isPlaying) {
    const normX = (penX - drawCx) / R;
    const normY = (penY - drawCy) / R;
    const last = state.tracedPoints[state.tracedPoints.length - 1];
    if (!last || Math.hypot(normX - last.x, normY - last.y) > 0.0008) {
      state.tracedPoints.push({ x: normX, y: normY });
    }
  }

  // 3. Render Traced Glowing Copper Artwork (matching the warm copper-gold in the screenshot)
  if (state.tracedPoints.length > 1) {
    ctx.save();
    ctx.beginPath();
    for (let i = 0; i < state.tracedPoints.length; i++) {
      const pt = state.tracedPoints[i];
      const px = drawCx + pt.x * R;
      const py = drawCy + pt.y * R;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = '#f0b284';
    ctx.lineWidth = 1.85;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.shadowColor = 'rgba(244, 178, 132, 0.55)';
    ctx.shadowBlur = 6;
    ctx.stroke();
    ctx.restore();
  }

  // 4. Pen Tip Intersection Glow Dot
  ctx.save();
  ctx.beginPath();
  ctx.arc(penX, penY, 3.6, 0, 2 * Math.PI);
  ctx.fillStyle = '#ffffff';
  ctx.shadowColor = '#ffd1ad';
  ctx.shadowBlur = 12;
  ctx.fill();
  ctx.restore();

  requestAnimationFrame(renderFrame);
}

/**
 * Renders the Freehand Sketch Canvas when the user is drawing custom shapes
 */
function renderFreehandCanvas(layout) {
  const cx = layout.usableW * 0.5;
  const cy = layout.h * 0.5;
  const rad = Math.min(layout.usableW, layout.h) * 0.36;

  ctx.save();
  ctx.strokeStyle = 'rgba(232, 168, 124, 0.25)';
  ctx.setLineDash([6, 6]);
  ctx.strokeRect(cx - rad, cy - rad, rad * 2, rad * 2);
  ctx.restore();

  // Draw completed strokes
  ctx.save();
  ctx.strokeStyle = '#f0b284';
  ctx.lineWidth = 2.5;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  for (const stroke of state.freehandStrokes) {
    if (stroke.length < 2) continue;
    ctx.beginPath();
    ctx.moveTo(stroke[0].x, stroke[0].y);
    for (let i = 1; i < stroke.length; i++) {
      ctx.lineTo(stroke[i].x, stroke[i].y);
    }
    ctx.stroke();
  }

  // Draw active stroke
  if (state.currentStroke.length > 1) {
    ctx.strokeStyle = '#ffffff';
    ctx.beginPath();
    ctx.moveTo(state.currentStroke[0].x, state.currentStroke[0].y);
    for (let i = 1; i < state.currentStroke.length; i++) {
      ctx.lineTo(state.currentStroke[i].x, state.currentStroke[i].y);
    }
    ctx.stroke();
  }
  ctx.restore();
}

// --- EVENT LISTENERS ---

// Tabs
document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(btn.dataset.tab).classList.add('active');
    if (btn.dataset.tab === 'tabSpectrum') {
      drawSpectrumChart();
    }
  });
});

// Drawer Collapse Toggle
drawerToggleBtn.addEventListener('click', () => {
  const collapsed = document.body.classList.toggle('drawer-collapsed');
  drawerToggleLabel.textContent = collapsed ? 'Show Studio Panel' : 'Hide Panel';
});

// Harmonics Slider & Quick Chips
nSlider.addEventListener('input', () => {
  state.autoSweepN = false;
  autoSweepBtn.classList.remove('active-toggle');
  setHarmonicCount(Number(nSlider.value), false);
});

quickNChips.querySelectorAll('.chip').forEach(chip => {
  chip.addEventListener('click', () => {
    state.autoSweepN = false;
    autoSweepBtn.classList.remove('active-toggle');
    setHarmonicCount(Number(chip.dataset.n), true);
  });
});

autoSweepBtn.addEventListener('click', () => {
  state.autoSweepN = !state.autoSweepN;
  autoSweepBtn.classList.toggle('active-toggle', state.autoSweepN);
  if (state.autoSweepN && state.N >= state.maxN) {
    setHarmonicCount(1, true);
  }
});

// Playback Controls
playPauseBtn.addEventListener('click', () => {
  state.isPlaying = !state.isPlaying;
  playPauseBtn.textContent = state.isPlaying ? 'Pause' : 'Play';
});

restartCycleBtn.addEventListener('click', () => {
  state.timePhase = 0;
  state.tracedPoints = [];
  state.isPlaying = true;
  playPauseBtn.textContent = 'Pause';
});

modeOrthogonalBtn.addEventListener('click', () => {
  state.mode = 'orthogonal';
  modeOrthogonalBtn.classList.add('active-toggle');
  modeComplexBtn.classList.remove('active-toggle');
});

modeComplexBtn.addEventListener('click', () => {
  state.mode = 'complex';
  modeComplexBtn.classList.add('active-toggle');
  modeOrthogonalBtn.classList.remove('active-toggle');
});

speedSlider.addEventListener('input', () => {
  state.speed = parseFloat(speedSlider.value);
  speedReadout.textContent = `${state.speed.toFixed(2)}x`;
});

ghostOpacitySlider.addEventListener('input', () => {
  const val = Number(ghostOpacitySlider.value);
  state.ghostOpacity = val / 100;
  ghostOpacityReadout.textContent = `${val}%`;
});

epicycleOpacitySlider.addEventListener('input', () => {
  const val = Number(epicycleOpacitySlider.value);
  state.epicycleOpacity = val / 100;
  epicycleOpacityReadout.textContent = `${val}%`;
});

sortByRadiusChk.addEventListener('change', () => {
  state.sortByRadius = sortByRadiusChk.checked;
});

showFullClosedChk.addEventListener('change', () => {
  state.showFullClosedLoop = showFullClosedChk.checked;
});

// --- FREEHAND DRAWING HANDLERS ---
function enterFreehandDrawingMode() {
  state.isDrawingMode = true;
  state.freehandStrokes = [];
  state.currentStroke = [];
  drawModeBanner.classList.remove('hidden');
}

function exitFreehandDrawingMode() {
  state.isDrawingMode = false;
  state.isPointerDown = false;
  drawModeBanner.classList.add('hidden');
}

startFreehandBtn.addEventListener('click', enterFreehandDrawingMode);

clearDrawBtn.addEventListener('click', () => {
  state.freehandStrokes = [];
  state.currentStroke = [];
});

cancelDrawBtn.addEventListener('click', exitFreehandDrawingMode);

finishDrawBtn.addEventListener('click', () => {
  const stitched = stitchStrokesIntoContinuousPath(state.freehandStrokes);
  exitFreehandDrawingMode();
  if (stitched.length >= 3) {
    document.querySelectorAll('.preset-card').forEach(el => el.classList.remove('active'));
    loadRawPathIntoFFT(stitched, Math.min(512, state.N), 'Freehand Sketch');
    manualStatusMsg.textContent = `Computed 4096-point FFT from ${state.freehandStrokes.length} stroke(s).`;
  } else {
    manualStatusMsg.textContent = 'Draw at least one stroke before computing FFT.';
  }
});

stageCanvas.addEventListener('pointerdown', e => {
  if (!state.isDrawingMode) return;
  state.isPointerDown = true;
  state.currentStroke = [{ x: e.clientX, y: e.clientY }];
});

stageCanvas.addEventListener('pointermove', e => {
  if (!state.isDrawingMode || !state.isPointerDown) return;
  const last = state.currentStroke[state.currentStroke.length - 1];
  if (!last || Math.hypot(e.clientX - last.x, e.clientY - last.y) > 2.5) {
    state.currentStroke.push({ x: e.clientX, y: e.clientY });
  }
});

window.addEventListener('pointerup', () => {
  if (!state.isDrawingMode || !state.isPointerDown) return;
  state.isPointerDown = false;
  if (state.currentStroke.length > 1) {
    state.freehandStrokes.push(state.currentStroke);
  }
  state.currentStroke = [];
});

// --- PARAMETRIC EQUATIONS HANDLER ---
function runParametricEquations() {
  try {
    const pts = evaluateParametricEquations(paramXInput.value, paramYInput.value, DEFAULT_SAMPLES);
    document.querySelectorAll('.preset-card').forEach(el => el.classList.remove('active'));
    loadRawPathIntoFFT(pts, 128, 'Parametric Curve');
    manualStatusMsg.textContent = 'Synthesized 4096-point parametric curve.';
  } catch (err) {
    manualStatusMsg.textContent = `Equation error: ${err.message}`;
  }
}

applyParametricBtn.addEventListener('click', runParametricEquations);

// --- IMAGE / SVG VECTORIZER HANDLERS ---
imageUploadInput.addEventListener('change', e => {
  const file = e.target.files && e.target.files[0];
  if (!file) return;

  if (file.name.toLowerCase().endsWith('.svg')) {
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const pts = sampleSvgPathString(String(reader.result));
        document.querySelectorAll('.preset-card').forEach(el => el.classList.remove('active'));
        loadRawPathIntoFFT(pts, 1024, file.name);
        manualStatusMsg.textContent = `Extracted SVG contour from ${file.name}.`;
      } catch (err) {
        manualStatusMsg.textContent = `SVG Error: ${err.message}`;
      }
    };
    reader.readAsText(file);
    return;
  }

  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    try {
      const pts = vectorizeImageToPath(img);
      document.querySelectorAll('.preset-card').forEach(el => el.classList.remove('active'));
      loadRawPathIntoFFT(pts, 1536, file.name);
      manualStatusMsg.textContent = `Extracted ${pts.length} contour nodes from ${file.name}.`;
    } catch (err) {
      manualStatusMsg.textContent = `Image error: ${err.message}`;
    } finally {
      URL.revokeObjectURL(url);
    }
  };
  img.src = url;
});

applySvgPathBtn.addEventListener('click', () => {
  const raw = svgPathTextarea.value.trim();
  if (!raw) {
    manualStatusMsg.textContent = 'Please paste an SVG path or <svg> snippet first.';
    return;
  }
  try {
    const pts = sampleSvgPathString(raw);
    document.querySelectorAll('.preset-card').forEach(el => el.classList.remove('active'));
    loadRawPathIntoFFT(pts, 1024, 'Custom SVG Path');
    manualStatusMsg.textContent = `Converted SVG path into 4096 FFT samples.`;
  } catch (err) {
    manualStatusMsg.textContent = `SVG Parse Error: ${err.message}`;
  }
});

// --- SPECTRUM & MANUAL HARMONIC SYNTHESIZER HANDLERS ---
spectrumCanvas.addEventListener('click', e => {
  const rect = spectrumCanvas.getBoundingClientRect();
  const relX = ((e.clientX - rect.left) / rect.width) * spectrumCanvas.width;
  const displayBins = 48;
  const barGroupW = (spectrumCanvas.width - 16) / displayBins;
  const k = Math.max(1, Math.min(displayBins, Math.floor((relX - 8) / barGroupW) + 1));
  syncHarmonicEditorSliders(k);
});

editKSlider.addEventListener('input', () => {
  syncHarmonicEditorSliders(Number(editKSlider.value));
});

[akSlider, bkSlider, ckSlider, dkSlider].forEach(slider => {
  slider.addEventListener('input', updateSelectedHarmonicCoefficients);
});

zeroAllButFirstBtn.addEventListener('click', () => {
  if (!state.decomp) return;
  for (let k = 1; k <= state.decomp.maxN; k++) {
    const hm = state.decomp.harmonics[k];
    if (k === 1) {
      hm.ak = 0.85;
      hm.bk = 0.0;
      hm.ck = 0.0;
      hm.dk = 0.85;
    } else {
      hm.ak = 0;
      hm.bk = 0;
      hm.ck = 0;
      hm.dk = 0;
    }
    hm.rx = Math.hypot(hm.ak, hm.bk);
    hm.phix = Math.atan2(-hm.bk, hm.ak);
    hm.ry = Math.hypot(hm.ck, hm.dk);
    hm.phiy = Math.atan2(hm.ck, hm.dk);
    hm.energy = hm.ak ** 2 + hm.bk ** 2 + hm.ck ** 2 + hm.dk ** 2;
  }
  state.decomp.a0 = 0;
  state.decomp.c0 = 0;
  syncHarmonicEditorSliders(1);
  updateSelectedHarmonicCoefficients();
  setHarmonicCount(16, true);
});

// Initialize default Ornate Dragonfly preset (N = 1536, matching the screenshot!)
initPresetsUI();
selectPreset('dragonfly');
requestAnimationFrame(renderFrame);
