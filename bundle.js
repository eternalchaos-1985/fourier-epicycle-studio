(function() {
"use strict";

// === fft.js ===
/**
 * Fast Fourier Transform (Cooley-Tukey Radix-2) & Real Trigonometric / Complex Epicycle Engine
 * Supports:
 *   x_N(t) = a_0 + \sum_{k=1}^{N} (a_k \cos(kt) + b_k \sin(kt))
 *   y_N(t) = c_0 + \sum_{k=1}^{N} (c_k \cos(kt) + d_k \sin(kt))
 * as well as Complex 2D Epicycles z_N(t) = \sum c_k e^{i k t}.
 */

const DEFAULT_SAMPLES = 4096; // Power of 2 allowing up to N = 2048 harmonics

/**
 * In-place Radix-2 Cooley-Tukey FFT.
 * @param {Float64Array} re - Real part of length M (power of 2)
 * @param {Float64Array} im - Imaginary part of length M (power of 2)
 * @param {boolean} inverse - If true, computes IFFT
 */
function radix2FFT(re, im, inverse = false) {
  const n = re.length;
  if ((n & (n - 1)) !== 0) {
    throw new Error(`FFT length must be a power of 2, received ${n}`);
  }

  // Bit-reversal permutation
  let j = 0;
  for (let i = 0; i < n; i++) {
    if (i < j) {
      let tmp = re[i]; re[i] = re[j]; re[j] = tmp;
      tmp = im[i]; im[i] = im[j]; im[j] = tmp;
    }
    let m = n >> 1;
    while (m >= 1 && j >= m) {
      j -= m;
      m >>= 1;
    }
    j += m;
  }

  // Butterfly updates
  const sign = inverse ? 1 : -1;
  for (let len = 2; len <= n; len <<= 1) {
    const halfLen = len >> 1;
    const angle = (sign * 2 * Math.PI) / len;
    const wLenRe = Math.cos(angle);
    const wLenIm = Math.sin(angle);

    for (let i = 0; i < n; i += len) {
      let wRe = 1.0;
      let wIm = 0.0;
      for (let k = 0; k < halfLen; k++) {
        const uIdx = i + k;
        const vIdx = i + k + halfLen;
        const vRe = re[vIdx] * wRe - im[vIdx] * wIm;
        const vIm = re[vIdx] * wIm + im[vIdx] * wRe;

        re[vIdx] = re[uIdx] - vRe;
        im[vIdx] = im[uIdx] - vIm;
        re[uIdx] += vRe;
        im[uIdx] += vIm;

        const nextWRe = wRe * wLenRe - wIm * wLenIm;
        wIm = wRe * wLenIm + wIm * wLenRe;
        wRe = nextWRe;
      }
    }
  }

  if (inverse) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

/**
 * Uniformly resamples an array of 2D points [{x, y}, ...] to M equidistant points along arc length.
 * Centers and normalizes points into [-1, 1] bounding square.
 */
function resampleAndNormalizePath(rawPoints, M = DEFAULT_SAMPLES, closeLoop = true) {
  if (!rawPoints || rawPoints.length < 2) {
    return Array.from({ length: M }, (_, i) => {
      const t = (2 * Math.PI * i) / M;
      return { x: Math.cos(t), y: Math.sin(t) };
    });
  }

  // Filter consecutive duplicates
  const pts = [rawPoints[0]];
  for (let i = 1; i < rawPoints.length; i++) {
    const dx = rawPoints[i].x - pts[pts.length - 1].x;
    const dy = rawPoints[i].y - pts[pts.length - 1].y;
    if (dx * dx + dy * dy > 1e-12) {
      pts.push({ x: rawPoints[i].x, y: rawPoints[i].y });
    }
  }
  if (closeLoop && pts.length > 2) {
    const first = pts[0];
    const last = pts[pts.length - 1];
    if (Math.hypot(first.x - last.x, first.y - last.y) > 1e-7) {
      pts.push({ x: first.x, y: first.y });
    }
  }
  if (pts.length < 2) {
    pts.push({ x: pts[0].x + 1, y: pts[0].y });
  }

  // Cumulative arc length
  const cumLen = new Float64Array(pts.length);
  cumLen[0] = 0;
  for (let i = 1; i < pts.length; i++) {
    const dx = pts[i].x - pts[i - 1].x;
    const dy = pts[i].y - pts[i - 1].y;
    cumLen[i] = cumLen[i - 1] + Math.hypot(dx, dy);
  }
  const totalLen = cumLen[pts.length - 1] || 1;

  const sampled = new Array(M);
  let segIdx = 0;
  for (let i = 0; i < M; i++) {
    const target = (i / M) * totalLen;
    while (segIdx < pts.length - 2 && cumLen[segIdx + 1] < target) {
      segIdx++;
    }
    const segStart = cumLen[segIdx];
    const segEnd = cumLen[segIdx + 1];
    const segLen = segEnd - segStart;
    const alpha = segLen > 1e-12 ? (target - segStart) / segLen : 0;
    sampled[i] = {
      x: pts[segIdx].x + alpha * (pts[segIdx + 1].x - pts[segIdx].x),
      y: pts[segIdx].y + alpha * (pts[segIdx + 1].y - pts[segIdx].y)
    };
  }

  // Normalize to [-1, 1] while preserving aspect ratio
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < M; i++) {
    const p = sampled[i];
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const cx = 0.5 * (minX + maxX);
  const cy = 0.5 * (minY + maxY);
  const span = Math.max(maxX - minX, maxY - minY, 1e-6) * 0.5;

  for (let i = 0; i < M; i++) {
    sampled[i].x = (sampled[i].x - cx) / span;
    sampled[i].y = (sampled[i].y - cy) / span;
  }

  return sampled;
}

/**
 * Computes complete Fourier decomposition for a 2D closed path of length M (power of 2).
 * Returns:
 * - maxHarmonics (M / 2)
 * - a0, c0 (DC offsets)
 * - harmonics: array of { k, ak, bk, ck, dk, rx, phix, ry, phiy, energy } for k = 1..M/2
 * - xEpicyclesSorted, yEpicyclesSorted
 * - complexEpicycles: sorted array of complex rotating vectors for 1-chain mode
 * - energyPrefixSum: Float64Array for instant O(1) L2 approximation error at any N
 * - totalEnergy: total AC Parseval energy
 */
function computeFourierDecomposition(points) {
  const M = points.length;
  const maxN = M >> 1;

  // 1. FFT on X(t)
  const xRe = new Float64Array(M);
  const xIm = new Float64Array(M);
  // 2. FFT on Y(t)
  const yRe = new Float64Array(M);
  const yIm = new Float64Array(M);
  // 3. FFT on Z(t) = X(t) + i Y(t)
  const zRe = new Float64Array(M);
  const zIm = new Float64Array(M);

  for (let n = 0; n < M; n++) {
    xRe[n] = points[n].x;
    yRe[n] = points[n].y;
    zRe[n] = points[n].x;
    zIm[n] = points[n].y;
  }

  radix2FFT(xRe, xIm, false);
  radix2FFT(yRe, yIm, false);
  radix2FFT(zRe, zIm, false);

  const a0 = xRe[0] / M;
  const c0 = yRe[0] / M;

  const harmonics = new Array(maxN + 1);
  const energyPrefixSum = new Float64Array(maxN + 1);
  let totalEnergy = 0;

  for (let k = 1; k <= maxN; k++) {
    const scale = k === maxN ? 1 / M : 2 / M;
    const ak = xRe[k] * scale;
    const bk = -xIm[k] * scale;
    const ck = yRe[k] * scale;
    const dk = -yIm[k] * scale;

    // X epicycle contributes horizontally: rx * cos(k*t + phix) = ak * cos(kt) + bk * sin(kt)
    const rx = Math.hypot(ak, bk);
    const phix = Math.atan2(-bk, ak);

    // Y epicycle contributes vertically: ry * sin(k*t + phiy) = ck * cos(kt) + dk * sin(kt)
    const ry = Math.hypot(ck, dk);
    const phiy = Math.atan2(ck, dk);

    const energy = ak * ak + bk * bk + ck * ck + dk * dk;
    totalEnergy += energy;
    energyPrefixSum[k] = totalEnergy;

    harmonics[k] = {
      k,
      ak,
      bk,
      ck,
      dk,
      rx,
      phix,
      ry,
      phiy,
      energy
    };
  }

  // Complex epicycles for single-chain mode (excluding DC term at index 0 which we handle separately)
  const complexEpicycles = [];
  for (let m = 1; m < M; m++) {
    const freq = m <= maxN ? m : m - M;
    const re = zRe[m] / M;
    const im = zIm[m] / M;
    const amp = Math.hypot(re, im);
    const phase = Math.atan2(im, re);
    complexEpicycles.push({ freq, re, im, amp, phase });
  }
  complexEpicycles.sort((a, b) => b.amp - a.amp);

  return {
    M,
    maxN,
    a0,
    c0,
    harmonics,
    complexEpicycles,
    energyPrefixSum,
    totalEnergy: Math.max(totalEnergy, 1e-12),
    originalPoints: points
  };
}

/**
 * Returns the exact L2 relative approximation error percentage for N harmonics:
 *   error(N) = sqrt(1 - sum_{k=1}^N E_k / E_total) * 100
 */
function getApproximationErrorPercent(decomp, N) {
  const clampedN = Math.max(0, Math.min(N, decomp.maxN));
  if (clampedN === 0) return 100.0;
  const captured = decomp.energyPrefixSum[clampedN];
  const residualRatio = Math.max(0, 1 - captured / decomp.totalEnergy);
  return Math.sqrt(residualRatio) * 100;
}

/**
 * Reconstructs the entire closed curve of length numSteps for a given N using fast trigonometric evaluation
 * or IFFT when numSteps == decomp.M.
 */
function reconstructCurveForN(decomp, N, numSteps = 2048) {
  const clampedN = Math.max(1, Math.min(N, decomp.maxN));

  // Fast IFFT reconstruction when numSteps is a power of 2 <= decomp.M
  const M = numSteps;
  const xRe = new Float64Array(M);
  const xIm = new Float64Array(M);
  const yRe = new Float64Array(M);
  const yIm = new Float64Array(M);

  xRe[0] = decomp.a0 * M;
  yRe[0] = decomp.c0 * M;

  const limit = Math.min(clampedN, (M >> 1) - 1);
  for (let k = 1; k <= limit; k++) {
    const h = decomp.harmonics[k];
    // Recall ak = 2/M * Re(X[k]), bk = -2/M * Im(X[k])
    // And since X is real-valued, X[M - k] = conj(X[k])
    const halfM = 0.5 * M;
    xRe[k] = h.ak * halfM;
    xIm[k] = -h.bk * halfM;
    xRe[M - k] = h.ak * halfM;
    xIm[M - k] = h.bk * halfM;

    yRe[k] = h.ck * halfM;
    yIm[k] = -h.dk * halfM;
    yRe[M - k] = h.ck * halfM;
    yIm[M - k] = h.dk * halfM;
  }

  radix2FFT(xRe, xIm, true);
  radix2FFT(yRe, yIm, true);

  const curve = new Array(M);
  for (let i = 0; i < M; i++) {
    curve[i] = { x: xRe[i], y: yRe[i] };
  }
  return curve;
}


// === presets.js ===
/**
 * Preset Templates for Fourier Epicycle Studio
 * Every preset returns a single continuous closed 2D path [{x, y}, ...]
 * For intricate multi-loop/lattice illustrations (like the Ornate Dragonfly in the reference image),
 * we build an undirected graph of geometric segments and traverse it via an Eulerian / DFS walk
 * (retracing tree bridges cleanly) so the Fourier series draws the entire intricate structure
 * with zero stray crossover lines!
 */

/**
 * Converts a collection of connected polyline segments into a single continuous closed tour
 * by snapping nearby vertices onto a spatial grid and performing a depth-first Eulerian-style
 * double-tree traversal (plus shortcutting degree-2 chains).
 */
function buildContinuousGraphTour(polylines, snapEps = 0.008) {
  const vertices = [];
  const adj = new Map();
  const cellMap = new Map();

  function getVertexId(x, y) {
    const gx = Math.round(x / snapEps);
    const gy = Math.round(y / snapEps);
    // Check 3x3 neighborhood
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        const key = `${gx + dx},${gy + dy}`;
        const list = cellMap.get(key);
        if (list) {
          for (const id of list) {
            const v = vertices[id];
            if (Math.hypot(v.x - x, v.y - y) <= snapEps) {
              return id;
            }
          }
        }
      }
    }
    const id = vertices.length;
    vertices.push({ x, y });
    adj.set(id, []);
    const key = `${gx},${gy}`;
    if (!cellMap.has(key)) cellMap.set(key, []);
    cellMap.get(key).push(id);
    return id;
  }

  let edgeCount = 0;
  const edgeUsed = [];

  function addEdge(u, v) {
    if (u === v) return;
    const eid = edgeCount++;
    edgeUsed.push(false);
    adj.get(u).push({ to: v, eid });
    adj.get(v).push({ to: u, eid });
  }

  for (const poly of polylines) {
    for (let i = 0; i < poly.length - 1; i++) {
      const p1 = poly[i];
      const p2 = poly[i + 1];
      const dist = Math.hypot(p2.x - p1.x, p2.y - p1.y);
      // Subdivide long segments so snapping at intersections works cleanly
      const steps = Math.max(1, Math.ceil(dist / (snapEps * 1.8)));
      let prevId = getVertexId(p1.x, p1.y);
      for (let s = 1; s <= steps; s++) {
        const t = s / steps;
        const curId = getVertexId(p1.x + t * (p2.x - p1.x), p1.y + t * (p2.y - p1.y));
        if (curId !== prevId) {
          addEdge(prevId, curId);
          prevId = curId;
        }
      }
    }
  }

  if (vertices.length === 0) return [{ x: 0, y: 0 }];

  // Ensure graph connectivity by linking disconnected components at their closest vertices
  const comp = new Int32Array(vertices.length).fill(-1);
  let numComps = 0;
  for (let i = 0; i < vertices.length; i++) {
    if (comp[i] !== -1) continue;
    const cid = numComps++;
    const queue = [i];
    comp[i] = cid;
    while (queue.length > 0) {
      const u = queue.pop();
      for (const e of adj.get(u)) {
        if (comp[e.to] === -1) {
          comp[e.to] = cid;
          queue.push(e.to);
        }
      }
    }
  }

  while (numComps > 1) {
    // Find closest pair between component 0 and any other component
    let bestD = Infinity, bestU = -1, bestV = -1, bestOtherComp = -1;
    for (let i = 0; i < vertices.length; i++) {
      if (comp[i] !== 0) continue;
      const vi = vertices[i];
      for (let j = 0; j < vertices.length; j++) {
        if (comp[j] === 0) continue;
        const vj = vertices[j];
        const d = (vi.x - vj.x) ** 2 + (vi.y - vj.y) ** 2;
        if (d < bestD) {
          bestD = d;
          bestU = i;
          bestV = j;
          bestOtherComp = comp[j];
        }
      }
    }
    if (bestU !== -1 && bestV !== -1) {
      addEdge(bestU, bestV);
      for (let i = 0; i < vertices.length; i++) {
        if (comp[i] === bestOtherComp) comp[i] = 0;
      }
      numComps--;
    } else {
      break;
    }
  }

  // Sort adjacency lists by angle so traversal flows smoothly
  for (let u = 0; u < vertices.length; u++) {
    const vu = vertices[u];
    adj.get(u).sort((a, b) => {
      const angA = Math.atan2(vertices[a.to].y - vu.y, vertices[a.to].x - vu.x);
      const angB = Math.atan2(vertices[b.to].y - vu.y, vertices[b.to].x - vu.x);
      return angA - angB;
    });
  }

  // Iterative Eulerian + tree-retracing walk covering every edge
  const tour = [];
  const stack = [0];
  const ptr = new Int32Array(vertices.length);

  while (stack.length > 0) {
    const u = stack[stack.length - 1];
    const neighbors = adj.get(u);
    let advanced = false;
    while (ptr[u] < neighbors.length) {
      const edge = neighbors[ptr[u]++];
      if (!edgeUsed[edge.eid]) {
        edgeUsed[edge.eid] = true;
        stack.push(edge.to);
        advanced = true;
        break;
      }
    }
    if (!advanced) {
      tour.push(vertices[stack.pop()]);
    }
  }

  return tour;
}

/**
 * PRESET 1: Ornate Dragonfly (Philosophy of Physics style)
 * Matches the intricate veined dragonfly from the reference screenshot!
 */
function generateDragonflyPreset() {
  const polylines = [];

  // Helper to add a mirrored polyline (both left and right sides)
  function addSymmetricPoly(pts) {
    polylines.push(pts);
    polylines.push(pts.map(p => ({ x: -p.x, y: p.y })));
  }

  // 1. Head & Compound Eyes
  const headLoop = [];
  for (let i = 0; i <= 32; i++) {
    const a = (2 * Math.PI * i) / 32;
    headLoop.push({
      x: 0.075 * Math.cos(a),
      y: -0.58 + 0.048 * Math.sin(a)
    });
  }
  polylines.push(headLoop);

  // Compound Eyes (left & right)
  for (const side of [-1, 1]) {
    const eye = [];
    for (let i = 0; i <= 24; i++) {
      const a = (2 * Math.PI * i) / 24;
      eye.push({
        x: side * (0.042 + 0.036 * Math.cos(a)),
        y: -0.595 + 0.032 * Math.sin(a)
      });
    }
    polylines.push(eye);
  }

  // Antennae & Forelegs / Midlegs / Hindlegs (matching reference image silhouette)
  addSymmetricPoly([
    { x: 0.02, y: -0.62 },
    { x: 0.04, y: -0.66 },
    { x: 0.025, y: -0.68 }
  ]);
  // Front legs reaching up
  addSymmetricPoly([
    { x: 0.05, y: -0.55 },
    { x: 0.10, y: -0.63 },
    { x: 0.095, y: -0.69 }
  ]);
  // Middle legs reaching up-outward
  addSymmetricPoly([
    { x: 0.06, y: -0.50 },
    { x: 0.16, y: -0.57 },
    { x: 0.175, y: -0.65 }
  ]);
  // Hind legs reaching down along abdomen
  addSymmetricPoly([
    { x: 0.055, y: -0.30 },
    { x: 0.11, y: -0.17 },
    { x: 0.145, y: -0.06 }
  ]);

  // 2. Thorax outline & internal sculpting
  const thorax = [];
  for (let i = 0; i <= 40; i++) {
    const a = (2 * Math.PI * i) / 40;
    thorax.push({
      x: 0.072 * Math.cos(a) * (1 - 0.15 * Math.sin(a)),
      y: -0.43 + 0.13 * Math.sin(a)
    });
  }
  polylines.push(thorax);
  // Thorax internal chevrons
  for (let y = -0.52; y <= -0.34; y += 0.045) {
    polylines.push([
      { x: -0.06, y },
      { x: 0, y: y - 0.025 },
      { x: 0.06, y }
    ]);
  }

  // 3. Long Segmented Abdomen with internal lattice cross-bracing
  const abdTopY = -0.30;
  const abdBotY = 0.88;
  const numSegs = 22;
  const leftRail = [];
  const rightRail = [];
  const centerLine = [];

  for (let i = 0; i <= numSegs; i++) {
    const u = i / numSegs;
    const y = abdTopY + u * (abdBotY - abdTopY);
    // Taper smoothly toward tip
    const w = 0.042 * (1 - 0.35 * Math.sin(u * Math.PI)) * (1 - 0.65 * Math.pow(u, 3));
    leftRail.push({ x: -w, y });
    rightRail.push({ x: w, y });
    centerLine.push({ x: 0, y });

    // Segment ring
    polylines.push([{ x: -w, y }, { x: w, y }]);
    // Criss-cross lattice inside abdomen segment
    if (i < numSegs) {
      const uNext = (i + 1) / numSegs;
      const yNext = abdTopY + uNext * (abdBotY - abdTopY);
      const wNext = 0.042 * (1 - 0.35 * Math.sin(uNext * Math.PI)) * (1 - 0.65 * Math.pow(uNext, 3));
      polylines.push([{ x: -w, y }, { x: wNext * 0.5, y: (y + yNext) * 0.5 }, { x: -wNext, y: yNext }]);
      polylines.push([{ x: w, y }, { x: -wNext * 0.5, y: (y + yNext) * 0.5 }, { x: wNext, y: yNext }]);
    }
  }
  polylines.push(leftRail);
  polylines.push(rightRail);
  polylines.push(centerLine);

  // 4. Four Intricate Wings with Rich Cellular Venation Lattice
  // Upper Wing parameterization: s in [0, 1] spanwise, v in [0, 1] chordwise
  function upperWingPoint(s, v) {
    const xBase = 0.065;
    const xTip = 0.84;
    const x = xBase + s * (xTip - xBase);
    // Leading edge sweeps up and out; trailing edge curves below
    const yLead = -0.47 - 0.24 * Math.sin(Math.pow(s, 0.78) * Math.PI * 0.78) + 0.05 * s;
    const chord = 0.21 * Math.sin(Math.pow(s, 0.65) * Math.PI * 0.94) + 0.025 * (1 - s);
    const yTrail = yLead + chord;
    // Slight tip rounding
    const y = yLead + v * (yTrail - yLead);
    return { x, y };
  }

  // Lower Wing parameterization: broader hindwing below upper wing
  function lowerWingPoint(s, v) {
    const xBase = 0.060;
    const xTip = 0.82;
    const x = xBase + s * (xTip - xBase);
    const yLead = -0.35 + 0.02 * Math.sin(s * Math.PI);
    const chord = 0.26 * Math.sin(Math.pow(s, 0.55) * Math.PI * 0.95) + 0.035 * (1 - s);
    const yTrail = yLead + chord;
    const y = yLead + v * (yTrail - yLead);
    return { x, y };
  }

  function buildWingLattice(wingFn, numSpan, numChord, waveAmp) {
    // Longitudinal veins (chordwise levels v)
    for (let j = 0; j <= numChord; j++) {
      const v = j / numChord;
      const vein = [];
      for (let i = 0; i <= numSpan; i++) {
        const s = i / numSpan;
        // Add subtle organic cellular oscillation on internal veins
        const wobble = (j > 0 && j < numChord && i > 0 && i < numSpan)
          ? waveAmp * ((i + j) % 2 === 0 ? 1 : -1)
          : 0;
        const pt = wingFn(s, Math.min(1, Math.max(0, v + wobble)));
        vein.push(pt);
      }
      addSymmetricPoly(vein);
    }

    // Cross-veins creating hexagonal/polygonal dragonfly wing cells
    for (let i = 1; i < numSpan; i++) {
      const s = i / numSpan;
      for (let j = 0; j < numChord; j++) {
        // Stagger cross-veins like a natural biological dragonfly wing mesh
        if ((i + j) % 2 === 0 || j === 0 || i % 2 === 0) {
          const v1 = j / numChord;
          const v2 = (j + 1) / numChord;
          const p1 = wingFn(s, v1);
          const p2 = wingFn(s + (0.25 / numSpan) * ((i + j) % 2 === 0 ? 1 : -1), v2);
          addSymmetricPoly([p1, p2]);
        }
      }
    }
  }

  // Generate dense venation for both forewings and hindwings
  buildWingLattice(upperWingPoint, 18, 6, 0.022);
  buildWingLattice(lowerWingPoint, 18, 7, 0.024);

  return buildContinuousGraphTour(polylines, 0.0075);
}

/**
 * PRESET 2: Monarch Butterfly with Wing Venation
 */
function generateButterflyPreset() {
  const polylines = [];
  function addSymmetricPoly(pts) {
    polylines.push(pts);
    polylines.push(pts.map(p => ({ x: -p.x, y: p.y })));
  }

  // Body
  const body = [];
  for (let i = 0; i <= 40; i++) {
    const a = (2 * Math.PI * i) / 40;
    body.push({ x: 0.045 * Math.cos(a), y: 0.05 + 0.42 * Math.sin(a) });
  }
  polylines.push(body);

  // Antennae
  addSymmetricPoly([
    { x: 0.02, y: -0.36 },
    { x: 0.12, y: -0.62 },
    { x: 0.22, y: -0.68 },
    { x: 0.25, y: -0.64 }
  ]);

  // Forewing
  function foreWing(s, v) {
    const angle = -0.85 + v * 0.95;
    const maxR = 0.88 * Math.sin(Math.pow(s, 0.7) * Math.PI * 0.65) + 0.18 * s;
    const r = 0.05 + s * maxR;
    return {
      x: r * Math.cos(angle),
      y: -0.12 + r * Math.sin(angle)
    };
  }

  // Hindwing
  function hindWing(s, v) {
    const angle = 0.15 + v * 1.15;
    const maxR = 0.68 * Math.sin(Math.pow(s, 0.65) * Math.PI * 0.72);
    const r = 0.045 + s * maxR;
    return {
      x: r * Math.cos(angle),
      y: 0.05 + r * Math.sin(angle)
    };
  }

  for (const [fn, nS, nV] of [[foreWing, 14, 7], [hindWing, 12, 6]]) {
    for (let j = 0; j <= nV; j++) {
      const vein = [];
      for (let i = 0; i <= nS; i++) {
        vein.push(fn(i / nS, j / nV));
      }
      addSymmetricPoly(vein);
    }
    for (let i = 2; i <= nS; i += 2) {
      const rib = [];
      for (let j = 0; j <= nV; j++) {
        rib.push(fn(i / nS, j / nV));
      }
      addSymmetricPoly(rib);
    }
  }

  return buildContinuousGraphTour(polylines, 0.008);
}

/**
 * PRESET 3: Temple Fay's Transcendental Butterfly Curve
 */
function generateFayButterflyCurve() {
  const pts = [];
  const steps = 4096;
  // 6pi covers multiple rich lobes
  for (let i = 0; i < steps; i++) {
    const t = (12 * Math.PI * i) / steps;
    const r = Math.exp(Math.sin(t)) - 2 * Math.cos(4 * t) + Math.pow(Math.sin((2 * t - Math.PI) / 24), 5);
    pts.push({
      x: r * Math.cos(t),
      y: -r * Math.sin(t)
    });
  }
  return pts;
}

/**
 * PRESET 4: Calligraphic Treble Clef (G-Clef)
 */
function generateTrebleClefPreset() {
  // Smooth cubic bezier control points for an authentic double-ribbon G-clef contour
  const anchors = [
    { x: -0.08, y: 0.82 },
    { x: -0.22, y: 0.88 },
    { x: -0.24, y: 0.72 },
    { x: -0.10, y: 0.68 },
    { x: -0.02, y: 0.80 },
    { x: 0.02, y: 0.45 },
    { x: -0.03, y: -0.25 },
    { x: -0.05, y: -0.78 },
    { x: 0.08, y: -0.92 },
    { x: 0.22, y: -0.68 },
    { x: 0.12, y: -0.36 },
    { x: -0.35, y: -0.02 },
    { x: -0.44, y: 0.30 },
    { x: -0.18, y: 0.56 },
    { x: 0.26, y: 0.52 },
    { x: 0.38, y: 0.22 },
    { x: 0.16, y: -0.04 },
    { x: -0.14, y: 0.06 },
    { x: -0.20, y: 0.26 },
    { x: -0.02, y: 0.36 },
    { x: 0.14, y: 0.24 },
    { x: 0.06, y: 0.10 },
    // Inner ribbon return path to form a closed sculptural contour
    { x: 0.22, y: 0.24 },
    { x: 0.00, y: 0.44 },
    { x: -0.28, y: 0.28 },
    { x: -0.18, y: -0.02 },
    { x: 0.20, y: -0.12 },
    { x: 0.48, y: 0.22 },
    { x: 0.32, y: 0.60 },
    { x: -0.22, y: 0.64 },
    { x: -0.54, y: 0.32 },
    { x: -0.42, y: -0.08 },
    { x: 0.06, y: -0.42 },
    { x: 0.14, y: -0.68 },
    { x: 0.05, y: -0.82 },
    { x: -0.01, y: -0.25 },
    { x: 0.06, y: 0.45 },
    { x: 0.02, y: 0.82 }
  ];

  // Catmull-Rom spline interpolation
  const pts = [];
  const n = anchors.length;
  const sub = 64;
  for (let i = 0; i < n; i++) {
    const p0 = anchors[(i - 1 + n) % n];
    const p1 = anchors[i];
    const p2 = anchors[(i + 1) % n];
    const p3 = anchors[(i + 2) % n];
    for (let s = 0; s < sub; s++) {
      const t = s / sub;
      const t2 = t * t;
      const t3 = t2 * t;
      const x = 0.5 * (
        (2 * p1.x) +
        (-p0.x + p2.x) * t +
        (2 * p0.x - 5 * p1.x + 4 * p2.x - p3.x) * t2 +
        (-p0.x + 3 * p1.x - 3 * p2.x + p3.x) * t3
      );
      const y = 0.5 * (
        (2 * p1.y) +
        (-p0.y + p2.y) * t +
        (2 * p0.y - 5 * p1.y + 4 * p2.y - p3.y) * t2 +
        (-p0.y + 3 * p1.y - 3 * p2.y + p3.y) * t3
      );
      pts.push({ x, y });
    }
  }
  return pts;
}

/**
 * PRESET 5: Hilbert Fractal Space-Filling Curve (Closed Order 4)
 */
function generateHilbertPreset() {
  const order = 4;
  const N = 1 << order;
  const total = N * N;

  function d2xy(n, d) {
    let rx, ry, s, t = d;
    let x = 0, y = 0;
    for (s = 1; s < n; s <<= 1) {
      rx = 1 & (t >> 1);
      ry = 1 & (t ^ rx);
      if (ry === 0) {
        if (rx === 1) {
          x = s - 1 - x;
          y = s - 1 - y;
        }
        const tmp = x;
        x = y;
        y = tmp;
      }
      x += s * rx;
      y += s * ry;
      t >>= 2;
    }
    return { x, y };
  }

  const pts = [];
  for (let d = 0; d < total; d++) {
    const p = d2xy(N, d);
    pts.push({
      x: (p.x / (N - 1)) * 2 - 1,
      y: (p.y / (N - 1)) * 2 - 1
    });
  }
  // Close smoothly along bottom border
  pts.push({ x: 1, y: -1.08 });
  pts.push({ x: -1, y: -1.08 });
  return pts;
}

/**
 * PRESET 6: Sacred Geometry Lotus Mandala
 */
function generateMandalaPreset() {
  const pts = [];
  const steps = 4096;
  for (let i = 0; i < steps; i++) {
    const t = (2 * Math.PI * i) / steps;
    const x = Math.cos(t) + 0.55 * Math.cos(7 * t) + 0.33 * Math.sin(17 * t) + 0.14 * Math.cos(31 * t);
    const y = Math.sin(t) + 0.55 * Math.sin(7 * t) + 0.33 * Math.cos(17 * t) + 0.14 * Math.sin(31 * t);
    pts.push({ x, y });
  }
  return pts;
}

/**
 * PRESET 7: Heart & Electrocardiogram (ECG) Pulse
 */
function generateHeartEcgPreset() {
  const pts = [];
  const nHeart = 1800;
  // Upper heart lobe from right to left, then bottom tip back up
  for (let i = 0; i <= nHeart; i++) {
    const t = Math.PI - (2 * Math.PI * i) / nHeart;
    const x = 16 * Math.pow(Math.sin(t), 3) / 17;
    const y = -(13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t)) / 17;
    pts.push({ x, y });
  }
  // ECG P-Q-R-S-T waveform across the center of the heart
  const ecgWaypoints = [
    { x: -0.85, y: 0.02 },
    { x: -0.55, y: 0.02 },
    { x: -0.45, y: -0.10 }, // P wave
    { x: -0.35, y: 0.02 },
    { x: -0.20, y: 0.02 },
    { x: -0.12, y: 0.16 },  // Q dip
    { x: 0.00, y: -0.62 },  // R spike
    { x: 0.11, y: 0.28 },   // S dip
    { x: 0.20, y: 0.02 },
    { x: 0.38, y: 0.02 },
    { x: 0.50, y: -0.16 },  // T wave
    { x: 0.62, y: 0.02 },
    { x: 0.85, y: 0.02 }
  ];
  for (const wp of ecgWaypoints) {
    pts.push(wp);
  }
  for (let i = ecgWaypoints.length - 1; i >= 0; i--) {
    pts.push({ x: ecgWaypoints[i].x, y: ecgWaypoints[i].y + 0.025 });
  }
  return pts;
}

/**
 * PRESET 8: Botanical Maple Leaf with Veins
 */
function generateMapleLeafPreset() {
  const pts = [];
  const steps = 3200;
  for (let i = 0; i < steps; i++) {
    const t = -Math.PI * 0.5 + (2 * Math.PI * i) / steps;
    const s = Math.sin(t);
    const c = Math.cos(t);
    // Polar maple formula
    const r = (1 + Math.sin(t)) * (1 + 0.32 * Math.cos(8 * t)) * (1 + 0.12 * Math.cos(24 * t)) * (0.55 + 0.35 * Math.pow(Math.sin(t), 2));
    pts.push({
      x: r * c,
      y: -r * s + 0.5
    });
  }
  // Add stem and central veins
  const veins = [
    { x: 0, y: 0.85 },
    { x: 0, y: 0.45 },
    { x: -0.45, y: 0.15 },
    { x: 0, y: 0.45 },
    { x: 0.45, y: 0.15 },
    { x: 0, y: 0.45 },
    { x: 0, y: -0.55 },
    { x: 0, y: 0.85 }
  ];
  return pts.concat(veins);
}

const PRESET_CATALOG = [
  {
    id: 'dragonfly',
    name: 'Ornate Dragonfly (Reference)',
    subtitle: 'Intricate 4-wing cellular venation & lattice body',
    defaultN: 1536,
    generator: generateDragonflyPreset
  },
  {
    id: 'butterfly',
    name: 'Monarch Butterfly',
    subtitle: 'Symmetric wing venation lattice',
    defaultN: 1024,
    generator: generateButterflyPreset
  },
  {
    id: 'fay_butterfly',
    name: 'Fay Transcendental Curve',
    subtitle: 'Polar harmonic butterfly r(θ)',
    defaultN: 256,
    generator: generateFayButterflyCurve
  },
  {
    id: 'treble_clef',
    name: 'Calligraphic Treble Clef',
    subtitle: 'Sculptural musical G-clef ribbon',
    defaultN: 128,
    generator: generateTrebleClefPreset
  },
  {
    id: 'mandala',
    name: 'Sacred Lotus Mandala',
    subtitle: 'Multi-frequency epitrochoid resonance',
    defaultN: 64,
    generator: generateMandalaPreset
  },
  {
    id: 'heart_ecg',
    name: 'Heart & ECG Pulse',
    subtitle: 'Cardioid contour + PQRST waveform',
    defaultN: 384,
    generator: generateHeartEcgPreset
  },
  {
    id: 'maple_leaf',
    name: 'Botanical Maple Leaf',
    subtitle: 'Serrated leaf boundary & central veins',
    defaultN: 512,
    generator: generateMapleLeafPreset
  },
  {
    id: 'hilbert',
    name: 'Hilbert Fractal Curve',
    subtitle: 'Order-4 space-filling curve (Gibbs test)',
    defaultN: 1024,
    generator: generateHilbertPreset
  }
];


// === vectorizer.js ===
/**
 * Manual Input Engines:
 * 1. Multi-stroke Freehand Sketch Stitcher (connects disjoint strokes via nearest-neighbor tour)
 * 2. Image Edge & Contour Vectorizer (converts uploaded PNG/JPG/SVG images into a single continuous 2D contour)
 * 3. SVG Path string (`d="..."`) parser and sampler
 * 4. Custom Parametric Equations evaluator x(t), y(t) for t in [0, 2*pi]
 */

/**
 * Stitches an array of freehand strokes (each an array of {x, y}) into a single continuous path
 * using greedy nearest-neighbor + 2-opt ordering so multi-stroke drawings work effortlessly.
 */
function stitchStrokesIntoContinuousPath(strokes) {
  const valid = strokes.filter(s => s && s.length > 1);
  if (valid.length === 0) return [];
  if (valid.length === 1) return valid[0].slice();

  const used = new Array(valid.length).fill(false);
  const result = [...valid[0]];
  used[0] = true;

  for (let step = 1; step < valid.length; step++) {
    const lastPt = result[result.length - 1];
    let bestIdx = -1;
    let bestReverse = false;
    let bestDist = Infinity;

    for (let i = 0; i < valid.length; i++) {
      if (used[i]) continue;
      const s = valid[i];
      const dStart = Math.hypot(s[0].x - lastPt.x, s[0].y - lastPt.y);
      const dEnd = Math.hypot(s[s.length - 1].x - lastPt.x, s[s.length - 1].y - lastPt.y);
      if (dStart < bestDist) {
        bestDist = dStart;
        bestIdx = i;
        bestReverse = false;
      }
      if (dEnd < bestDist) {
        bestDist = dEnd;
        bestIdx = i;
        bestReverse = true;
      }
    }

    if (bestIdx !== -1) {
      used[bestIdx] = true;
      const chosen = valid[bestIdx];
      if (bestReverse) {
        for (let k = chosen.length - 1; k >= 0; k--) {
          result.push(chosen[k]);
        }
      } else {
        for (let k = 0; k < chosen.length; k++) {
          result.push(chosen[k]);
        }
      }
    }
  }

  return result;
}

/**
 * Extracts a single continuous 2D edge path from an HTMLImageElement using Sobel gradient
 * magnitude thresholding + chained contour walking.
 */
function vectorizeImageToPath(imgElement, maxDim = 260, edgePercentile = 0.88) {
  const canvas = document.createElement('canvas');
  const scale = Math.min(maxDim / imgElement.width, maxDim / imgElement.height, 1);
  const w = Math.max(32, Math.round(imgElement.width * scale));
  const h = Math.max(32, Math.round(imgElement.height * scale));
  canvas.width = w;
  canvas.height = h;

  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(imgElement, 0, 0, w, h);

  const imgData = ctx.getImageData(0, 0, w, h).data;
  const gray = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const r = imgData[i * 4];
    const g = imgData[i * 4 + 1];
    const b = imgData[i * 4 + 2];
    const a = imgData[i * 4 + 3] / 255;
    gray[i] = (0.299 * r + 0.587 * g + 0.114 * b) * a;
  }

  // Sobel gradient
  const mag = new Float32Array(w * h);
  const magsSorted = [];
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const gx =
        -gray[(y - 1) * w + (x - 1)] + gray[(y - 1) * w + (x + 1)] +
        -2 * gray[y * w + (x - 1)] + 2 * gray[y * w + (x + 1)] +
        -gray[(y + 1) * w + (x - 1)] + gray[(y + 1) * w + (x + 1)];
      const gy =
        -gray[(y - 1) * w + (x - 1)] - 2 * gray[(y - 1) * w + x] - gray[(y - 1) * w + (x + 1)] +
        gray[(y + 1) * w + (x - 1)] + 2 * gray[(y + 1) * w + x] + gray[(y + 1) * w + (x + 1)];
      const m = Math.hypot(gx, gy);
      mag[y * w + x] = m;
      if (m > 12) magsSorted.push(m);
    }
  }

  magsSorted.sort((a, b) => a - b);
  const thresh = magsSorted.length > 50
    ? magsSorted[Math.floor(magsSorted.length * Math.min(0.96, Math.max(0.5, edgePercentile)))]
    : 30;

  // Collect edge pixels (stride-thinned to avoid over-clustering)
  const edgePts = [];
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const m = mag[y * w + x];
      if (m >= thresh) {
        edgePts.push({ x, y });
      }
    }
  }

  if (edgePts.length < 10) {
    throw new Error('Could not detect enough contrast edges in image.');
  }

  // Subsample if too many points (> 3500) so nearest-neighbor tour stays instant
  const maxPts = 3200;
  const stride = Math.max(1, Math.floor(edgePts.length / maxPts));
  const nodes = [];
  for (let i = 0; i < edgePts.length; i += stride) {
    nodes.push(edgePts[i]);
  }

  // Greedy Nearest-Neighbor tour with local neighborhood priority
  const visited = new Uint8Array(nodes.length);
  const tour = new Array(nodes.length);
  let cur = 0;
  visited[0] = 1;
  tour[0] = nodes[0];

  for (let step = 1; step < nodes.length; step++) {
    const cx = nodes[cur].x;
    const cy = nodes[cur].y;
    let bestIdx = -1;
    let bestD2 = Infinity;
    for (let j = 0; j < nodes.length; j++) {
      if (visited[j]) continue;
      const dx = nodes[j].x - cx;
      const dy = nodes[j].y - cy;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestIdx = j;
        if (d2 <= 2) break; // Adjacent pixel
      }
    }
    visited[bestIdx] = 1;
    tour[step] = nodes[bestIdx];
    cur = bestIdx;
  }

  return tour;
}

/**
 * Samples an SVG path string (`d="M ... C ... Z"`) or full `<svg>` markup into a single continuous path.
 */
function sampleSvgPathString(svgOrPathInput, samplesPerSubpath = 2048) {
  const trimmed = svgOrPathInput.trim();
  const ns = 'http://www.w3.org/2000/svg';
  const tempSvg = document.createElementNS(ns, 'svg');
  tempSvg.style.position = 'absolute';
  tempSvg.style.left = '-9999px';
  tempSvg.style.top = '-9999px';
  document.body.appendChild(tempSvg);

  const strokes = [];
  try {
    let pathStrings = [];
    if (trimmed.startsWith('<')) {
      const parser = new DOMParser();
      const doc = parser.parseFromString(trimmed, 'image/svg+xml');
      const paths = doc.querySelectorAll('path');
      paths.forEach(p => {
        const d = p.getAttribute('d');
        if (d) pathStrings.push(d);
      });
    } else {
      pathStrings = [trimmed];
    }

    if (pathStrings.length === 0) {
      throw new Error('No SVG path d="..." data found.');
    }

    const totalBudget = Math.max(512, samplesPerSubpath);
    const perPath = Math.max(64, Math.floor(totalBudget / pathStrings.length));

    for (const d of pathStrings) {
      const pathEl = document.createElementNS(ns, 'path');
      pathEl.setAttribute('d', d);
      tempSvg.appendChild(pathEl);
      const len = pathEl.getTotalLength();
      if (len > 0) {
        const pts = [];
        for (let i = 0; i <= perPath; i++) {
          const pt = pathEl.getPointAtLength((i / perPath) * len);
          pts.push({ x: pt.x, y: pt.y });
        }
        strokes.push(pts);
      }
    }
  } finally {
    document.body.removeChild(tempSvg);
  }

  if (strokes.length === 0) {
    throw new Error('Could not sample points from the SVG path.');
  }
  return stitchStrokesIntoContinuousPath(strokes);
}

/**
 * Evaluates custom parametric equations x(t), y(t) for t in [0, 2*pi]
 */
function evaluateParametricEquations(xExpr, yExpr, numSamples = 4096) {
  const mathScope = {
    sin: Math.sin,
    cos: Math.cos,
    tan: Math.tan,
    asin: Math.asin,
    acos: Math.acos,
    atan: Math.atan,
    atan2: Math.atan2,
    exp: Math.exp,
    log: Math.log,
    sqrt: Math.sqrt,
    abs: Math.abs,
    pow: Math.pow,
    sign: Math.sign,
    PI: Math.PI,
    pi: Math.PI,
    E: Math.E
  };

  const keys = Object.keys(mathScope);
  const vals = Object.values(mathScope);

  const fnX = new Function(...keys, 't', `"use strict"; return (${xExpr});`);
  const fnY = new Function(...keys, 't', `"use strict"; return (${yExpr});`);

  const pts = new Array(numSamples);
  for (let i = 0; i < numSamples; i++) {
    const t = (2 * Math.PI * i) / numSamples;
    const x = Number(fnX(...vals, t));
    const y = Number(fnY(...vals, t));
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      throw new Error(`Equation produced non-finite value at t = ${t.toFixed(3)}`);
    }
    pts[i] = { x, y: -y }; // Invert Y so +y points up mathematically
  }
  return pts;
}

const PARAMETRIC_PRESETS = [
  {
    name: 'Epitrochoid Star',
    x: '5 * cos(t) - 3 * cos(5 * t)',
    y: '5 * sin(t) - 3 * sin(5 * t)'
  },
  {
    name: 'Lissajous (5:6)',
    x: 'sin(5 * t + PI / 4)',
    y: 'sin(6 * t)'
  },
  {
    name: 'Fourier Rose (7 Petals)',
    x: 'cos(7 * t) * cos(t)',
    y: 'cos(7 * t) * sin(t)'
  },
  {
    name: 'Hypotrochoid Astroid',
    x: 'pow(cos(t), 3) + 0.25 * cos(9 * t)',
    y: 'pow(sin(t), 3) + 0.25 * sin(9 * t)'
  },
  {
    name: 'Square Wave Orbit',
    x: 'cos(t) - cos(3*t)/3 + cos(5*t)/5 - cos(7*t)/7',
    y: 'sin(t) + sin(3*t)/3 + sin(5*t)/5 + sin(7*t)/7'
  }
];


// === app.js ===
/**
 * Main Application Controller & High-DPI Canvas Renderer
 * Renders:
 * - Orthogonal Dual Epicycles: Top X_N(t) chain + Left Y_N(t) chain + dashed orthogonal projection lines
 * - Complex 2D Epicycles: Single chain of rotating phasors z_N(t)
 * - Traced glowing copper path + subtle ghost target silhouette
 * - Interactive Freehand drawing & Live FFT Spectrum editor
 */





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


})();
