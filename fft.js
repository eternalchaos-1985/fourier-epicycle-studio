/**
 * Fast Fourier Transform (Cooley-Tukey Radix-2) & Real Trigonometric / Complex Epicycle Engine
 * Supports:
 *   x_N(t) = a_0 + \sum_{k=1}^{N} (a_k \cos(kt) + b_k \sin(kt))
 *   y_N(t) = c_0 + \sum_{k=1}^{N} (c_k \cos(kt) + d_k \sin(kt))
 * as well as Complex 2D Epicycles z_N(t) = \sum c_k e^{i k t}.
 */

export const DEFAULT_SAMPLES = 4096; // Power of 2 allowing up to N = 2048 harmonics

/**
 * In-place Radix-2 Cooley-Tukey FFT.
 * @param {Float64Array} re - Real part of length M (power of 2)
 * @param {Float64Array} im - Imaginary part of length M (power of 2)
 * @param {boolean} inverse - If true, computes IFFT
 */
export function radix2FFT(re, im, inverse = false) {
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
export function resampleAndNormalizePath(rawPoints, M = DEFAULT_SAMPLES, closeLoop = true) {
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
export function computeFourierDecomposition(points) {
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
export function getApproximationErrorPercent(decomp, N) {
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
export function reconstructCurveForN(decomp, N, numSteps = 2048) {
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
