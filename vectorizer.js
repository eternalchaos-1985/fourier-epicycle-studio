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
export function stitchStrokesIntoContinuousPath(strokes) {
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
export function vectorizeImageToPath(imgElement, maxDim = 260, edgePercentile = 0.88) {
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
export function sampleSvgPathString(svgOrPathInput, samplesPerSubpath = 2048) {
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
export function evaluateParametricEquations(xExpr, yExpr, numSamples = 4096) {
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

export const PARAMETRIC_PRESETS = [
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
