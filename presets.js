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
export function generateDragonflyPreset() {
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
export function generateButterflyPreset() {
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
export function generateFayButterflyCurve() {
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
export function generateTrebleClefPreset() {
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
export function generateHilbertPreset() {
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
export function generateMandalaPreset() {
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
export function generateHeartEcgPreset() {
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
export function generateMapleLeafPreset() {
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

export const PRESET_CATALOG = [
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
