# Fourier Epicycle & FFT Drawing Studio

An interactive, zero-dependency HTML5 Canvas studio for exploring **Discrete Fourier Transforms (FFT)** and **rotating epicycles**. Draw any shape — from intricate graph-traversed vector presets and freehand sketches to uploaded images, SVG paths, and parametric equations — and watch rotating harmonic circles reconstruct it in real time.

---

## ✨ Features

- **Dual Visualization Modes**
  - **Orthogonal Dual Epicycles**: Independent horizontal $x_N(t)$ and vertical $y_N(t)$ harmonic chains with orthogonal dashed projection lines meeting at the drawing pen.
  - **Complex 2D Epicycles**: A single chain of rotating complex phasors $z_N(t) = \sum c_k e^{ikt}$.
- **In-Place Radix-2 Cooley-Tukey FFT Engine**
  - Resamples any 2D contour uniformly by arc length to $M = 4096$ points (supporting up to $N = 2048$ harmonics).
  - Live telemetry displaying harmonic count $N$, RMS approximation error percentage, and cycle progress.
  - Optional automatic harmonic sweep (`Auto-Sweep N`) to watch detail emerge from $N = 1$ upward.
- **8 Built-in Mathematical & Artistic Presets**
  - **Ornate Dragonfly** — 4-wing cellular venation & lattice body (Eulerian graph tour, zero stray crossover lines)
  - **Monarch Butterfly** — Symmetric wing venation lattice
  - **Fay Transcendental Curve** — Classic polar harmonic butterfly $r(\theta)$
  - **Calligraphic Treble Clef** — Sculptural musical G-clef ribbon
  - **Sacred Lotus Mandala** — Multi-frequency epitrochoid resonance
  - **Heart & ECG Pulse** — Cardioid contour + PQRST waveform
  - **Botanical Maple Leaf** — Serrated leaf boundary & central veins
  - **Hilbert Fractal Curve** — Order-4 space-filling curve (Gibbs phenomenon stress test)
- **4 Custom Input Modes**
  - **Freehand Draw**: Sketch single or multi-stroke drawings directly on the canvas (automatically stitched into a continuous path).
  - **Parametric Equations**: Enter custom JavaScript expressions for $x(t)$ and $y(t)$ (or pick built-in parametric presets).
  - **Image Vectorizer**: Upload any PNG/JPG/SVG image to extract its silhouette contour into a Fourier path.
  - **SVG Path Import**: Paste raw SVG `d="..."` path strings for immediate harmonic decomposition.
- **Interactive FFT Spectrum & Harmonic Tweaker**
  - Visualizes harmonic magnitudes in real time and lets you manually adjust individual Fourier coefficients $(a_k, b_k, c_k, d_k)$ for any harmonic $k$.

---

## 📐 Mathematical Model

For **Orthogonal Dual Epicycles**, the studio computes real trigonometric Fourier series independently for the $x$ and $y$ coordinates:

$$
x_N(t) = a_0 + \sum_{k=1}^{N} \bigl(a_k \cos(kt) + b_k \sin(kt)\bigr)
$$

$$
y_N(t) = c_0 + \sum_{k=1}^{N} \bigl(c_k \cos(kt) + d_k \sin(kt)\bigr)
$$

For **Complex 2D Epicycles**, the 2D trajectory is represented as $z(t) = x(t) + i\,y(t)$ and decomposed into rotating complex exponentials:

$$
z_N(t) = \sum_{k=-N}^{N} c_k \, e^{ikt}
$$

---

## 🚀 Quick Start

No build step or runtime dependencies are required.

### Option 1: Open Directly in a Browser
Double-click `index.html` (uses the pre-built `bundle.js` so it works over `file://` without CORS restrictions).

### Option 2: Run a Local Static Server
```bash
npx serve .
# or
python -m http.server 8080
```
Then open `http://localhost:8080` in your browser.

### Rebuilding `bundle.js` After Editing Source Modules
If you edit `fft.js`, `presets.js`, `vectorizer.js`, or `app.js`, regenerate the single-file bundle with Node.js:
```bash
node build.js
```

---

## 📁 Project Structure

```text
fourier-epicycle-studio/
├── index.html       # Studio UI layout, equations overlay, telemetry, and control drawer
├── styles.css       # Dark studio theme, glassmorphism controls, responsive layout
├── fft.js           # In-place Radix-2 Cooley-Tukey FFT, arc-length resampling, error metrics
├── presets.js       # 8 procedural presets & Eulerian/DFS continuous graph-tour builder
├── vectorizer.js    # Multi-stroke stitching, image contour vectorization, SVG & parametric parsers
├── app.js           # High-DPI Canvas animation loop, epicycle renderer, spectrum & UI controller
├── build.js         # Zero-dependency Node script that concatenates modules into bundle.js
└── bundle.js        # Pre-bundled IIFE build for direct file:// browser usage
```

---

## 📄 License

MIT © [John Paul Ang](https://github.com/eternalchaos-1985)
