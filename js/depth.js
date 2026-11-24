// Depth: precomputed PNG (instant) or in-browser monocular depth with Depth Anything (transformers.js).

import { drawToCanvas, gaussian } from './imageproc.js';

const TRANSFORMERS_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.0.2';
const MODELS = [
  { model: 'onnx-community/depth-anything-v2-small', device: 'wasm', dtype: 'q8' },
  { model: 'Xenova/depth-anything-small-hf', device: 'wasm', dtype: 'q8' },
];

export function loadImage(url) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.decoding = 'async';
    im.onload = () => resolve(im);
    im.onerror = () => reject(new Error(`could not load ${url}`));
    im.src = url;
  });
}

/** Grayscale depth PNG (bright = near) -> {data, w, h} in [0,1], or null if missing. */
export async function loadDepthPNG(url) {
  let img;
  try { img = await loadImage(url); } catch { return null; }
  const c = drawToCanvas(img, 1024);
  const d = c.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, c.width, c.height).data;
  const out = new Float32Array(c.width * c.height);
  for (let i = 0; i < out.length; i++) out[i] = d[i * 4] / 255;
  return { data: out, w: c.width, h: c.height };
}

let pipePromise = null;

async function getPipe(onProgress) {
  if (!pipePromise) {
    pipePromise = (async () => {
      const { pipeline, env } = await import(TRANSFORMERS_URL);
      env.allowLocalModels = false;
      let lastErr;
      for (const m of MODELS) {
        try {
          return await pipeline('depth-estimation', m.model, { device: m.device, dtype: m.dtype, progress_callback: onProgress });
        } catch (e) {
          lastErr = e;
          console.warn('depth model failed', m, e);
        }
      }
      throw lastErr;
    })();
    pipePromise.catch(() => { pipePromise = null; });
  }
  return pipePromise;
}

/** Relative inverse depth (bigger = nearer) at model resolution: {data, w, h}. */
export async function estimateDepth(img, onProgress) {
  const pipe = await getPipe(onProgress);
  if (onProgress) onProgress({ status: 'running' });
  await new Promise((r) => setTimeout(r, 30));            // let the status message paint
  const canvas = drawToCanvas(img, 768);
  const blob = await new Promise((r) => canvas.toBlob(r, 'image/jpeg', 0.95));
  const url = URL.createObjectURL(blob);
  try {
    const out = await pipe(url);
    const r = Array.isArray(out) ? out[0] : out;
    const t = r.predicted_depth;
    const dims = t.dims;
    return { data: Float32Array.from(t.data), w: dims[dims.length - 1], h: dims[dims.length - 2] };
  } finally {
    URL.revokeObjectURL(url);
  }
}

/** Robust normalisation to 'nearness' in [0,1] (0 = farthest/sky, 1 = nearest) + light denoise. */
export function nearnessFromDisparity(d, w, h) {
  const step = Math.max(1, Math.floor(d.length / 60000));
  const sample = [];
  for (let i = 0; i < d.length; i += step) sample.push(d[i]);
  sample.sort((a, b) => a - b);
  const lo = sample[Math.floor(sample.length * 0.01)];
  const hi = sample[Math.min(sample.length - 1, Math.floor(sample.length * 0.995))];
  const s = 1 / Math.max(hi - lo, 1e-6);
  const n = new Float32Array(d.length);
  for (let i = 0; i < d.length; i++) n[i] = Math.min(1, Math.max(0, (d[i] - lo) * s));
  return gaussian(n, w, h, 0.7);
}

export function depthToPNGBlob(near) {
  const c = document.createElement('canvas');
  c.width = near.w;
  c.height = near.h;
  const ctx = c.getContext('2d');
  const id = ctx.createImageData(near.w, near.h);
  for (let i = 0; i < near.data.length; i++) {
    const v = Math.round(near.data[i] * 255);
    id.data[i * 4] = v;
    id.data[i * 4 + 1] = v;
    id.data[i * 4 + 2] = v;
    id.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(id, 0, 0);
  return new Promise((r) => c.toBlob(r, 'image/png'));
}
