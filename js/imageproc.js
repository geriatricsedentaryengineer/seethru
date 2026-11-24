// Small, dependency-free image processing on Float32Array maps (row-major, interleaved channels).

const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);

export function drawToCanvas(img, maxSide) {
  const iw = img.naturalWidth || img.width, ih = img.naturalHeight || img.height;
  const s = Math.min(1, maxSide / Math.max(iw, ih));
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(iw * s));
  c.height = Math.max(1, Math.round(ih * s));
  const ctx = c.getContext('2d');
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, 0, 0, c.width, c.height);
  return c;
}

/** RGB in [0,1] at exactly w x h. */
export function imageRGB(img, w, h) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, 0, 0, w, h);
  const d = ctx.getImageData(0, 0, w, h).data;
  const out = new Float32Array(w * h * 3);
  for (let i = 0, j = 0; i < d.length; i += 4, j += 3) {
    out[j] = d[i] / 255;
    out[j + 1] = d[i + 1] / 255;
    out[j + 2] = d[i + 2] / 255;
  }
  return out;
}

/** Bilinear resample (pixel-centre aligned). */
export function resample(src, sw, sh, dw, dh, ch = 1) {
  const out = new Float32Array(dw * dh * ch);
  const sx = sw / dw, sy = sh / dh;
  for (let y = 0; y < dh; y++) {
    const fy = clamp((y + 0.5) * sy - 0.5, 0, sh - 1);
    const y0 = Math.floor(fy), y1 = Math.min(y0 + 1, sh - 1), ty = fy - y0;
    for (let x = 0; x < dw; x++) {
      const fx = clamp((x + 0.5) * sx - 0.5, 0, sw - 1);
      const x0 = Math.floor(fx), x1 = Math.min(x0 + 1, sw - 1), tx = fx - x0;
      for (let c = 0; c < ch; c++) {
        const a = src[(y0 * sw + x0) * ch + c], b = src[(y0 * sw + x1) * ch + c];
        const d = src[(y1 * sw + x0) * ch + c], e = src[(y1 * sw + x1) * ch + c];
        out[(y * dw + x) * ch + c] = (a + (b - a) * tx) * (1 - ty) + (d + (e - d) * tx) * ty;
      }
    }
  }
  return out;
}

function boxH(src, dst, w, h, r, ch) {
  const n = 2 * r + 1;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let c = 0; c < ch; c++) {
      let acc = 0;
      for (let k = -r; k <= r; k++) acc += src[(row + clamp(k, 0, w - 1)) * ch + c];
      for (let x = 0; x < w; x++) {
        dst[(row + x) * ch + c] = acc / n;
        const xo = clamp(x - r, 0, w - 1), xi = clamp(x + r + 1, 0, w - 1);
        acc += src[(row + xi) * ch + c] - src[(row + xo) * ch + c];
      }
    }
  }
}

function boxV(src, dst, w, h, r, ch) {
  const n = 2 * r + 1;
  for (let x = 0; x < w; x++) {
    for (let c = 0; c < ch; c++) {
      let acc = 0;
      for (let k = -r; k <= r; k++) acc += src[(clamp(k, 0, h - 1) * w + x) * ch + c];
      for (let y = 0; y < h; y++) {
        dst[(y * w + x) * ch + c] = acc / n;
        const yo = clamp(y - r, 0, h - 1), yi = clamp(y + r + 1, 0, h - 1);
        acc += src[(yi * w + x) * ch + c] - src[(yo * w + x) * ch + c];
      }
    }
  }
}

/** Gaussian approximation: three box-blur passes (O(1) per pixel for any sigma). */
export function gaussian(src, w, h, sigma, ch = 1) {
  if (sigma < 0.3) return src.slice();
  const r = Math.max(1, Math.round((Math.sqrt((12 * sigma * sigma) / 3 + 1) - 1) / 2));
  const a = src.slice(), b = new Float32Array(src.length);
  for (let i = 0; i < 3; i++) {
    boxH(a, b, w, h, r, ch);
    boxV(b, a, w, h, r, ch);
  }
  return a;
}

function minMax(src, w, h, r, useMax) {
  const t = new Float32Array(src.length), o = new Float32Array(src.length);
  const pick = useMax ? Math.max : Math.min;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let m = src[y * w + x];
      for (let k = -r; k <= r; k++) m = pick(m, src[y * w + clamp(x + k, 0, w - 1)]);
      t[y * w + x] = m;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let m = t[y * w + x];
      for (let k = -r; k <= r; k++) m = pick(m, t[clamp(y + k, 0, h - 1) * w + x]);
      o[y * w + x] = m;
    }
  }
  return o;
}
export const erode = (src, w, h, r) => minMax(src, w, h, r, false);
export const dilate = (src, w, h, r) => minMax(src, w, h, r, true);

function down2(num, den, w, h) {
  const w2 = Math.ceil(w / 2), h2 = Math.ceil(h / 2);
  const n2 = new Float32Array(w2 * h2 * 3), d2 = new Float32Array(w2 * h2);
  for (let y = 0; y < h2; y++) {
    for (let x = 0; x < w2; x++) {
      let cnt = 0;
      for (let dy = 0; dy < 2; dy++) {
        const yy = Math.min(2 * y + dy, h - 1);
        for (let dx = 0; dx < 2; dx++) {
          const xx = Math.min(2 * x + dx, w - 1), i = yy * w + xx, o = y * w2 + x;
          d2[o] += den[i];
          n2[o * 3] += num[i * 3];
          n2[o * 3 + 1] += num[i * 3 + 1];
          n2[o * 3 + 2] += num[i * 3 + 2];
          cnt++;
        }
      }
      const o = y * w2 + x;
      d2[o] /= cnt;
      n2[o * 3] /= cnt;
      n2[o * 3 + 1] /= cnt;
      n2[o * 3 + 2] /= cnt;
    }
  }
  return { num: n2, den: d2, w: w2, h: h2 };
}

/** Multi-scale normalised convolution: fills holes from weighted neighbours. */
export function pushPull(rgb, wgt, w, h) {
  const num = new Float32Array(w * h * 3);
  for (let i = 0; i < w * h; i++) {
    num[i * 3] = rgb[i * 3] * wgt[i];
    num[i * 3 + 1] = rgb[i * 3 + 1] * wgt[i];
    num[i * 3 + 2] = rgb[i * 3 + 2] * wgt[i];
  }
  const levels = [{ num, den: wgt, w, h }];
  while (Math.min(levels[levels.length - 1].w, levels[levels.length - 1].h) > 4) {
    const L = levels[levels.length - 1];
    levels.push(down2(L.num, L.den, L.w, L.h));
  }
  let top = levels[levels.length - 1];
  let col = new Float32Array(top.w * top.h * 3);
  for (let i = 0; i < top.w * top.h; i++) {
    const d = Math.max(top.den[i], 1e-6);
    col[i * 3] = top.num[i * 3] / d;
    col[i * 3 + 1] = top.num[i * 3 + 1] / d;
    col[i * 3 + 2] = top.num[i * 3 + 2] / d;
  }
  let cw = top.w, chh = top.h;
  for (let l = levels.length - 2; l >= 0; l--) {
    const L = levels[l];
    const up = resample(col, cw, chh, L.w, L.h, 3);
    col = new Float32Array(L.w * L.h * 3);
    for (let i = 0; i < L.w * L.h; i++) {
      const d = L.den[i], a = clamp(d * 2, 0, 1), dd = Math.max(d, 1e-6);
      for (let c = 0; c < 3; c++) col[i * 3 + c] = (L.num[i * 3 + c] / dd) * a + up[i * 3 + c] * (1 - a);
    }
    cw = L.w;
    chh = L.h;
  }
  return col;
}

/**
 * Two-layer depth image (cf. Shih et al. CVPR'20, Niklaus et al. 2019).
 * Returns background nearness (occluders pushed back to their surroundings), background fill colours
 * (taken only from far-side pixels) and the alpha mask of where the fill is needed.
 */
export function buildLayers(n, rgb, w, h, tear) {
  const k = Math.max(2, Math.round(0.0175 * Math.max(w, h)));
  let nbg = gaussian(erode(n, w, h, k), w, h, k / 2);
  for (let i = 0; i < nbg.length; i++) nbg[i] = Math.min(nbg[i], n[i]);
  const occ = new Float32Array(w * h);
  for (let i = 0; i < occ.length; i++) occ[i] = n[i] - nbg[i] > tear ? 1 : 0;
  const hole = dilate(occ, w, h, 2);
  const nfar = erode(n, w, h, 2 * k);
  const wgt = new Float32Array(w * h);
  for (let i = 0; i < wgt.length; i++) wgt[i] = (1 - hole[i]) * Math.exp(-Math.max(n[i] - nfar[i], 0) / tear);
  const fill = pushPull(rgb, wgt, w, h);
  const alpha = gaussian(hole, w, h, 1);
  return { nbg, fill, alpha };
}
