// Static image -> 3D window scene (three.js). Always fills the window for any allowed eye position.

import * as THREE from 'three';
import { buildLayers, drawToCanvas, gaussian, imageRGB } from './imageproc.js';

const TEAR = 0.05;

// Texture coordinates outside [0,1] are mirrored (MirroredRepeat) and increasingly blurred via mip bias:
// a seamless "ambient" extension of the photo, so no black ever shows at the edges.
const VERT = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;
const FRAG = /* glsl */ `
uniform sampler2D map;
uniform float pad;
uniform float lodMax;
varying vec2 vUv;
void main() {
  vec2 uv = clamp(vUv, vec2(-pad), vec2(1.0 + pad));
  vec2 o = max(max(-uv, uv - 1.0), vec2(0.0));
  float d = clamp(length(o) / pad, 0.0, 1.0);
  gl_FragColor = vec4(texture2D(map, uv, d * lodMax).rgb, 1.0);
}`;

const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);

/** Vertex coordinates (normalised image units): dense in [-1,1], medium to P, geometric out to M. */
function extAxis(nInner, P, M) {
  const pos = [];
  const step = 2 / (nInner - 1);
  for (let x = 1 + 2 * step; x < P - 1e-6; x += 2 * step) pos.push(x);
  const Mm = Math.max(M, P * 1.01);
  for (let i = 0; i < 14; i++) pos.push(P * Math.pow(Mm / P, i / 13));
  const inner = [];
  for (let i = 0; i < nInner; i++) inner.push(-1 + i * step);
  return Float32Array.from([...pos.slice().reverse().map((v) => -v), ...inner, ...pos]);
}

/** Depth sampler with the same mirror + blur extension as the texture. */
function makeSampler(map, w, h, pad) {
  const blur = gaussian(map, w, h, 0.06 * Math.max(w, h));
  const refl = (t) => (t < 0 ? -t : t > 1 ? 2 - t : t);
  const bil = (m, u, v) => {
    const x = u * (w - 1), y = v * (h - 1);
    const x0 = clamp(Math.floor(x), 0, w - 2), y0 = clamp(Math.floor(y), 0, h - 2);
    const tx = clamp(x - x0, 0, 1), ty = clamp(y - y0, 0, 1);
    const i = y0 * w + x0;
    const a = m[i] + (m[i + 1] - m[i]) * tx;
    const b = m[i + w] + (m[i + w + 1] - m[i + w]) * tx;
    return a + (b - a) * ty;
  };
  return (u, v) => {
    u = clamp(u, -pad, 1 + pad);
    v = clamp(v, -pad, 1 + pad);
    const ox = Math.max(-u, u - 1, 0), oy = Math.max(-v, v - 1, 0);
    const a = Math.min(1, Math.hypot(ox, oy) / pad);
    const uu = refl(u), vv = refl(v);
    const s = bil(map, uu, vv);
    return a > 0 ? s + (bil(blur, uu, vv) - s) * a : s;
  };
}

export class WindowScene {
  constructor(renderer, kind) {
    this.renderer = renderer;
    this.scene = new THREE.Scene();
    this.maxTex = Math.min(renderer.capabilities.maxTextureSize, kind === 'phone' ? 2048 : 4096);
    this.aniso = renderer.capabilities.getMaxAnisotropy();
    this.ready = false;
    this.layers = true;
    this.meshes = [];
  }

  _texture(canvas) {
    const t = new THREE.CanvasTexture(canvas);
    t.flipY = false;                                   // v = 0 is the top row
    t.wrapS = t.wrapT = THREE.MirroredRepeatWrapping;
    t.minFilter = THREE.LinearMipmapLinearFilter;
    t.magFilter = THREE.LinearFilter;
    t.generateMipmaps = true;
    t.anisotropy = this.aniso;
    t.needsUpdate = true;
    return t;
  }

  _material(tex, pad) {
    const lodMax = Math.max(1, Math.log2(Math.max(tex.image.width, tex.image.height)) - 2);
    return new THREE.ShaderMaterial({
      uniforms: { map: { value: tex }, pad: { value: pad }, lodMax: { value: lodMax } },
      vertexShader: VERT,
      fragmentShader: FRAG,
      side: THREE.DoubleSide,
    });
  }

  /** img: decoded image; near: {data, w, h} nearness in [0,1] (1 = near). */
  setImage(img, near) {
    this._disposeTextures();
    this.aspect = (img.naturalWidth || img.width) / (img.naturalHeight || img.height);
    const { w, h, data } = near;
    const fg = drawToCanvas(img, this.maxTex);

    // background layer colours: original photo + depth-aware fill behind occluders
    const { nbg, fill, alpha } = buildLayers(data, imageRGB(img, w, h), w, h, TEAR);
    const fc = document.createElement('canvas');
    fc.width = w;
    fc.height = h;
    const fctx = fc.getContext('2d');
    const id = fctx.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      id.data[i * 4] = fill[i * 3] * 255;
      id.data[i * 4 + 1] = fill[i * 3 + 1] * 255;
      id.data[i * 4 + 2] = fill[i * 3 + 2] * 255;
      id.data[i * 4 + 3] = clamp(alpha[i], 0, 1) * 255;
    }
    fctx.putImageData(id, 0, 0);
    const bg = document.createElement('canvas');
    bg.width = fg.width;
    bg.height = fg.height;
    const bctx = bg.getContext('2d');
    bctx.drawImage(fg, 0, 0);
    bctx.imageSmoothingQuality = 'high';
    bctx.drawImage(fc, 0, 0, bg.width, bg.height);

    this.texFg = this._texture(fg);
    this.texBg = this._texture(bg);
    this.nFg = data;
    this.nBg = nbg;
    this.nw = w;
    this.nh = h;
    this.ready = true;
  }

  /**
   * p: {W, H, viewDist, nearCm, farCm, overscan, pad, meshRes, limits: {x, y, zMin}}
   * Every vertex lies on its ray from the nominal eye (0, 0, viewDist): the photo is pixel-exact from
   * there; nearness is linear in 1/distance between nearCm and farCm behind the glass.
   */
  build(p) {
    if (!this.ready) return;
    this._disposeMeshes();
    const P = 1 + 2 * p.pad;
    const Z0 = p.viewDist;
    const tx = (p.overscan * Math.max(p.W / 2, (p.H / 2) * this.aspect)) / Z0;   // "cover" fit
    const ty = tx / this.aspect;
    const Mx = ((p.W / 2 + p.limits.x) / p.limits.zMin / tx) * 1.15 + 0.5;       // worst-case ray angle
    const My = ((p.H / 2 + p.limits.y) / p.limits.zMin / ty) * 1.15 + 0.5;
    const gx = p.meshRes, gy = Math.max(2, Math.round(gx / this.aspect));
    const xs = extAxis(gx, P, Mx), ys = extAxis(gy, P, My).reverse();           // ys: top -> bottom
    const nx = xs.length, ny = ys.length, N = nx * ny;

    const sig = (0.5 * this.nw) / gx;                                            // ~cell size
    const sFg = makeSampler(gaussian(this.nFg, this.nw, this.nh, sig), this.nw, this.nh, p.pad);
    const sBg = makeSampler(gaussian(this.nBg, this.nw, this.nh, sig), this.nw, this.nh, p.pad);

    const posF = new Float32Array(N * 3), posB = new Float32Array(N * 3), uv = new Float32Array(N * 2);
    const dF = new Float32Array(N), inner = new Uint8Array(N);
    const Rn = Z0 + p.nearCm, Rfar = Z0 + p.farCm;
    for (let j = 0; j < ny; j++) {
      const yn = ys[j], yc = clamp(yn, -P, P), v = (1 - yc) / 2;
      for (let i = 0; i < nx; i++) {
        const k = j * nx + i, xn = xs[i], xc = clamp(xn, -P, P), u = (xc + 1) / 2;
        uv[k * 2] = u;
        uv[k * 2 + 1] = v;
        const df = sFg(u, v), db = sBg(u, v);
        dF[k] = df;
        const RF = 1 / (df / Rn + (1 - df) / Rfar);
        const RB = 1.004 / (db / Rn + (1 - db) / Rfar);          // background slightly behind
        posF[k * 3] = xn * tx * RF; posF[k * 3 + 1] = yn * ty * RF; posF[k * 3 + 2] = Z0 - RF;
        posB[k * 3] = xn * tx * RB; posB[k * 3 + 1] = yn * ty * RB; posB[k * 3 + 2] = Z0 - RB;
        inner[k] = Math.abs(xn) <= 1.0001 && Math.abs(yn) <= 1.0001 ? 1 : 0;
      }
    }

    const cells = (nx - 1) * (ny - 1);
    const full = new Uint32Array(cells * 6), torn = new Uint32Array(cells * 6);
    let nf = 0, nt = 0;
    const thr = TEAR * 0.5;
    const range3 = (a, b, c) => Math.max(dF[a], dF[b], dF[c]) - Math.min(dF[a], dF[b], dF[c]);
    for (let j = 0; j < ny - 1; j++) {
      for (let i = 0; i < nx - 1; i++) {
        const a = j * nx + i, b = a + 1, c = a + nx, d = c + 1;
        full[nf++] = a; full[nf++] = c; full[nf++] = b;
        full[nf++] = b; full[nf++] = c; full[nf++] = d;
        const inside = inner[a] && inner[d];                       // tear only inside the real photo
        if (!inside || range3(a, c, b) <= thr) { torn[nt++] = a; torn[nt++] = c; torn[nt++] = b; }
        if (!inside || range3(b, c, d) <= thr) { torn[nt++] = b; torn[nt++] = c; torn[nt++] = d; }
      }
    }

    const uvAttr = new THREE.BufferAttribute(uv, 2);
    const fgPos = new THREE.BufferAttribute(posF, 3);
    const mk = (pos, index, count, tex) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', pos);
      g.setAttribute('uv', uvAttr);
      g.setIndex(new THREE.BufferAttribute(index.subarray(0, count), 1));
      const m = new THREE.Mesh(g, this._material(tex, p.pad));
      m.frustumCulled = false;
      this.scene.add(m);
      this.meshes.push(m);
      return m;
    };
    this.bgMesh = mk(new THREE.BufferAttribute(posB, 3), full, nf, this.texBg);
    this.fgTorn = mk(fgPos, torn, nt, this.texFg);
    this.fgFull = mk(fgPos, full, nf, this.texFg);
    this.setLayers(this.layers);
  }

  setLayers(on) {
    this.layers = on;
    if (!this.bgMesh) return;
    this.bgMesh.visible = on;
    this.fgTorn.visible = on;
    this.fgFull.visible = !on;
  }

  _disposeMeshes() {
    for (const m of this.meshes) {
      this.scene.remove(m);
      m.geometry.dispose();
      m.material.dispose();
    }
    this.meshes = [];
    this.bgMesh = this.fgTorn = this.fgFull = null;
  }

  _disposeTextures() {
    this._disposeMeshes();
    if (this.texFg) this.texFg.dispose();
    if (this.texBg) this.texBg.dispose();
    this.texFg = this.texBg = null;
  }
}
