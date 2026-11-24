// SeeThru — head-tracked "window" for any image. App wiring: UI, image loading, tracking -> render.

import * as THREE from 'three';
import { CVKalman } from './kalman.js';
import { HeadTracker } from './tracker.js';
import { WindowScene } from './scene.js';
import { loadImage, loadDepthPNG, estimateDepth, nearnessFromDisparity, depthToPNGBlob } from './depth.js';
import { resample } from './imageproc.js';
import { deviceKind, loadSettings, saveSettings, resetSettings, screenGeometry, nearCmFromDepth } from './settings.js';

// ---- configuration -------------------------------------------------------------------------------
const DEFAULT_IMAGE = 'stadium.jpg';        // shipped in the repository root
const DEFAULT_DEPTH = 'stadium.depth.png';  // optional precomputed depth (instant start)
const WORK_RES = 512;                       // depth processing width
const FAR_CM = 6000;                        // sky distance behind the glass
const LIMITS = { x: 80, y: 60, zMin: 12 };  // eye volume with guaranteed full coverage (cm)

const $ = (id) => document.getElementById(id);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const kind = deviceKind();
let S = loadSettings(kind);

// ---- renderer ------------------------------------------------------------------------------------
let renderer;
try {
  renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
} catch (e) {
  $('introText').textContent = 'Sorry — this browser does not support WebGL 2, which SeeThru needs.';
  $('startCam').hidden = true;
  $('startPointer').hidden = true;
  throw e;
}
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setClearColor(0x000000, 1);
renderer.domElement.id = 'view';
document.body.prepend(renderer.domElement);

const camera = new THREE.Camera();
const world = new WindowScene(renderer, kind);
world.layers = S.layers;
let geom = screenGeometry(S, kind);

// ---- state ---------------------------------------------------------------------------------------
let mode = 'attract';          // 'attract' (intro animation) | 'camera' | 'pointer'
let tracker = null;
const kf = new CVKalman([250, 250, 120]);
let half = null;
const eye = new THREE.Vector3(0, 0, S.viewDist);
const target = new THREE.Vector3(0, 0, S.viewDist);
let current = { img: null, near: null, name: 'stadium' };
let loadToken = 0;
let lastObjectUrl = null;

// ---- status messages -----------------------------------------------------------------------------
let statusTimer = 0;
function status(msg, ms = 0) {
  const el = $('status');
  el.textContent = msg;
  el.classList.toggle('show', !!msg);
  clearTimeout(statusTimer);
  if (ms) statusTimer = setTimeout(() => el.classList.remove('show'), ms);
}

// ---- scene building ------------------------------------------------------------------------------
function sceneParams() {
  return {
    W: geom.W, H: geom.H, viewDist: S.viewDist, nearCm: nearCmFromDepth(S.depth), farCm: FAR_CM,
    overscan: S.overscan, pad: 0.5, meshRes: S.meshRes, limits: LIMITS,
  };
}

let rebuildTimer = 0;
function scheduleRebuild(delay = 120) {
  clearTimeout(rebuildTimer);
  rebuildTimer = setTimeout(() => world.build(sceneParams()), delay);
}

function workSize(img) {
  const aspect = img.naturalWidth / img.naturalHeight;
  return [WORK_RES, Math.max(2, Math.round(WORK_RES / aspect))];
}

function applyNear(img, near, name, token) {
  if (token !== loadToken) return;
  current = { img, near, name };
  world.setImage(img, near);
  world.build(sceneParams());
}

function onDepthProgress(p) {
  if (!p) return;
  if (p.status === 'progress' && typeof p.progress === 'number' && /onnx/.test(p.file || '')) {
    status(`Downloading depth model (first time only)… ${Math.round(p.progress)}%`);
  } else if (p.status === 'running') {
    status('Estimating depth…');
  }
}

async function openImage(img, name, depthUrl) {
  const token = ++loadToken;
  const [w, h] = workSize(img);
  applyNear(img, { data: new Float32Array(w * h), w, h }, name, token);   // flat preview immediately

  if (depthUrl) {
    const png = await loadDepthPNG(depthUrl);
    if (token !== loadToken) return;
    if (png) {
      applyNear(img, { data: resample(png.data, png.w, png.h, w, h, 1), w, h }, name, token);
      return;
    }
  }
  try {
    status('Preparing depth model…');
    const disp = await estimateDepth(img, onDepthProgress);
    if (token !== loadToken) return;
    const near = nearnessFromDisparity(resample(disp.data, disp.w, disp.h, w, h, 1), w, h);
    applyNear(img, { data: near, w, h }, name, token);
    status('3D ready — move your head', 2500);
  } catch (e) {
    console.error(e);
    if (token === loadToken) status('Could not estimate depth — showing a flat picture.', 6000);
  }
}

async function loadDefault() {
  let img;
  try {
    img = await loadImage(DEFAULT_IMAGE);
  } catch {
    status(`Add ${DEFAULT_IMAGE} to the repository, or open your own image with 🖼`, 8000);
    return;
  }
  await openImage(img, 'stadium', DEFAULT_DEPTH);
}

async function openFile(file) {
  if (!file || !file.type.startsWith('image/')) return;
  if (lastObjectUrl) URL.revokeObjectURL(lastObjectUrl);
  lastObjectUrl = URL.createObjectURL(file);
  try {
    const img = await loadImage(lastObjectUrl);
    await openImage(img, file.name.replace(/\.[^.]+$/, ''), null);
  } catch (e) {
    status('Could not open that image.', 4000);
  }
}

// ---- off-axis projection (Kooima 2008): frustum through the physical window rectangle -------------
function setOffAxis(e, W, H, near = 1, far = 2e5) {
  const s = near / e.z;
  camera.position.copy(e);
  camera.updateMatrixWorld(true);
  camera.projectionMatrix.makePerspective((-W / 2 - e.x) * s, (W / 2 - e.x) * s,
    (H / 2 - e.y) * s, (-H / 2 - e.y) * s, near, far);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}

// ---- start modes ---------------------------------------------------------------------------------
let wakeLock = null;
async function requestWakeLock() {
  try { wakeLock = await navigator.wakeLock?.request('screen'); } catch { /* optional */ }
}
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible' && mode !== 'attract') requestWakeLock();
});

function leaveIntro() {
  $('intro').hidden = true;
  $('hud').hidden = false;
}

async function startCamera() {
  leaveIntro();
  status('Starting camera…');
  try {
    tracker = new HeadTracker(S, () => geom, $('camPreview'));
    await tracker.start();
    mode = 'camera';
    kf.reset();
    half = null;
    $('camPreview').hidden = !S.showCam;
    status('Move your head. Close one eye for the full effect.', 4000);
    requestWakeLock();
  } catch (e) {
    console.error(e);
    tracker = null;
    status(`Camera unavailable (${e.message || e.name}). Drag or tilt to look around.`, 6000);
    startPointer(true);
  }
}

let oriBase = null;
function onOrientation(e) {
  if (mode !== 'pointer' || e.beta == null || e.gamma == null) return;
  if (!oriBase) oriBase = { b: e.beta, g: e.gamma };
  const db = (clamp(e.beta - oriBase.b, -40, 40) * Math.PI) / 180;
  const dg = (clamp(e.gamma - oriBase.g, -40, 40) * Math.PI) / 180;
  target.x = Math.sin(dg) * S.viewDist;
  target.y = -Math.sin(db) * S.viewDist;
}

async function startPointer(fromFailure = false) {
  leaveIntro();
  mode = 'pointer';
  target.set(0, 0, S.viewDist);
  if (!fromFailure) status(kind === 'desktop' ? 'Move the mouse; scroll to move closer.' : 'Drag or tilt your device.', 4000);
  if (kind !== 'desktop' && 'DeviceOrientationEvent' in window) {
    try {
      if (typeof DeviceOrientationEvent.requestPermission === 'function') {
        await DeviceOrientationEvent.requestPermission();
      }
      window.addEventListener('deviceorientation', onOrientation);
    } catch { /* tilt not available; drag still works */ }
  }
  requestWakeLock();
}

// ---- pointer / touch control (no-camera mode) ----------------------------------------------------
const pointers = new Map();
let pinchStart = null;
const view = renderer.domElement;
view.addEventListener('pointerdown', (e) => {
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    pinchStart = { d: Math.hypot(a.x - b.x, a.y - b.y), z: target.z };
  }
});
const endPointer = (e) => {
  pointers.delete(e.pointerId);
  if (pointers.size < 2) pinchStart = null;
};
view.addEventListener('pointerup', endPointer);
view.addEventListener('pointercancel', endPointer);
view.addEventListener('pointermove', (e) => {
  if (pointers.has(e.pointerId)) pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (mode !== 'pointer') return;
  if (pinchStart && pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    const d = Math.hypot(a.x - b.x, a.y - b.y);
    target.z = clamp((pinchStart.z * pinchStart.d) / Math.max(d, 1), LIMITS.zMin, 200);
    return;
  }
  if (e.pointerType !== 'mouse' && !pointers.has(e.pointerId)) return;
  const rx = Math.max(geom.W / 2 + 12, 20), ry = Math.max(geom.H / 2 + 8, 15);
  target.x = (e.clientX / window.innerWidth - 0.5) * 2 * rx;
  target.y = -(e.clientY / window.innerHeight - 0.5) * 2 * ry;
});
view.addEventListener('wheel', (e) => {
  if (mode !== 'pointer') return;
  e.preventDefault();
  target.z = clamp(target.z + e.deltaY * 0.05, LIMITS.zMin, 200);
}, { passive: false });

// ---- render loop ---------------------------------------------------------------------------------
let frames = 0, fpsT = performance.now(), renderFps = 0, lostSince = 0;

function frame() {
  requestAnimationFrame(frame);
  const tms = performance.now(), now = tms / 1000;

  if (mode === 'camera' && tracker) {
    const k2 = Math.pow(2, S.smooth) ** 2;
    for (const m of tracker.drain()) {
      const zr = Math.max(m.c[2], 10) / 60;
      const rxy = 0.0625 * zr * zr * k2;                        // (0.25 cm)^2 at 60 cm
      const rz = (0.8 * zr * zr) ** 2 * k2;                     // depth noise grows ~ Z^2
      kf.update(m.c, [rxy, rxy, rz], m.t);
      half = half ? half.map((v, i) => v + 0.05 * (m.half[i] - v)) : m.half.slice();
    }
    if (kf.x && now - kf.t < 0.6) {
      const c = S.predict ? kf.predict(now + S.predictMs / 1000) : kf.x;
      let o = [0, 0, 0];
      if (half && S.eye !== 'center') o = S.eye === 'right' ? half : half.map((v) => -v);
      eye.set(c[0] + o[0] - geom.off[0], c[1] + o[1] - geom.off[1], c[2] + o[2]);
      lostSince = 0;
    } else {
      eye.lerp(target.set(0, 0, S.viewDist), 0.03);           // lost: glide back to the nominal seat
      if (!lostSince) lostSince = tms;
      if (tms - lostSince > 1500) status('Looking for your face…', 1200);
    }
  } else if (mode === 'pointer') {
    eye.lerp(target, 0.2);
  } else {
    // intro: gentle automatic "head motion" so the effect is visible immediately
    eye.set(Math.sin(now * 0.6) * Math.max(geom.W * 0.35, 6), Math.sin(now * 0.37) * Math.max(geom.H * 0.2, 4),
      S.viewDist * (1 + 0.12 * Math.sin(now * 0.23)));
  }

  eye.x = clamp(eye.x, -LIMITS.x, LIMITS.x);                    // coverage guarantee
  eye.y = clamp(eye.y, -LIMITS.y, LIMITS.y);
  eye.z = Math.max(eye.z, LIMITS.zMin);

  if (world.ready) {
    setOffAxis(eye, geom.W, geom.H);
    renderer.render(world.scene, camera);
  }

  frames++;
  if (tms - fpsT > 1000) {
    renderFps = (frames * 1000) / (tms - fpsT);
    frames = 0;
    fpsT = tms;
    if (!$('settings').hidden) {
      $('stats').textContent = `Render ${renderFps.toFixed(0)} fps · tracking ${tracker ? tracker.fps.toFixed(0) : '–'} fps · ` +
        `eye (${eye.x.toFixed(1)}, ${eye.y.toFixed(1)}, ${eye.z.toFixed(1)}) cm`;
    }
  }
}

// ---- geometry / resize ---------------------------------------------------------------------------
function refreshGeometry(force = false) {
  const g = screenGeometry(S, kind);
  const changed = force || Math.abs(g.W - geom.W) > 0.01 || Math.abs(g.H - geom.H) > 0.01;
  geom = g;
  if (changed) scheduleRebuild();
}
function onResize() {
  renderer.setSize(window.innerWidth, window.innerHeight);
  refreshGeometry();
}
window.addEventListener('resize', onResize);
window.addEventListener('orientationchange', () => setTimeout(onResize, 250));
if (screen.orientation) screen.orientation.addEventListener('change', () => setTimeout(onResize, 250));
setInterval(() => refreshGeometry(), 500);   // windowed desktop: the portal follows the window

// ---- settings UI ---------------------------------------------------------------------------------
const save = () => saveSettings(kind, S);
const UI = [
  { id: 'depth', type: 'range', fmt: (v) => `${nearCmFromDepth(v).toFixed(0)} cm`, after: () => scheduleRebuild() },
  { id: 'smooth', type: 'range', fmt: (v) => `×${Math.pow(2, v).toFixed(2)}` },
  { id: 'overscan', type: 'range', fmt: (v) => `${Number(v).toFixed(2)}×`, after: () => scheduleRebuild() },
  { id: 'eye', type: 'select' },
  { id: 'layers', type: 'check', after: () => world.setLayers(S.layers) },
  { id: 'predict', type: 'check' },
  { id: 'diagIn', type: 'number', after: () => refreshGeometry(true) },
  { id: 'ipdCm', type: 'number' },
  { id: 'camOffsetCm', type: 'number', after: () => refreshGeometry() },
  { id: 'dfov', type: 'number', after: () => { S.fNorm = null; } },
  { id: 'calibDist', type: 'number' },
  { id: 'flip', type: 'check', after: () => kf.reset() },
  { id: 'showCam', type: 'check', after: () => { $('camPreview').hidden = !(S.showCam && tracker); } },
];

function syncUI() {
  for (const c of UI) {
    const el = $(c.id);
    if (c.type === 'check') el.checked = !!S[c.id];
    else el.value = S[c.id];
    const out = $(`${c.id}Out`);
    if (out && c.fmt) out.textContent = c.fmt(S[c.id]);
  }
  $('calibState').textContent = S.fNorm ? 'Calibrated ✓.' : 'Not calibrated yet.';
}

for (const c of UI) {
  const el = $(c.id);
  const ev = c.type === 'range' ? 'input' : 'change';
  el.addEventListener(ev, () => {
    if (c.type === 'check') S[c.id] = el.checked;
    else if (c.type === 'select') S[c.id] = el.value;
    else {
      const v = parseFloat(el.value);
      if (!Number.isFinite(v)) return;
      S[c.id] = v;
    }
    if (c.after) c.after();
    save();
    syncUI();
  });
}

async function calibrate() {
  if (!tracker) {
    status('Start with the camera first.', 3000);
    return;
  }
  $('settings').hidden = true;
  for (let i = 3; i > 0; i--) {
    status(`Eyes at ${S.calibDist} cm from the screen — hold still… ${i}`);
    await sleep(800);
  }
  tracker.rawZ = [];
  await sleep(1200);
  const fNorm = tracker.calibrate(S.calibDist);
  if (fNorm) {
    S.fNorm = fNorm;
    save();
    kf.reset();
    syncUI();
    status('Calibrated ✓', 2500);
  } else {
    status('No face visible — try again.', 3000);
  }
}

async function saveDepth() {
  if (!current.near) return;
  const blob = await depthToPNGBlob(current.near);
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `${current.name}.depth.png`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

function toggleFullscreen() {
  const d = document;
  if (d.fullscreenElement || d.webkitFullscreenElement) {
    (d.exitFullscreen || d.webkitExitFullscreen).call(d);
  } else {
    const el = d.documentElement;
    const req = el.requestFullscreen || el.webkitRequestFullscreen;
    if (req) req.call(el).catch?.(() => {});
  }
}

// ---- wire up -------------------------------------------------------------------------------------
$('startCam').addEventListener('click', startCamera);
$('startPointer').addEventListener('click', () => startPointer(false));
$('openSettings').addEventListener('click', () => { syncUI(); $('settings').hidden = !$('settings').hidden; });
$('closeSettings').addEventListener('click', () => { $('settings').hidden = true; });
$('calibrate').addEventListener('click', calibrate);
$('saveDepth').addEventListener('click', saveDepth);
$('resetSettings').addEventListener('click', () => {
  const fresh = resetSettings(kind);
  for (const k of Object.keys(S)) delete S[k];
  Object.assign(S, fresh);                    // keep the same object (tracker holds a reference)
  world.setLayers(S.layers);
  kf.reset();
  syncUI();
  refreshGeometry(true);
});
$('file').addEventListener('change', (e) => openFile(e.target.files[0]));
if (!(document.fullscreenEnabled || document.webkitFullscreenEnabled)) $('fullscreen').hidden = true;
$('fullscreen').addEventListener('click', toggleFullscreen);

document.addEventListener('dragover', (e) => e.preventDefault());
document.addEventListener('drop', (e) => {
  e.preventDefault();
  openFile(e.dataTransfer.files[0]);
});

document.addEventListener('keydown', (e) => {
  if (e.target.matches('input, select')) return;
  if (e.key === 'f') toggleFullscreen();
  else if (e.key === 's') { syncUI(); $('settings').hidden = !$('settings').hidden; }
  else if (e.key === 'c') calibrate();
  else if (e.key === 'e') { S.eye = { center: 'left', left: 'right', right: 'center' }[S.eye]; save(); status(`Rendering for: ${S.eye}`, 1500); }
  else if (e.key === '[' || e.key === ']') {
    S.depth = clamp(S.depth + (e.key === ']' ? 0.5 : -0.5), 1, 10);
    save();
    scheduleRebuild();
    status(`Nearest object ${nearCmFromDepth(S.depth).toFixed(0)} cm behind the glass`, 1500);
  }
});

syncUI();
requestAnimationFrame(frame);
loadDefault();
