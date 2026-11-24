// Device presets, persisted settings and physical screen geometry (all lengths in cm).

const KEY = 'seethru.settings.v1';

export function deviceKind() {
  const coarse = matchMedia('(pointer: coarse)').matches;
  const short = Math.min(screen.width, screen.height);
  if (coarse && short < 600) return 'phone';
  if (coarse && short < 1100) return 'tablet';
  return 'desktop';
}

const PRESETS = {
  phone:   { diagIn: 6.3,  viewDist: 35, calibDist: 35, dfov: 80, camOffsetCm: 0.6, meshRes: 224 },
  tablet:  { diagIn: 11,   viewDist: 45, calibDist: 45, dfov: 80, camOffsetCm: 1.0, meshRes: 288 },
  desktop: { diagIn: 15.6, viewDist: 60, calibDist: 60, dfov: 72, camOffsetCm: 0.8, meshRes: 384 },
};

const COMMON = {
  ipdCm: 6.3,       // inter-pupillary distance: sets the metric scale of head tracking
  fNorm: null,      // calibrated focal length / video diagonal (null = use dfov)
  depth: 6,         // 1..10 -> nearest scene point distance behind the glass
  smooth: 0,        // log2 smoothing factor
  overscan: 1.3,
  eye: 'center',
  flip: false,
  showCam: false,
  layers: true,
  predict: true,
  predictMs: 16,
};

function storageGet(k) {
  try { return localStorage.getItem(k); } catch { return null; }
}
function storageSet(k, v) {
  try { localStorage.setItem(k, v); } catch { /* private mode etc. */ }
}

export function loadSettings(kind) {
  const s = { ...COMMON, ...PRESETS[kind] };
  try { Object.assign(s, JSON.parse(storageGet(`${KEY}.${kind}`) || '{}')); } catch { /* ignore */ }
  return s;
}

export function saveSettings(kind, s) {
  storageSet(`${KEY}.${kind}`, JSON.stringify(s));
}

export function resetSettings(kind) {
  try { localStorage.removeItem(`${KEY}.${kind}`); } catch { /* ignore */ }
  return loadSettings(kind);
}

// Depth slider (1..10) -> nearest scene point behind the glass (cm). Higher = closer = stronger 3D.
export const nearCmFromDepth = (d) => 600 / Math.pow(1.6, d);

export function orientationAngle() {
  let a = screen.orientation && typeof screen.orientation.angle === 'number' ? screen.orientation.angle : window.orientation;
  a = Number(a) || 0;
  return ((a % 360) + 360) % 360;
}

/**
 * Physical layout of the display in screen-centred cm (+x right, +y up):
 *   W, H   size of the viewport (the "window" we render into)
 *   off    viewport centre relative to the physical screen centre
 *   cam    front camera position (moves around the bezel when a phone is rotated)
 */
export function screenGeometry(s, kind) {
  const angle = kind === 'desktop' ? 0 : orientationAngle();
  const landscape = angle === 90 || angle === 270;
  let sw = screen.width, sh = screen.height;
  if (kind !== 'desktop') {
    if (landscape && sh > sw) [sw, sh] = [sh, sw];          // iOS reports portrait dimensions
    if (!landscape && kind === 'phone' && sw > sh) [sw, sh] = [sh, sw];
  }
  const cmPerPx = (s.diagIn * 2.54) / Math.hypot(sw, sh);
  const vw = window.innerWidth, vh = window.innerHeight;

  let ox = 0, oy = 0;
  if (kind === 'desktop') {
    const bx = Math.max(0, (window.outerWidth - vw) / 2);
    const by = Math.max(0, window.outerHeight - vh - bx);
    const availTop = screen.availTop || 0;
    const menuBar = availTop > 0 ? screen.height - screen.availHeight : 0;
    const left = (window.screenX - (screen.availLeft || 0)) + bx;
    const top = (window.screenY - availTop) + menuBar + by;
    ox = left + vw / 2 - sw / 2;
    oy = top + vh / 2 - sh / 2;
    if (!Number.isFinite(ox) || Math.abs(ox) > sw / 2) ox = 0;
    if (!Number.isFinite(oy) || Math.abs(oy) > sh / 2) oy = 0;
  } else {
    const top = Math.max(0, sh - vh) / 2;                  // browser bars: split the difference
    oy = top + vh / 2 - sh / 2;
  }

  const Wcm = sw * cmPerPx, Hcm = sh * cmPerPx, off = s.camOffsetCm;
  let cam = [0, Hcm / 2 + off];                             // camera above the top edge
  if (angle === 90) cam = [-(Wcm / 2 + off), 0];            // rotated counter-clockwise: camera left
  else if (angle === 270) cam = [Wcm / 2 + off, 0];
  else if (angle === 180) cam = [0, -(Hcm / 2 + off)];

  return { W: vw * cmPerPx, H: vh * cmPerPx, off: [ox * cmPerPx, -oy * cmPerPx], cam, cmPerPx };
}
