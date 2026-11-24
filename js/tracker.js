// Webcam head tracker: MediaPipe Face Landmarker (in-browser, GPU) -> eye positions in screen cm.

const TASKS_VERSION = '0.10.14';
const TASKS_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VERSION}/vision_bundle.mjs`;
const WASM_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VERSION}/wasm`;
const MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

// Rigid landmarks: eye corners, nose bridge/ridge/base, forehead, temples, cheekbones.
// No mouth, jaw, brows or eyelids (they move with expression / blinking).
const RIGID = [33, 133, 362, 263, 168, 6, 197, 195, 5, 4, 1, 10, 151, 9, 8, 234, 454, 127, 356, 98, 327, 129, 358];

const dist3 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const mid3 = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];

export class HeadTracker {
  /**
   * @param settings live settings object (ipdCm, fNorm, dfov, flip, showCam)
   * @param getGeom  () => screen geometry (camera position in screen cm)
   * @param preview  optional canvas for the camera debug view
   */
  constructor(settings, getGeom, preview) {
    this.S = settings;
    this.getGeom = getGeom;
    this.preview = preview;
    this.pending = [];
    this.rawZ = [];
    this.ratioSum = 0;
    this.ratioN = 0;
    this.fps = 0;
    this.faceVisible = false;
    this.lastTs = 0;
    this.running = false;
    this._n = 0;
    this._t0 = performance.now();
  }

  async start() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('camera API unavailable (the page must be served over HTTPS)');
    }
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 60 } },
    });
    const v = document.createElement('video');
    v.setAttribute('playsinline', '');
    v.playsInline = true;
    v.muted = true;
    v.srcObject = this.stream;
    await v.play();
    this.video = v;

    const { FaceLandmarker, FilesetResolver } = await import(TASKS_URL);
    const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
    const make = (delegate) => FaceLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: MODEL_URL, delegate },
      runningMode: 'VIDEO',
      numFaces: 1,
      minFaceDetectionConfidence: 0.5,
      minFacePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
    try {
      this.landmarker = await make('GPU');
    } catch (e) {
      console.warn('GPU delegate unavailable, using CPU', e);
      this.landmarker = await make('CPU');
    }
    this.running = true;
    this._schedule();
  }

  stop() {
    this.running = false;
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
  }

  // Process every new camera frame exactly once.
  _schedule() {
    const v = this.video;
    if ('requestVideoFrameCallback' in v) {
      const cb = (_now, meta) => {
        if (!this.running) return;
        this._step(meta);
        v.requestVideoFrameCallback(cb);
      };
      v.requestVideoFrameCallback(cb);
    } else {
      let last = -1;
      const loop = () => {
        if (!this.running) return;
        if (v.currentTime !== last) {
          last = v.currentTime;
          this._step(null);
        }
        requestAnimationFrame(loop);
      };
      requestAnimationFrame(loop);
    }
  }

  _focal(vw, vh) {
    const diag = Math.hypot(vw, vh);
    if (this.S.fNorm) return this.S.fNorm * diag;
    return diag / 2 / Math.tan((this.S.dfov * Math.PI) / 360);
  }

  _step(meta) {
    const v = this.video, vw = v.videoWidth, vh = v.videoHeight;
    if (!vw || !vh) return;
    const now = performance.now();
    let tCap = now - 30;                                    // fallback camera latency estimate
    if (meta && meta.captureTime && meta.captureTime <= now && now - meta.captureTime < 250) tCap = meta.captureTime;
    let ts = Math.round(now);
    if (ts <= this.lastTs) ts = this.lastTs + 1;
    this.lastTs = ts;

    let res;
    try { res = this.landmarker.detectForVideo(v, ts); } catch (e) { return; }
    const lm = res && res.faceLandmarks && res.faceLandmarks[0];
    this.faceVisible = !!lm;
    let eyes = null;
    if (lm) {
      const m = this._measure(lm, vw, vh);
      m.t = tCap / 1000;
      eyes = m.eyesPx;
      this.pending.push(m);
      if (this.pending.length > 8) this.pending.shift();
      this.rawZ.push(m.c[2]);
      if (this.rawZ.length > 30) this.rawZ.shift();
    }
    this._n += 1;
    if (now - this._t0 >= 1000) {
      this.fps = (this._n * 1000) / (now - this._t0);
      this._n = 0;
      this._t0 = now;
    }
    if (this.S.showCam && this.preview) this._drawPreview(eyes, vw, vh);
  }

  _measure(lm, vw, vh) {
    const P = (i) => [lm[i].x * vw, lm[i].y * vh, lm[i].z * vw];
    // eye centres from the corners (irises jump with gaze; corners only move with the head)
    const L = mid3(P(33), P(133)), R = mid3(P(362), P(263));
    // distance from the RMS 3-D spread of many rigid points (low noise, yaw/roll invariant)
    const pts = RIGID.map(P);
    const c = [0, 0, 0];
    for (const p of pts) { c[0] += p[0]; c[1] += p[1]; c[2] += p[2]; }
    c[0] /= pts.length; c[1] /= pts.length; c[2] /= pts.length;
    let ss = 0;
    for (const p of pts) ss += (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2 + (p[2] - c[2]) ** 2;
    const rms = Math.sqrt(ss / pts.length);
    // metric scale from the inter-pupillary distance, learned once
    const ipd = lm.length >= 478 ? dist3(P(468), P(473)) : dist3(L, R);
    if (this.ratioN < 120) {
      this.ratioSum += rms / Math.max(ipd, 1e-3);
      this.ratioN += 1;
    }
    const span = rms / (this.ratioSum / this.ratioN);
    const f = this._focal(vw, vh);
    const zc = (f * this.S.ipdCm) / Math.max(span, 1e-3);
    const g = this.getGeom();
    const toWorld = (u, v) => {
      const xc = ((u - vw / 2) * zc) / f, yc = ((v - vh / 2) * zc) / f;
      return [(this.S.flip ? xc : -xc) + g.cam[0], -yc + g.cam[1], zc];  // camera faces the viewer
    };
    let a = toWorld(L[0], L[1]), b = toWorld(R[0], R[1]);
    if (a[0] > b[0]) [a, b] = [b, a];                                 // a = viewer's left eye
    return {
      c: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2],
      half: [(b[0] - a[0]) / 2, (b[1] - a[1]) / 2, (b[2] - a[2]) / 2],
      eyesPx: [L, R],
    };
  }

  drain() {
    const out = this.pending;
    this.pending = [];
    return out;
  }

  /** Viewer sits at a known distance; IPD is known -> solve the camera focal length. */
  calibrate(trueDistCm) {
    if (this.rawZ.length < 10 || !this.video) return null;
    const sorted = this.rawZ.slice().sort((x, y) => x - y);
    const med = sorted[sorted.length >> 1];
    const vw = this.video.videoWidth, vh = this.video.videoHeight;
    const f = this._focal(vw, vh) * (trueDistCm / Math.max(med, 1e-3));
    this.rawZ = [];
    this.pending = [];
    return f / Math.hypot(vw, vh);
  }

  _drawPreview(eyes, vw, vh) {
    const c = this.preview, ctx = c.getContext('2d');
    const w = c.width, h = Math.round((w * vh) / vw);
    if (c.height !== h) c.height = h;
    ctx.save();
    ctx.translate(w, 0);
    ctx.scale(-1, 1);                                                  // selfie view
    ctx.drawImage(this.video, 0, 0, w, h);
    if (eyes) {
      ctx.fillStyle = '#3f6';
      for (const e of eyes) {
        ctx.beginPath();
        ctx.arc((e[0] / vw) * w, (e[1] / vh) * h, 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
  }
}
