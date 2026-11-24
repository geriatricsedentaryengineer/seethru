// Constant-velocity Kalman filter, independent per axis (white-noise acceleration model).
// update() at camera rate with timestamped measurements; predict() at render rate.

export class CVKalman {
  constructor(sigmaA, gate = 5, maxHorizon = 0.1) {
    this.sa2 = sigmaA.map((s) => s * s);
    this.gate2 = gate * gate;
    this.maxH = maxHorizon;
    this.reset();
  }

  reset() {
    this.x = null;
    this.v = null;
    this.P = null;
    this.t = null;
    this.bad = 0;
  }

  update(z, r, t) {
    const n = z.length;
    if (this.x === null || t - this.t > 0.5) {
      this.x = z.slice();
      this.v = new Array(n).fill(0);
      this.P = z.map((_, i) => [r[i], 0, 0, 900]); // p00 p01 p10 p11
      this.t = t;
      this.bad = 0;
      return;
    }
    const dt = Math.max(t - this.t, 1e-3);
    const dt2 = dt * dt, dt3 = dt2 * dt, dt4 = dt3 * dt;
    const pred = [];
    let outlier = false;
    for (let i = 0; i < n; i++) {
      const [p00, p01, p10, p11] = this.P[i];
      const q = this.sa2[i];
      const a00 = p00 + dt * (p10 + p01) + dt2 * p11 + q * dt4 / 4;
      const a01 = p01 + dt * p11 + q * dt3 / 2;
      const a10 = p10 + dt * p11 + q * dt3 / 2;
      const a11 = p11 + q * dt2;
      const x = this.x[i] + this.v[i] * dt;
      const S = a00 + r[i];
      const y = z[i] - x;
      if ((y * y) / S > this.gate2) outlier = true;
      pred.push({ a00, a01, a10, a11, x, S, y });
    }
    if (outlier) {                 // reject mis-detections; persistent -> genuine jump
      this.bad += 1;
      if (this.bad >= 3) {
        this.reset();
        this.update(z, r, t);
      }
      return;
    }
    this.bad = 0;
    for (let i = 0; i < n; i++) {
      const { a00, a01, a10, a11, x, S, y } = pred[i];
      const k0 = a00 / S, k1 = a10 / S;
      this.x[i] = x + k0 * y;
      this.v[i] = this.v[i] + k1 * y;
      this.P[i] = [(1 - k0) * a00, (1 - k0) * a01, a10 - k1 * a00, a11 - k1 * a01];
    }
    this.t = t;
  }

  predict(t) {
    if (this.x === null) return null;
    const h = Math.min(Math.max(t - this.t, 0), this.maxH);
    return this.x.map((x, i) => x + this.v[i] * h);
  }
}
