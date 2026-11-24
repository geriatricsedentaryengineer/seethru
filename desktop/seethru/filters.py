"""Constant-velocity Kalman filter used to smooth and extrapolate the head position."""
import numpy as np


class CVKalman:
    """Independent per-axis constant-velocity Kalman filter (white-noise acceleration model).

    update() is called at camera rate with timestamped measurements; predict() is called at render
    rate and extrapolates the state to any time -> continuous, judder-free motion between camera frames
    and latency compensation without amplifying derivative noise.
    """

    def __init__(self, sigma_a, gate=5.0, max_horizon=0.1):
        self.sa2 = np.asarray(sigma_a, np.float64) ** 2
        self.gate2 = gate * gate
        self.max_h = max_horizon
        self.reset()

    def reset(self):
        self.x = self.v = self.P = self.t = None
        self.bad = 0

    def update(self, z, r, t):
        z, r = np.asarray(z, np.float64), np.asarray(r, np.float64)
        if self.x is None or t - self.t > 0.5:
            self.x, self.v, self.t, self.bad = z.copy(), np.zeros_like(z), t, 0
            self.P = np.zeros((z.size, 2, 2))
            self.P[:, 0, 0], self.P[:, 1, 1] = r, 30.0 ** 2
            return
        dt = max(t - self.t, 1e-3)
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        P = F @ self.P @ F.T + self.sa2[:, None, None] * Q
        x = self.x + self.v * dt
        S = P[:, 0, 0] + r
        y = z - x
        if np.any(y * y / S > self.gate2):           # outlier (mis-detection) gating
            self.bad += 1
            if self.bad >= 3:                         # persistent -> real jump / re-acquisition
                self.reset()
                self.update(z, r, t)
            return
        self.bad = 0
        k0, k1 = P[:, 0, 0] / S, P[:, 1, 0] / S
        self.x = x + k0 * y
        self.v = self.v + k1 * y
        Pn = np.empty_like(P)
        Pn[:, 0, 0] = (1 - k0) * P[:, 0, 0]
        Pn[:, 0, 1] = (1 - k0) * P[:, 0, 1]
        Pn[:, 1, 0] = P[:, 1, 0] - k1 * P[:, 0, 0]
        Pn[:, 1, 1] = P[:, 1, 1] - k1 * P[:, 0, 1]
        self.P, self.t = Pn, t

    def predict(self, t):
        if self.x is None:
            return None
        return self.x + self.v * float(np.clip(t - self.t, 0.0, self.max_h))
