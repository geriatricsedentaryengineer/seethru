"""Head tracker thread: webcam pixels -> raw metric eye positions in screen coordinates (cm).

Screen coordinates: origin = physical screen centre, +x right, +y up, +z towards the viewer.
"""
import math
import threading
import time

import cv2
import numpy as np

from .face import RIGID


class HeadTracker:
    def __init__(self, cam, face, args, screen_h_cm):
        self.cam, self.face, self.args = cam, face, args
        self.f = args.focal_px
        self.cam_y = args.cam_offset_cm if args.cam_offset_cm is not None else screen_h_cm / 2 + 1.0
        self.cam_z = args.cam_z_cm
        ph = math.radians(args.cam_pitch_deg)
        self.cp, self.sp = math.cos(ph), math.sin(ph)
        self.ratio_sum, self.ratio_n = 0.0, 0          # rigid-RMS / IPD-span, learned once
        self.lock = threading.Lock()
        self.pending = []
        self.raw_z = []
        self.debug = False
        self.thumb = None
        self.fps = 0.0
        self.running = True
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _measure(self, r, w, h):
        if self.f is None:
            self.f = (w / 2.0) / math.tan(math.radians(self.args.hfov) / 2.0)
        if "lm" in r:
            lm = r["lm"]
            # eye centres from corners (irises jump with gaze/saccades; corners only move with the head)
            L, R = (lm[33] + lm[133]) * 0.5, (lm[362] + lm[263]) * 0.5
            eyes = np.stack([L[:2], R[:2]])
            # distance from the RMS 3-D spread of many rigid landmarks (low noise, yaw/roll invariant),
            # metrically scaled by the inter-pupillary distance
            P = lm[RIGID]
            rms = float(np.sqrt(np.mean(np.sum((P - P.mean(0)) ** 2, 1))))
            ipd_span = (float(np.linalg.norm(lm[468] - lm[473])) if lm.shape[0] >= 478
                        else float(np.linalg.norm(L - R)))
            if self.ratio_n < 120:
                self.ratio_sum += rms / max(ipd_span, 1e-3)
                self.ratio_n += 1
            span = rms / (self.ratio_sum / self.ratio_n)              # low-noise equivalent IPD span
            real = self.args.ipd_cm
        else:
            eyes, span, real = r["eyes"], r["scale"], self.args.face_width_cm
        zc = self.f * real / max(span, 1e-3)
        out = []
        for u, v in eyes:
            xc, yc = (u - w / 2.0) * zc / self.f, (v - h / 2.0) * zc / self.f
            X = xc if self.args.flip else -xc                         # camera faces the viewer -> mirror
            Y, Z = -yc, zc
            Y, Z = Y * self.cp - Z * self.sp, Y * self.sp + Z * self.cp   # camera pitch (down = +)
            out.append((X, Y + self.cam_y, Z + self.cam_z))
        out = np.array(out)
        if out[0, 0] > out[1, 0]:
            out = out[::-1]                                           # row 0 = viewer's left eye
        return 0.5 * (out[0] + out[1]), 0.5 * (out[1] - out[0]), eyes

    def _run(self):
        seq, n, t0 = -1, 0, time.perf_counter()
        while self.running:
            frame, ts, s = self.cam.wait_new(seq)
            if frame is None or s == seq:
                continue
            seq = s
            h, w = frame.shape[:2]
            r = self.face.process(frame, ts)
            m = None
            if r is not None:
                c, half, eyes = self._measure(r, w, h)
                m = (c, half, ts)
                with self.lock:
                    self.pending.append(m)
                    self.pending = self.pending[-8:]
                    self.raw_z = (self.raw_z + [c[2]])[-30:]
            if self.debug:
                th = cv2.resize(frame, (256, 192), interpolation=cv2.INTER_AREA)
                if m is not None:
                    for q in eyes:
                        cv2.circle(th, (int(q[0] * 256 / w), int(q[1] * 192 / h)), 3, (0, 255, 0), -1)
                    cv2.putText(th, f"x{m[0][0]:+.1f} y{m[0][1]:+.1f} z{m[0][2]:.1f}", (4, 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                self.thumb = np.ascontiguousarray(cv2.cvtColor(th, cv2.COLOR_BGR2RGB))
            n += 1
            now = time.perf_counter()
            if now - t0 >= 1.0:
                self.fps, n, t0 = n / (now - t0), 0, now

    def drain(self):
        """All measurements since the last call: list of (centre_xyz, half_ipd_vec, timestamp)."""
        with self.lock:
            out, self.pending = self.pending, []
        return out

    def calibrate(self, true_dist_cm):
        """You sit at a measured eye-screen distance; IPD is known -> solve the camera focal length."""
        with self.lock:
            if len(self.raw_z) < 10 or self.f is None:
                print("[calib] no face visible")
                return False
            z = float(np.median(self.raw_z)) - self.cam_z
            self.f *= (true_dist_cm - self.cam_z) / max(z, 1e-3)
            self.raw_z, self.pending = [], []
        print(f"[calib] focal = {self.f:.1f}px   (reuse with --focal-px {self.f:.1f})")
        return True

    def stop(self):
        self.running = False
        self.th.join(timeout=1.0)
