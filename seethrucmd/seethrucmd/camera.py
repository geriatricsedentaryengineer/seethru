"""Webcam grabber that always holds only the newest frame (no buffering latency)."""
import sys
import threading
import time

import cv2


class Camera:
    def __init__(self, index, width, height, fps, latency_s):
        api = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, api)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {index}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.latency_s = latency_s
        self.frame, self.ts, self.seq = None, 0.0, 0
        self.running = True
        self.cond = threading.Condition()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        while self.running:
            ok, f = self.cap.read()
            t = time.perf_counter() - self.latency_s      # approx. exposure time
            if not ok:
                time.sleep(0.005)
                continue
            with self.cond:
                self.frame, self.ts, self.seq = f, t, self.seq + 1
                self.cond.notify_all()

    def wait_new(self, last_seq, timeout=0.5):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq or not self.running, timeout)
            return self.frame, self.ts, self.seq

    def stop(self):
        self.running = False
        with self.cond:
            self.cond.notify_all()
        self.th.join(timeout=1.0)
        self.cap.release()
