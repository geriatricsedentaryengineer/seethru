"""Face landmark backends: MediaPipe Face Mesh (primary) and OpenCV Haar cascade (fallback)."""
import os
import urllib.request

import cv2
import numpy as np

FACE_TASK_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                 "face_landmarker/float16/1/face_landmarker.task")

# Rigid face landmarks (MediaPipe 468 topology): eye corners, nose bridge/ridge/base, forehead, temples,
# cheekbones. Excludes mouth, jaw, eyebrows and eyelids (they move with expression / blinking).
RIGID = [33, 133, 362, 263, 168, 6, 197, 195, 5, 4, 1, 10, 151, 9, 8, 234, 454, 127, 356, 98, 327, 129, 358]


class MediaPipeFace:
    """Returns {"lm": (N,3) landmarks in pixel units (z scaled like x)}. Uses the legacy
    `solutions` API when present, otherwise the Tasks API (model auto-downloaded once)."""

    def __init__(self, cache_dir):
        import mediapipe as mp
        self.mp = mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self.mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False, max_num_faces=1, refine_landmarks=True,
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
            self.mode = "solutions"
        else:
            from mediapipe.tasks import python as mpt
            from mediapipe.tasks.python import vision
            path = os.path.join(cache_dir, "face_landmarker.task")
            if not os.path.exists(path):
                os.makedirs(cache_dir, exist_ok=True)
                print(f"[mediapipe] downloading face landmarker -> {path}")
                urllib.request.urlretrieve(FACE_TASK_URL, path)
            opts = vision.FaceLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=path),
                running_mode=vision.RunningMode.VIDEO, num_faces=1,
                min_face_detection_confidence=0.5, min_tracking_confidence=0.5)
            self.mesh = vision.FaceLandmarker.create_from_options(opts)
            self.mode = "tasks"
            self.last_ms = -1
        self.name = f"mediapipe-{self.mode}"

    def process(self, bgr, ts):
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.mode == "solutions":
            rgb.flags.writeable = False
            res = self.mesh.process(rgb)
            if not res.multi_face_landmarks:
                return None
            pts = res.multi_face_landmarks[0].landmark
        else:
            ms = max(int(ts * 1000.0), self.last_ms + 1)
            self.last_ms = ms
            res = self.mesh.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ms)
            if not res.face_landmarks:
                return None
            pts = res.face_landmarks[0]
        return {"lm": np.array([(p.x * w, p.y * h, p.z * w) for p in pts], np.float64)}


class HaarFace:
    """Fallback: returns {"eyes": (2,2) approx. eye pixels, "scale": face-box width px}."""

    def __init__(self):
        self.cc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.name = "opencv-haar"

    def process(self, bgr, ts):
        s = 0.5
        g = cv2.equalizeHist(cv2.cvtColor(cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                                          cv2.COLOR_BGR2GRAY))
        faces = self.cc.detectMultiScale(g, scaleFactor=1.1, minNeighbors=6, minSize=(30, 30))
        if len(faces) == 0:
            return None
        x, y, w, h = np.asarray(max(faces, key=lambda f: f[2] * f[3]), np.float64) / s
        ey = y + 0.4 * h
        return {"eyes": np.array([[x + 0.32 * w, ey], [x + 0.68 * w, ey]]), "scale": float(w)}


def create_face_backend(backend):
    face = None
    if backend in ("auto", "mediapipe"):
        try:
            face = MediaPipeFace(os.path.join(os.path.expanduser("~"), ".cache", "seethru"))
        except Exception as e:  # noqa: BLE001
            if backend == "mediapipe":
                raise
            print(f"[tracker] mediapipe unavailable ({e}); using Haar (noisier)")
    return face or HaarFace()
