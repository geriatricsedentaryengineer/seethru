"""Monocular depth estimation (offline, once per image, cached next to the image)."""
import os

import cv2
import numpy as np

DA_IDS = {"da-large": "depth-anything/Depth-Anything-V2-Large-hf",
          "da-base": "depth-anything/Depth-Anything-V2-Base-hf",
          "da-small": "depth-anything/Depth-Anything-V2-Small-hf"}
DEPTH_ORDER = {"auto": ["da-base", "da-small", "midas"], "da-large": ["da-large", "da-base", "da-small", "midas"],
               "da-base": ["da-base"], "da-small": ["da-small"], "midas": ["midas"], "none": []}


class DepthEstimator:
    """Lazy-loads the first available model in DEPTH_ORDER[choice]; returns relative inverse depth."""

    def __init__(self, choice):
        self.choice, self.fn, self.name, self.tried = choice, None, None, False

    def _load(self):
        self.tried = True
        for key in DEPTH_ORDER[self.choice]:
            try:
                import torch
                mps = getattr(torch.backends, "mps", None)
                dev = "cuda" if torch.cuda.is_available() else ("mps" if mps and mps.is_available() else "cpu")
                if key.startswith("da-"):
                    from PIL import Image
                    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
                    proc = AutoImageProcessor.from_pretrained(DA_IDS[key])
                    net = AutoModelForDepthEstimation.from_pretrained(DA_IDS[key]).to(dev).eval()

                    def fn(rgb, proc=proc, net=net, dev=dev):
                        with torch.no_grad():
                            inp = proc(images=Image.fromarray(rgb), return_tensors="pt").to(dev)
                            return net(**inp).predicted_depth.squeeze().float().cpu().numpy()
                else:
                    net = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True).to(dev).eval()
                    tf = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True).small_transform

                    def fn(rgb, net=net, tf=tf, dev=dev):
                        with torch.no_grad():
                            return net(tf(rgb).to(dev)).squeeze().float().cpu().numpy()
                self.fn, self.name = fn, key
                print(f"[depth] using {key} on {dev}")
                return
            except Exception as e:  # noqa: BLE001
                print(f"[depth] {key} unavailable: {e.__class__.__name__}: {e}")
        print("[depth] no depth network -> flat picture behind the glass")

    def __call__(self, rgb, path):
        h, w = rgb.shape[:2]
        for key in DEPTH_ORDER[self.choice]:
            c = f"{path}.{key}.{w}x{h}.disp.npy"
            if os.path.exists(c):
                return np.load(c)
        if not self.tried:
            self._load()
        if self.fn is None:
            return None
        d = cv2.resize(self.fn(rgb).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        try:
            np.save(f"{path}.{self.name}.{w}x{h}.disp.npy", d)
        except OSError:
            pass
        return d


def normalise_disparity(disp):
    """Relative inverse depth -> 'nearness' in [0,1] (0 = farthest/sky, 1 = nearest), edge-preserving denoise."""
    lo, hi = np.percentile(disp, [1.0, 99.5])
    n = np.clip((disp - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    k = max(5, int(0.004 * max(n.shape)) | 1)
    return cv2.bilateralFilter(n, k, 0.08, k)
