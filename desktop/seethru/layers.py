"""Image processing for the 3D scene: two-layer depth image and seamless border extension."""
import cv2
import numpy as np


def push_pull(img, wgt):
    """Multi-scale normalised convolution: fills holes from weighted neighbours (deterministic)."""
    num, den = img * wgt[..., None], wgt.copy()
    pyr = [(num, den)]
    while min(den.shape[:2]) > 4:
        num, den = cv2.pyrDown(num), cv2.pyrDown(den)
        pyr.append((num, den))
    col = pyr[-1][0] / np.maximum(pyr[-1][1], 1e-6)[..., None]
    for num, den in reversed(pyr[:-1]):
        up = cv2.resize(col, (den.shape[1], den.shape[0]), interpolation=cv2.INTER_LINEAR)
        c = num / np.maximum(den, 1e-6)[..., None]
        a = np.clip(den * 2.0, 0, 1)[..., None]
        col = c * a + up * (1 - a)
    return col


def build_layers(rgb, near, tear):
    """Background layer for disocclusions (cf. Shih et al. CVPR'20, Niklaus et al. 2019):
    depth pushed back by morphological erosion; colour filled only from far-side pixels."""
    h, w = near.shape
    s = min(1.0, 1024.0 / max(h, w))
    sw, sh = int(round(w * s)), int(round(h * s))
    n = cv2.resize(near, (sw, sh), interpolation=cv2.INTER_AREA)
    c = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    k = max(5, int(0.035 * max(sw, sh)) | 1)
    n_bg = cv2.erode(n, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n_bg = np.minimum(cv2.GaussianBlur(n_bg, (0, 0), k / 4.0), n)
    occl = ((n - n_bg) > tear).astype(np.uint8)
    hole = cv2.dilate(occl, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n_far = cv2.erode(n, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    wgt = (1 - hole).astype(np.float32) * np.exp(-np.maximum(n - n_far, 0) / max(tear, 1e-3))
    fill = push_pull(c, wgt)
    bg = np.where(hole[..., None] > 0, fill, c)
    bg = cv2.resize(np.clip(bg * 255, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    hole_full = cv2.resize(hole, (w, h), interpolation=cv2.INTER_NEAREST)
    bg = np.where(hole_full[..., None] > 0, bg, rgb)
    n_bg = cv2.resize(n_bg, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.minimum(n_bg, near), bg


def extend_borders(img, p):
    """Pads by p*size on every side. Near the original edge: sharp mirror; farther: increasingly blurred."""
    img = img.astype(np.float32)
    h, w = img.shape[:2]
    px, py = int(round(p * w)), int(round(p * h))
    pad = cv2.copyMakeBorder(img, py, py, px, px, cv2.BORDER_REFLECT_101)
    H2, W2 = pad.shape[:2]
    ds = max(1, int(max(H2, W2) / 512))                       # blur at low resolution (fast)
    small = cv2.resize(pad, (W2 // ds, H2 // ds), interpolation=cv2.INTER_AREA)
    sig = 0.03 * max(w, h) / ds
    b1 = cv2.resize(cv2.GaussianBlur(small, (0, 0), sig), (W2, H2), interpolation=cv2.INTER_LINEAR)
    b2 = cv2.resize(cv2.GaussianBlur(small, (0, 0), sig * 4), (W2, H2), interpolation=cv2.INTER_LINEAR)
    xs, ys = np.arange(W2, dtype=np.float32), np.arange(H2, dtype=np.float32)
    dx = np.maximum(np.maximum(px - xs, xs - (px + w - 1)), 0) / max(px, 1)
    dy = np.maximum(np.maximum(py - ys, ys - (py + h - 1)), 0) / max(py, 1)
    a = np.clip(np.sqrt(dx[None, :] ** 2 + dy[:, None] ** 2), 0, 1)
    a1 = np.clip(a * 2.0, 0, 1)
    a2 = np.clip(a * 2.0 - 1.0, 0, 1)
    if img.ndim == 3:
        a1, a2 = a1[..., None], a2[..., None]
    out = pad * (1 - a1) + b1 * a1
    out = out * (1 - a2) + b2 * a2
    return out
