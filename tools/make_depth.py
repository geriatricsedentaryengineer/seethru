#!/usr/bin/env python3
"""Precompute a depth map so SeeThru starts instantly (no in-browser model download).

    pip install torch transformers pillow numpy
    python tools/make_depth.py stadium.jpg            # -> stadium.depth.png (commit it next to the image)

Output: 8-bit grayscale, bright = near, robustly normalised (same convention the web app uses).
Alternatively, open the site, wait for depth estimation, then Settings -> "Download depth map (PNG)".
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

MODELS = {
    "small": "depth-anything/Depth-Anything-V2-Small-hf",   # Apache-2.0
    "base": "depth-anything/Depth-Anything-V2-Base-hf",     # CC-BY-NC-4.0
    "large": "depth-anything/Depth-Anything-V2-Large-hf",   # CC-BY-NC-4.0
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", choices=list(MODELS), default="small")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-side", type=int, default=1024)
    a = ap.parse_args()

    src = Path(a.image)
    out = Path(a.out) if a.out else src.with_name(src.stem + ".depth.png")
    img = Image.open(src).convert("RGB")
    s = min(1.0, a.max_side / max(img.size))
    if s < 1.0:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(MODELS[a.model])
    net = AutoModelForDepthEstimation.from_pretrained(MODELS[a.model]).to(dev).eval()
    with torch.no_grad():
        pd = net(**proc(images=img, return_tensors="pt").to(dev)).predicted_depth      # (1, h, w)
        pd = torch.nn.functional.interpolate(pd.unsqueeze(1), size=(img.height, img.width),
                                             mode="bicubic", align_corners=False)[0, 0].cpu().numpy()
    lo, hi = np.percentile(pd, [1.0, 99.5])
    near = np.clip((pd - lo) / max(hi - lo, 1e-6), 0, 1)
    Image.fromarray((near * 255 + 0.5).astype(np.uint8), "L").save(out)
    print(f"saved {out} ({img.width}x{img.height}, model {a.model})")


if __name__ == "__main__":
    main()
