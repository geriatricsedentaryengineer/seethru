"""Command-line options."""
import argparse

from .depth import DEPTH_ORDER


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Head-tracked 3D window from any static image")
    p.add_argument("images", nargs="*", help="image file(s) or folder(s); none = target-box demo")
    # display geometry
    p.add_argument("--screen-width-cm", type=float, default=None, help="visible width of the whole display")
    p.add_argument("--screen-diag-in", type=float, default=15.6, help="used if --screen-width-cm not given")
    p.add_argument("--windowed", action="store_true")
    # camera model
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--cam-width", type=int, default=640)
    p.add_argument("--cam-height", type=int, default=480)
    p.add_argument("--cam-fps", type=int, default=60)
    p.add_argument("--cam-latency-ms", type=float, default=30.0, help="sensor -> read() latency estimate")
    p.add_argument("--hfov", type=float, default=62.0, help="webcam horizontal FOV if --focal-px unknown")
    p.add_argument("--focal-px", type=float, default=None, help="from calibration ('c')")
    p.add_argument("--cam-offset-cm", type=float, default=None, help="camera height above screen centre")
    p.add_argument("--cam-z-cm", type=float, default=0.0, help="camera in front (+) of the screen plane")
    p.add_argument("--cam-pitch-deg", type=float, default=0.0, help="camera tilted down (+) / up (-)")
    p.add_argument("--flip", action="store_true", help="camera feed already mirrored")
    p.add_argument("--backend", choices=["auto", "mediapipe", "haar"], default="auto")
    p.add_argument("--ipd-cm", type=float, default=6.3, help="your inter-pupillary distance")
    p.add_argument("--face-width-cm", type=float, default=14.5, help="Haar fallback scale")
    p.add_argument("--calib-dist", type=float, default=60.0, help="eye-screen distance when pressing c")
    p.add_argument("--eye", choices=["center", "left", "right"], default="center")
    # filtering / latency
    p.add_argument("--smooth", type=float, default=1.0, help=">1 steadier, <1 snappier (keys - =)")
    p.add_argument("--noise-xy-cm", type=float, default=0.25, help="measurement std, lateral, at 60 cm")
    p.add_argument("--noise-z-cm", type=float, default=0.8, help="measurement std, depth, at 60 cm")
    p.add_argument("--accel-xy", type=float, default=250.0, help="process noise (cm/s^2), lateral")
    p.add_argument("--accel-z", type=float, default=120.0, help="process noise (cm/s^2), depth")
    p.add_argument("--predict-ms", type=float, default=16.0, help="display latency to predict over")
    # coverage limits
    p.add_argument("--min-eye-z", type=float, default=12.0, help="closest allowed eye distance (cm)")
    p.add_argument("--x-limit", type=float, default=80.0, help="max |eye x| from window centre (cm)")
    p.add_argument("--y-limit", type=float, default=60.0, help="max |eye y| from window centre (cm)")
    # scene
    p.add_argument("--view-dist", type=float, default=60.0, help="nominal eye distance the photo is fit to")
    p.add_argument("--near-cm", type=float, default=35.0, help="nearest scene point behind the glass")
    p.add_argument("--far-cm", type=float, default=6000.0, help="farthest (sky) distance behind the glass")
    p.add_argument("--overscan", type=float, default=1.3, help="scene extends beyond window edges")
    p.add_argument("--pad", type=float, default=0.5, help="border extension, fraction of image size")
    p.add_argument("--tear", type=float, default=0.05, help="nearness jump treated as an occlusion edge")
    p.add_argument("--mesh-res", type=int, default=400, help="mesh vertices across the image")
    p.add_argument("--max-image", type=int, default=2048)
    p.add_argument("--depth-model", choices=list(DEPTH_ORDER), default="auto")
    p.add_argument("--depth-map", type=str, default=None, help="own depth map (bright = near)")
    p.add_argument("--mouse", action="store_true", help="simulate head with mouse/wheel (no camera)")
    return p.parse_args(argv)
