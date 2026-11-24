"""Static image -> 3D window scene that always fills the window."""
import os
import time

import cv2
import numpy as np
from OpenGL.GL import *  # noqa: F401,F403

from .depth import normalise_disparity
from .gl_utils import compile_list, make_texture
from .layers import build_layers, extend_borders


def ext_axis(n_inner, P, M):
    """Vertex coordinates in normalised image units: dense inside [-1,1], medium to the padded
    texture edge P, geometric out to M (ray-angle coverage for extreme head positions)."""
    inner = np.linspace(-1.0, 1.0, n_inner)
    step = 2.0 / (n_inner - 1)
    mid = np.arange(1.0 + 2 * step, P - 1e-6, 2 * step)
    far = np.geomspace(P, max(M, P * 1.01), 14)
    pos = np.concatenate([mid, far])
    return np.concatenate([-pos[::-1], inner, pos]).astype(np.float32)


class WindowScene:
    """Photo reconstructed behind the glass, as seen from the nominal eye E0 = (0, 0, view_dist).

    - nearness is mapped linearly in 1/distance between near_cm and far_cm behind the glass
    - each vertex lies on its ray from E0 -> pixel-exact photo from the default seat
    - mesh extends in ray-angle space so every allowed eye position sees geometry through the whole window
    """

    def __init__(self, rgb, near, args, W, H, limits):
        self.args, self.W, self.H, self.limits = args, W, H, limits
        self.aspect = rgb.shape[1] / rgb.shape[0]
        p = args.pad
        self.P = 1.0 + 2.0 * p                                  # padded texture edge, normalised units
        near_bg, rgb_bg = build_layers(rgb, near, args.tear)
        w = near.shape[1]
        blur = max(0.5, 0.5 * w / args.mesh_res)                # ~cell size: area-like vertex sampling
        self.d_fg = cv2.GaussianBlur(extend_borders(near, p), (0, 0), blur)
        self.d_bg = cv2.GaussianBlur(extend_borders(near_bg, p), (0, 0), blur)
        self.tex_fg = make_texture(np.clip(extend_borders(rgb, p), 0, 255).astype(np.uint8))
        self.tex_bg = make_texture(np.clip(extend_borders(rgb_bg, p), 0, 255).astype(np.uint8))
        self.lists = []
        self.build(args.near_cm, args.overscan)

    def _grid(self, overscan):
        a = self.args
        Z0 = a.view_dist
        tx = overscan * max(self.W / 2.0, self.H / 2.0 * self.aspect) / Z0     # "cover" fit * overscan
        ty = tx / self.aspect
        x_lim, y_lim, z_min = self.limits
        Mx = ((self.W / 2.0 + x_lim) / z_min) / tx * 1.15 + 0.5                # worst-case ray angle
        My = ((self.H / 2.0 + y_lim) / z_min) / ty * 1.15 + 0.5
        gx = a.mesh_res
        gy = max(2, int(round(gx / self.aspect)))
        xs, ys = ext_axis(gx, self.P, Mx), ext_axis(gy, self.P, My)[::-1]       # ys top->bottom
        XN, YN = np.meshgrid(xs, ys)
        U = (np.clip(XN, -self.P, self.P) + self.P) / (2 * self.P)
        V = (self.P - np.clip(YN, -self.P, self.P)) / (2 * self.P)
        inner = (np.abs(XN) <= 1.0001) & (np.abs(YN) <= 1.0001)
        return XN, YN, U, V, tx, ty, inner

    def _mesh(self, dmap, grid, near_cm, push):
        XN, YN, U, V, tx, ty, inner = grid
        Z0 = self.args.view_dist
        Hd, Wd = dmap.shape
        d = cv2.remap(dmap, np.ascontiguousarray(U * (Wd - 1)), np.ascontiguousarray(V * (Hd - 1)),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        d = np.clip(d, 0, 1)
        Rn, Rf = Z0 + near_cm, Z0 + self.args.far_cm
        R = push / (d / Rn + (1 - d) / Rf)                         # distance from nominal eye
        verts = np.stack([XN * tx * R, YN * ty * R, Z0 - R], -1).reshape(-1, 3)
        tex = np.stack([U, V], -1).reshape(-1, 2)
        gy, gx = XN.shape
        idx = np.arange(gx * gy, dtype=np.uint32).reshape(gy, gx)
        q = [idx[:-1, :-1], idx[1:, :-1], idx[:-1, 1:], idx[1:, 1:]]
        dq = [d[:-1, :-1], d[1:, :-1], d[:-1, 1:], d[1:, 1:]]
        t1, t2 = np.stack([q[0], q[1], q[2]], -1), np.stack([q[2], q[1], q[3]], -1)
        r1 = np.maximum.reduce([dq[0], dq[1], dq[2]]) - np.minimum.reduce([dq[0], dq[1], dq[2]])
        r2 = np.maximum.reduce([dq[2], dq[1], dq[3]]) - np.minimum.reduce([dq[2], dq[1], dq[3]])
        cell_inner = inner[:-1, :-1] & inner[1:, 1:]
        return verts, tex, (t1, r1), (t2, r2), cell_inner

    def build(self, near_cm, overscan):
        for l in self.lists:
            glDeleteLists(l, 1)
        grid = self._grid(overscan)
        # background layer: complete mesh, pushed slightly back so the foreground wins the depth test
        v, t, (t1, _), (t2, _), _ = self._mesh(self.d_bg, grid, near_cm, 1.004)
        self.bg_list = compile_list(GL_TRIANGLES, v, tex=t,
                                    indices=np.concatenate([t1.reshape(-1), t2.reshape(-1)]))
        # foreground layer: torn at depth discontinuities (no rubber-sheet stretching)
        v, t, (t1, r1), (t2, r2), ci = self._mesh(self.d_fg, grid, near_cm, 1.0)
        thr = self.args.tear * 0.5
        k1, k2 = (r1 <= thr) | ~ci, (r2 <= thr) | ~ci            # tear only inside the real photo
        self.fg_torn = compile_list(GL_TRIANGLES, v, tex=t,
                                    indices=np.concatenate([t1[k1].reshape(-1), t2[k2].reshape(-1)]))
        self.fg_full = compile_list(GL_TRIANGLES, v, tex=t,
                                    indices=np.concatenate([t1.reshape(-1), t2.reshape(-1)]))
        self.lists = [self.bg_list, self.fg_torn, self.fg_full]

    def draw(self, layered):
        glEnable(GL_TEXTURE_2D)
        glColor3f(1, 1, 1)
        if layered:
            glBindTexture(GL_TEXTURE_2D, self.tex_bg)
            glCallList(self.bg_list)
            glBindTexture(GL_TEXTURE_2D, self.tex_fg)
            glCallList(self.fg_torn)
        else:
            glBindTexture(GL_TEXTURE_2D, self.tex_fg)
            glCallList(self.fg_full)
        glDisable(GL_TEXTURE_2D)

    def free(self):
        for l in self.lists:
            glDeleteLists(l, 1)
        glDeleteTextures([self.tex_fg, self.tex_bg])


def load_scene(path, depth_est, args, W, H, limits):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        print(f"[image] cannot read {path}")
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if max(rgb.shape[:2]) > args.max_image:
        s = args.max_image / max(rgb.shape[:2])
        rgb = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if args.depth_map:
        dm = cv2.imread(args.depth_map, cv2.IMREAD_GRAYSCALE)
        near = cv2.resize(dm.astype(np.float32) / 255.0, (rgb.shape[1], rgb.shape[0]))
    else:
        disp = depth_est(rgb, path)
        near = np.zeros(rgb.shape[:2], np.float32) if disp is None else normalise_disparity(disp)
    t = time.perf_counter()
    sc = WindowScene(rgb, near, args, W, H, limits)
    print(f"[image] {os.path.basename(path)} {rgb.shape[1]}x{rgb.shape[0]} ready ({time.perf_counter() - t:.2f}s)")
    return sc


def collect_images(items):
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
    out = []
    for it in items:
        if os.path.isdir(it):
            out += [os.path.join(it, f) for f in sorted(os.listdir(it)) if f.lower().endswith(exts)]
        else:
            out.append(it)
    return out
