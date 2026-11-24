"""Fallback demo scene (no image given): Johnny Lee's grid room with floating targets."""
import numpy as np
from OpenGL.GL import *  # noqa: F401,F403

from .gl_utils import compile_list


def _annulus(c, r0, r1, color, K=56):
    a = np.linspace(0, 2 * np.pi, K + 1)
    ca, sa = np.cos(a), np.sin(a)
    inn = np.stack([c[0] + r0 * ca, c[1] + r0 * sa, np.full_like(a, c[2])], 1)
    out = np.stack([c[0] + r1 * ca, c[1] + r1 * sa, np.full_like(a, c[2])], 1)
    tri = np.stack([out[:-1], inn[:-1], out[1:], inn[:-1], inn[1:], out[1:]], 1).reshape(-1, 3)
    return tri, np.tile(np.array([color], np.float32), (len(tri), 1))


class DemoScene:
    def __init__(self, W, H):
        D = self.D = W
        s = W / 12
        ny, nz = max(2, round(H / s)), max(2, round(D / s))
        xs = np.linspace(-W / 2, W / 2, 13)
        ys = np.linspace(-H / 2, H / 2, ny + 1)
        zs = np.linspace(0, -D, nz + 1)
        seg = []
        for z in zs:
            c = [(-W / 2, -H / 2, z), (W / 2, -H / 2, z), (W / 2, H / 2, z), (-W / 2, H / 2, z)]
            for i in range(4):
                seg += [c[i], c[(i + 1) % 4]]
        for x in xs:
            seg += [(x, -H / 2, 0), (x, -H / 2, -D), (x, H / 2, 0), (x, H / 2, -D), (x, -H / 2, -D), (x, H / 2, -D)]
        for y in ys:
            seg += [(-W / 2, y, 0), (-W / 2, y, -D), (W / 2, y, 0), (W / 2, y, -D), (-W / 2, y, -D), (W / 2, y, -D)]
        rng = np.random.default_rng(7)
        tv, tc = [], []
        for i in range(10):
            x, y = rng.uniform(-0.36, 0.36) * W, rng.uniform(-0.36, 0.36) * H
            z = rng.uniform(-0.85 * D, 0.2 * W) if i % 3 else rng.uniform(0.05 * W, 0.3 * W)  # some pop out
            r = rng.uniform(0.028, 0.05) * W
            for j, (a, b, col) in enumerate([(1.0, 1.14, (0.85, 0.08, 0.15)), (0, 1.0, (1, 1, 1)),
                                             (0.62, 0.74, (0.85, 0.08, 0.15)), (0.36, 0.48, (0.15, 0.1, 0.2)),
                                             (0, 0.14, (0.15, 0.1, 0.2))]):
                t, c = _annulus((x, y, z + 0.04 * j), a * r, b * r, col)
                tv.append(t)
                tc.append(c)
            seg += [(x, y, z - 0.01), (x, y, -D)]
        lines = np.array(seg, np.float32)
        lcol = np.tile(np.array([[0.78, 0.82, 1.0]], np.float32), (len(lines), 1))
        self.grid = compile_list(GL_LINES, lines, lcol)
        self.targets = compile_list(GL_TRIANGLES, np.concatenate(tv), np.concatenate(tc))

    def draw(self, eye_z):
        glEnable(GL_FOG)
        glFogf(GL_FOG_START, eye_z + 0.1 * self.D)
        glFogf(GL_FOG_END, eye_z + 1.6 * self.D)
        glLineWidth(1.6)
        glCallList(self.grid)
        glCallList(self.targets)
        glDisable(GL_FOG)
