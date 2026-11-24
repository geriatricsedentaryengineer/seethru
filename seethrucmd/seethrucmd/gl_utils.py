"""OpenGL helpers: display lists, textures, off-axis projection, window position."""
import cv2
import numpy as np
import pygame
from OpenGL.GL import *  # noqa: F401,F403


def compile_list(mode, verts, colors=None, tex=None, indices=None):
    """Compile static geometry (vertex arrays) into a GPU display list."""
    verts = np.ascontiguousarray(verts, np.float32)
    lst = glGenLists(1)
    glEnableClientState(GL_VERTEX_ARRAY)
    glVertexPointer(3, GL_FLOAT, 0, verts)
    if colors is not None:
        colors = np.ascontiguousarray(colors, np.float32)
        glEnableClientState(GL_COLOR_ARRAY)
        glColorPointer(3, GL_FLOAT, 0, colors)
    if tex is not None:
        tex = np.ascontiguousarray(tex, np.float32)
        glEnableClientState(GL_TEXTURE_COORD_ARRAY)
        glTexCoordPointer(2, GL_FLOAT, 0, tex)
    glNewList(lst, GL_COMPILE)
    if indices is None:
        glDrawArrays(mode, 0, len(verts))
    else:
        indices = np.ascontiguousarray(indices, np.uint32)
        glDrawElements(mode, indices.size, GL_UNSIGNED_INT, indices)
    glEndList()
    for st in (GL_VERTEX_ARRAY, GL_COLOR_ARRAY, GL_TEXTURE_COORD_ARRAY):
        glDisableClientState(st)
    return lst


def make_texture(rgb, mip=True):
    max_sz = int(glGetIntegerv(GL_MAX_TEXTURE_SIZE))
    h, w = rgb.shape[:2]
    if max(h, w) > max_sz:
        s = max_sz / max(h, w)
        rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]
    tid = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tid)
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, np.ascontiguousarray(rgb))
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    minf = GL_LINEAR
    if mip:
        try:
            glGenerateMipmap(GL_TEXTURE_2D)
            minf = GL_LINEAR_MIPMAP_LINEAR
            glTexParameterf(GL_TEXTURE_2D, 0x84FE, 8.0)   # GL_TEXTURE_MAX_ANISOTROPY_EXT
        except Exception:  # noqa: BLE001
            pass
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, minf)
    return tid


def set_offaxis(eye, W, H, near=1.0, far=2e5):
    """Off-axis frustum through the physical window rectangle (Kooima 2008, axis-aligned screen).
    eye = (x, y, z) in cm relative to the window centre; W, H = window size in cm."""
    ex, ey, ez = float(eye[0]), float(eye[1]), float(eye[2])
    s = near / ez
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    glFrustum((-W / 2 - ex) * s, (W / 2 - ex) * s, (-H / 2 - ey) * s, (H / 2 - ey) * s, near, far)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    glTranslatef(-ex, -ey, -ez)
    return ez


def window_offset_px():
    """Window top-left on the desktop (pygame 2 SDL2 API / pygame-ce); None if unavailable."""
    try:
        from pygame._sdl2.video import Window
        return Window.from_display_module().position
    except Exception:  # noqa: BLE001
        try:
            return pygame.display.get_window_position()
        except Exception:  # noqa: BLE001
            return None


def draw_thumbnail(tex_id, rgb, win_w, win_h):
    """Camera debug picture-in-picture (bottom-left)."""
    glDisable(GL_DEPTH_TEST)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    glOrtho(0, win_w, 0, win_h, -1, 1)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    glEnable(GL_TEXTURE_2D)
    glBindTexture(GL_TEXTURE_2D, tex_id)
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 256, 192, GL_RGB, GL_UNSIGNED_BYTE, rgb)
    glColor3f(1, 1, 1)
    glBegin(GL_QUADS)
    glTexCoord2f(0, 1); glVertex2f(10, 10)
    glTexCoord2f(1, 1); glVertex2f(330, 10)
    glTexCoord2f(1, 0); glVertex2f(330, 250)
    glTexCoord2f(0, 0); glVertex2f(10, 250)
    glEnd()
    glDisable(GL_TEXTURE_2D)
    glEnable(GL_DEPTH_TEST)
