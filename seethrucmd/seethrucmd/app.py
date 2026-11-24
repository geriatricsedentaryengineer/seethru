"""Application: window setup, tracking -> Kalman -> off-axis render loop, keyboard controls."""
import math
import sys
import time

import numpy as np
import pygame
from OpenGL.GL import *  # noqa: F401,F403

from .camera import Camera
from .config import parse_args
from .demo import DemoScene
from .depth import DepthEstimator
from .face import create_face_backend
from .filters import CVKalman
from .gl_utils import draw_thumbnail, make_texture, set_offaxis, window_offset_px
from .scene import collect_images, load_scene
from .tracker import HeadTracker


def create_window(args):
    pygame.init()
    info = pygame.display.Info()
    disp_w, disp_h = info.current_w, info.current_h
    flags = pygame.OPENGL | pygame.DOUBLEBUF | (0 if args.windowed else pygame.FULLSCREEN)
    size = (int(disp_w * 0.8), int(disp_h * 0.8)) if args.windowed else (0, 0)
    for msaa in (4, 0):
        try:
            pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1 if msaa else 0)
            pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, msaa)
            try:
                screen = pygame.display.set_mode(size, flags, vsync=1)
            except TypeError:
                screen = pygame.display.set_mode(size, flags)
            return screen, disp_w, disp_h
        except pygame.error:
            continue
    sys.exit("could not create an OpenGL window")


def init_gl(win_w, win_h):
    glViewport(0, 0, win_w, win_h)
    glClearColor(0.0, 0.0, 0.0, 1.0)
    glEnable(GL_DEPTH_TEST)
    glDepthFunc(GL_LEQUAL)
    glDisable(GL_CULL_FACE)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glEnable(GL_LINE_SMOOTH)
    try:
        glEnable(GL_MULTISAMPLE)
    except Exception:  # noqa: BLE001
        pass
    glFogi(GL_FOG_MODE, GL_LINEAR)
    glFogfv(GL_FOG_COLOR, (0.0, 0.0, 0.0, 1.0))


def main(argv=None):
    args = parse_args(argv)
    images = collect_images(args.images)

    screen, disp_w, disp_h = create_window(args)
    if args.screen_width_cm is None:
        args.screen_width_cm = args.screen_diag_in * 2.54 * disp_w / math.hypot(disp_w, disp_h)
    cm_per_px = args.screen_width_cm / disp_w
    win_w, win_h = screen.get_size()
    W, H = win_w * cm_per_px, win_h * cm_per_px
    screen_h_cm = disp_h * cm_per_px
    limits = (args.x_limit, args.y_limit, args.min_eye_z)
    print(f"[display] {args.screen_width_cm:.1f}x{screen_h_cm:.1f} cm; window {W:.1f}x{H:.1f} cm")

    # --- tracking ----------------------------------------------------------------------------------
    cam = tracker = None
    use_mouse = args.mouse
    if not use_mouse:
        try:
            cam = Camera(args.camera, args.cam_width, args.cam_height, args.cam_fps, args.cam_latency_ms / 1000)
            face = create_face_backend(args.backend)
            print(f"[tracker] {face.name}")
            tracker = HeadTracker(cam, face, args, screen_h_cm)
        except Exception as e:  # noqa: BLE001
            print(f"[tracker] camera/tracker failed ({e}); mouse simulation")
            use_mouse = True
    smooth = args.smooth
    kf = CVKalman([args.accel_xy, args.accel_xy, args.accel_z])
    half = None

    # --- scene -------------------------------------------------------------------------------------
    init_gl(win_w, win_h)
    depth_est = DepthEstimator(args.depth_model)
    scene, img_i, demo = None, 0, None
    while images and scene is None and img_i < len(images):
        scene = load_scene(images[img_i], depth_est, args, W, H, limits)
        if scene is None:
            img_i += 1
    if scene is None:
        demo = DemoScene(W, H)

    dbg_tex = make_texture(np.zeros((192, 256, 3), np.uint8), mip=False)
    show_debug, layered, predict = False, True, True
    eye_mode = args.eye
    near_cm, overscan = args.near_cm, args.overscan
    nominal = np.array([0.0, 0.0, args.view_dist])
    eye = nominal.copy()
    mouse_t = nominal.copy()
    win_off = np.zeros(2)
    last_winpos_t = 0.0
    t0, frames = time.perf_counter(), 0
    running = True

    def switch(step):
        nonlocal scene, img_i
        if not images:
            return
        for _ in range(len(images)):
            img_i = (img_i + step) % len(images)
            ns = load_scene(images[img_i], depth_est, args, W, H, limits)
            if ns is not None:
                if scene is not None:
                    scene.free()
                scene = ns
                scene.build(near_cm, overscan)
                return

    while running:
        # --- input ----------------------------------------------------------------------------------
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.MOUSEWHEEL:
                mouse_t[2] = float(np.clip(mouse_t[2] - 4.0 * ev.y, args.min_eye_z, 250))
            elif ev.type == pygame.KEYDOWN:
                k = ev.key
                if k in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif k == pygame.K_c and tracker is not None:
                    if tracker.calibrate(args.calib_dist):
                        kf.reset()
                elif k == pygame.K_e:
                    eye_mode = {"center": "left", "left": "right", "right": "center"}[eye_mode]
                    print(f"[eye] {eye_mode}")
                elif k == pygame.K_d and tracker is not None:
                    show_debug = not show_debug
                    tracker.debug = show_debug
                elif k == pygame.K_r:
                    kf.reset()
                elif k == pygame.K_m:
                    use_mouse = (not use_mouse) or tracker is None
                elif k == pygame.K_k:
                    predict = not predict
                elif k == pygame.K_l:
                    layered = not layered
                elif k == pygame.K_MINUS:
                    smooth = max(0.25, smooth / 1.3)
                    print(f"[filter] smooth {smooth:.2f}")
                elif k == pygame.K_EQUALS:
                    smooth = min(8.0, smooth * 1.3)
                    print(f"[filter] smooth {smooth:.2f}")
                elif k in (pygame.K_n, pygame.K_RIGHT):
                    switch(+1)
                elif k in (pygame.K_p, pygame.K_LEFT):
                    switch(-1)
                elif scene is not None and k in (pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET,
                                                 pygame.K_COMMA, pygame.K_PERIOD):
                    if k == pygame.K_LEFTBRACKET:
                        near_cm = min(near_cm * 1.25, 2000.0)     # scene farther = flatter
                    elif k == pygame.K_RIGHTBRACKET:
                        near_cm = max(near_cm / 1.25, 3.0)        # scene closer = deeper parallax
                    elif k == pygame.K_COMMA:
                        overscan = max(1.0, overscan / 1.1)
                    else:
                        overscan = min(3.0, overscan * 1.1)
                    scene.build(near_cm, overscan)
                    print(f"[scene] near {near_cm:.1f} cm, overscan {overscan:.2f}")

        now = time.perf_counter()
        if args.windowed and now - last_winpos_t > 0.25:   # portal = wherever the window sits
            pos = window_offset_px()
            if pos is not None:
                win_off = np.array([(pos[0] + win_w / 2 - disp_w / 2) * cm_per_px,
                                    -(pos[1] + win_h / 2 - disp_h / 2) * cm_per_px])
            last_winpos_t = now

        # --- eye position ---------------------------------------------------------------------------
        if use_mouse:
            mx, my = pygame.mouse.get_pos()
            mouse_t[0], mouse_t[1] = (mx / win_w - 0.5) * 1.5 * W, (0.5 - my / win_h) * 1.5 * H
            eye += (mouse_t - eye) * 0.25
        else:
            for c, hv, ts in tracker.drain():
                zr = max(c[2], 10.0) / 60.0
                r = np.array([args.noise_xy_cm ** 2 * zr ** 2, args.noise_xy_cm ** 2 * zr ** 2,
                              (args.noise_z_cm * zr * zr) ** 2]) * smooth ** 2    # depth noise ~ Z^2
                kf.update(c, r, ts)
                half = hv.copy() if half is None else half + 0.05 * (hv - half)
            if kf.x is not None and now - kf.t < 0.6:
                centre = kf.predict(now + args.predict_ms / 1000.0) if predict else kf.x.copy()
                if half is None or eye_mode == "center":
                    off = np.zeros(3)
                else:
                    off = half if eye_mode == "right" else -half
                eye = centre + off
            else:
                eye += (nominal - eye) * 0.03                    # lost: glide back to the nominal seat
        eye_win = eye - np.array([win_off[0], win_off[1], 0.0])
        eye_win = np.array([np.clip(eye_win[0], -args.x_limit, args.x_limit),   # coverage guarantee
                            np.clip(eye_win[1], -args.y_limit, args.y_limit),
                            max(eye_win[2], args.min_eye_z)])

        # --- render ---------------------------------------------------------------------------------
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        ez = set_offaxis(eye_win, W, H)
        if scene is not None:
            scene.draw(layered)
        else:
            demo.draw(ez)
        if show_debug and tracker is not None and tracker.thumb is not None:
            draw_thumbnail(dbg_tex, tracker.thumb, win_w, win_h)
        pygame.display.flip()

        frames += 1
        if now - t0 >= 1.0:
            pygame.display.set_caption(
                f"seethru | render {frames / (now - t0):.0f} fps | track "
                f"{(tracker.fps if tracker else 0):.0f} fps | eye({eye_mode}) ({eye_win[0]:+.1f}, "
                f"{eye_win[1]:+.1f}, {eye_win[2]:.1f}) cm | smooth {smooth:.2f} | "
                f"{'mouse' if use_mouse else 'camera'}")
            frames, t0 = 0, now

    if tracker is not None:
        tracker.stop()
    if cam is not None:
        cam.stop()
    pygame.quit()
