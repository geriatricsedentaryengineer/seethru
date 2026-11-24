# SeeThru

This project recreates Johnny Lee's 2007 *Head Tracking for Desktop VR Displays using the Wii Remote*. It uses an ordinary webcam and computer vision instead of a Wii remote and IR glasses.

Give it any still image, for example a photo of a football stadium. The program estimates the depth of the scene and places it behind your screen. It then tracks your head in real time and redraws the image from your exact viewpoint every frame. 

```
python main.py stadium.jpg
```

---

## Features

- **Any image becomes a 3D scene.** Depth is estimated with Depth-Anything-V2, falling back to MiDaS. It is computed once per image and cached.
- **The display behaves like a window.** The view is projected through the physical screen rectangle from where your eye is.
- **Webcam head tracking.** MediaPipe Face Mesh finds your eyes, and the program converts them to positions in centimetres relative to the screen.
- **Smooth motion with little lag.** A Kalman filter smooths the head position and predicts it forward to when each frame is displayed.
- **No stretched edges.** Where a near object meets a far one, the near layer is cut and a filled-in background layer shows through behind it.
- **No black borders.** The image is extended past its own edges, and the 3D surface reaches wide enough to fill the screen from any allowed head position.
- **Several images per session.** You can pass files or folders and flip between them with `n` and `p`.
- **Fallback modes.** You can control the view with the mouse when there is no camera. With no image, it shows Lee's original grid room with floating targets.

---

## Installation

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

- **Python version:** 3.9–3.12. MediaPipe wheels may lag behind the newest Python release.
- **Depth model:** `torch` and `transformers` are only needed to estimate depth. The first run downloads the model, about 100–400 MB. After that, cached `.disp.npy` files make it start instantly.
- **Graphics:** any GPU with OpenGL 2.1 or later works, including integrated graphics.
- **If MediaPipe is missing:** the program falls back to OpenCV's Haar cascade. It works, but tracking is noisier.

---

## Quick start

```bash
python main.py stadium.jpg                          # one image, fullscreen
python main.py ~/Pictures/landscapes/               # a folder; n / p to browse
python main.py                                      # Johnny Lee target-box demo
python main.py photo.jpg --mouse                    # no webcam: mouse = head, wheel = distance
python main.py photo.jpg --windowed                 # windowed; the portal follows the window position
```

### Setting it up for a convincing illusion (about one minute)

The effect is only convincing when the program knows your real geometry.

1. **Screen size.** Set `--screen-diag-in 27` or `--screen-width-cm 59.7`. This should be the visible width of the whole display.
2. **Pupil distance.** Set `--ipd-cm 6.4`. It is printed on most glasses prescriptions; the adult average is about 6.3 cm.
3. **Camera position.** If the webcam isn't just above the top edge of the screen, set `--cam-offset-cm`, which is the height above the screen centre. If the camera is tilted, set `--cam-pitch-deg`.
4. **Calibration.** Sit with your eyes exactly 60 cm from the screen (or set `--calib-dist`) and press **`c`**. The program prints a `--focal-px ...` value; add it to future runs.
5. **Watch with one eye.** Close one eye, or film the screen with a phone at eye level, the way Lee's demo was filmed. With both eyes open, your brain sees that the screen is flat. Pressing **`e`** switches between rendering for your left eye, right eye, or the point between them.

Example of a fully specified run:

```bash
python main.py stadium.jpg --screen-diag-in 15.6 --ipd-cm 6.2 --focal-px 612.4 --eye right
```

---

## Controls

| Key | Action |
|---|---|
| `Esc` / `q` | Quit |
| `c` | Calibrate the camera focal length (sit at `--calib-dist` cm first) |
| `e` | Render for: centre / left eye / right eye |
| `[` / `]` | Flatter / deeper scene (moves the nearest point farther or closer) |
| `,` / `.` | Less / more overscan (how far the scene extends past the screen edges) |
| `-` / `=` | Less / more smoothing |
| `k` | Turn motion prediction on or off |
| `l` | Turn the two-layer edge handling on or off (to compare) |
| `n` / `→`, `p` / `←` | Next / previous image |
| `d` | Show the camera view with detected eye points |
| `r` | Reset the filter |
| `m` | Switch between camera and mouse control |

The window title shows render FPS, tracking FPS and your current eye position in cm.

---

## How it works

```
             ┌─────────────── OFFLINE (once per image, cached) ───────────────┐
 image ──►  depth network ──► nearness ──► two-layer split ──► border extension ──► GPU meshes
             └─────────────────────────────────────────────────────────────────┘

             ┌──────────────────────────── REALTIME ───────────────────────────┐
 webcam ──► camera thread ──► tracker thread ──► Kalman filter ──► off-axis projection ──► screen
            (newest frame)    (face landmarks    (camera rate in,   (frustum through the
                               → eyes in cm)      render rate out)   physical window)
             └─────────────────────────────────────────────────────────────────┘
```

### 1. Head tracking (`tracker.py`, `face.py`)
- **Eye position:** MediaPipe Face Mesh gives 468–478 face landmarks. The eye centres come from the eye corners rather than the irises, because irises jump whenever your gaze moves, while corners only move with your head.
- **Distance:** distance comes from how spread out about 23 solid face points are: forehead, nose, eye corners, temples and cheekbones. Mouth, eyebrows and eyelids are excluded because they move with expression and blinking.
  - The spread is measured in 3D, so it doesn't change when you turn or tilt your head.
  - It is converted to centimetres once, from your pupil distance. Averaging many points gives a far steadier distance than measuring between just two.
- **Camera model:** a pinhole camera model (focal length, mount position, tilt) converts the pixels into eye positions in centimetres relative to the screen centre.

### 2. Filtering and latency (`filters.py`, `app.py`)
- **Filter:** a constant-velocity Kalman filter runs for each axis.
  - It treats distance readings as noisier the farther away you are, in proportion to distance squared.
  - It ignores sudden jumps larger than five standard deviations, which removes occasional bad detections.
- **Timing:** the filter is updated each time a camera frame arrives (about 30 per second). It is queried at the display refresh rate (60 Hz or more) for your predicted position at the moment the frame appears. This removes both the stepping between camera frames and the camera and processing delay.

### 3. Image to 3D scene (`depth.py`, `layers.py`, `scene.py`)
- **Depth:** Depth-Anything-V2 outputs relative inverse depth. It is mapped linearly in *1/distance*, the scale on which the network's output is reliable, to a range between `--near-cm` and `--far-cm` behind the glass. The sky ends up very far away with no parallax, while the foreground moves strongly.
- **Placement:** every pixel sits along its line of sight from your normal viewing position, so from that seat you see the original photo exactly.
- **Edges between near and far objects:** the near layer is cut wherever depth jumps sharply, so it doesn't stretch like rubber.
  - A background layer fills the gap behind it. Its depth is pushed back toward the surrounding background, and its colours are filled in only from the farther side, so near objects don't bleed into the gap.
  - This is a simplified version of layered-depth-image 3D photography.

### 4. Always filling the window (`layers.py`, `scene.py`)
- **Extending the photo:** the image is continued past its edges, first as a sharp mirror image near the edge and then progressively blurred.
- **Extending the surface:** the 3D surface is extended to wide angles. For any head position within the allowed range (`--min-eye-z`, `--x-limit`, `--y-limit`), every line of sight through the window hits the surface.
- **Clamping:** head positions are kept within that range, so you never see a black border.

### 5. Window-like projection (`gl_utils.py`)
- **Projection:** for an eye at `(x, y, z)` relative to the window centre, the view is projected through the physical window rectangle, as described by Kooima (2008).
- **Effect on the scene:** objects stay fixed in the real world behind the glass, which is exactly how a window behaves.
- **Performance:** all static geometry is uploaded to the GPU once. Each frame costs only about two draw calls.

---

## Project structure

```
seethrucmd/
├── main.py                  # entry point
├── requirements.txt
├── README.md
└── seethrucmd/
    ├── __init__.py
    ├── app.py               # window, render loop, keyboard controls
    ├── config.py            # all command-line options
    ├── camera.py            # newest-frame-only webcam thread
    ├── face.py              # MediaPipe Face Mesh / Haar backends, rigid landmark set
    ├── tracker.py           # landmarks -> eye positions in cm, calibration
    ├── filters.py           # constant-velocity Kalman filter
    ├── depth.py             # Depth-Anything-V2 / MiDaS, caching, normalisation
    ├── layers.py            # two-layer split, depth-aware fill, border extension
    ├── scene.py             # image -> 3D window scene, wide-angle mesh, image loading
    ├── demo.py              # Johnny Lee grid room + targets
    └── gl_utils.py          # display lists, textures, off-axis projection, debug overlay
```

---

## Main options

| Option | Default | Meaning |
|---|---|---|
| `--screen-diag-in` / `--screen-width-cm` | 15.6 in | Physical display size |
| `--ipd-cm` | 6.3 | Your pupil distance (sets the real-world scale) |
| `--focal-px` / `--hfov` | – / 62° | Webcam focal length (from `c`) or field of view |
| `--cam-offset-cm`, `--cam-pitch-deg`, `--cam-z-cm` | top edge, 0, 0 | Camera mounting |
| `--flip` | off | Use if the camera image is already mirrored |
| `--eye` | center | Which eye to render for |
| `--smooth` | 1.0 | Overall smoothing (>1 steadier, <1 snappier) |
| `--accel-xy`, `--accel-z` | 250, 120 | How quickly the view may follow fast head movements |
| `--predict-ms` | 16 | Display latency to predict ahead |
| `--near-cm`, `--far-cm` | 35, 6000 | Scene depth range behind the glass |
| `--view-dist` | 60 | Normal viewing distance (photo is exact from here) |
| `--overscan` | 1.3 | How far the scene extends past the window edges |
| `--min-eye-z`, `--x-limit`, `--y-limit` | 12, 80, 60 | Head range in which full coverage is guaranteed |
| `--depth-model` | auto | `auto`, `da-large`, `da-base`, `da-small`, `midas`, `none` |
| `--depth-map` | – | Supply your own depth map (bright = near) |
| `--mesh-res` | 400 | Mesh vertices across the image (detail vs. GPU load) |
| `--windowed`, `--mouse`, `--backend` | – | Windowed mode, mouse control, tracker choice |

Run `python main.py --help` for the full list.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Image still shakes | Press `=` a few times or use `--smooth 2`. Use good, even lighting on your face. Try `--cam-width 1280 --cam-height 720`. |
| Feels laggy or "swimmy" | Press `-`, raise `--accel-xy`, or increase `--predict-ms`. Make sure the camera really runs at 30–60 FPS (check the window title). |
| Moving left makes the scene shift the wrong way | Add `--flip`. |
| Depth effect too strong or too weak | Use `[` / `]`. Also calibrate with `c`, because a wrong focal length exaggerates or flattens distance changes. |
| Image feels the wrong size, or doesn't stay fixed when you move | Check `--screen-diag-in`/`--screen-width-cm`, `--ipd-cm` and `--cam-offset-cm`. Units are real centimetres. |
| Smeared halos around objects | Lower `--tear` (more cutting) or use `--depth-model da-large` for sharper depth edges. |
| Slow first start | The depth model is downloading and running once. Later runs use the cached `.disp.npy`. |
| `mediapipe` won't install | Use Python 3.9–3.12, or run with `--backend haar`. |

---

## References

- J. C. Lee, *Hacking the Nintendo Wii Remote*, IEEE Pervasive Computing, 2008, and the 2007 video *Head Tracking for Desktop VR Displays using the Wii Remote*.
- R. Kooima, *Generalized Perspective Projection*, 2008.
- Y. Kartynnik et al., *Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs* (MediaPipe Face Mesh), 2019.
- A. Ablavatski et al., *Real-time Pupil Tracking from Monocular Video for Digital Puppetry* (MediaPipe Iris), 2020.
- R. E. Kalman, *A New Approach to Linear Filtering and Prediction Problems*, 1960.
- L. Yang et al., *Depth Anything V2*, NeurIPS 2024.
- R. Ranftl et al., *Towards Robust Monocular Depth Estimation* (MiDaS), TPAMI 2020.
- M.-L. Shih et al., *3D Photography using Context-aware Layered Depth Inpainting*, CVPR 2020.
- S. Niklaus et al., *3D Ken Burns Effect from a Single Image*, ACM TOG 2019.

Model licences: Depth-Anything-V2 Small is Apache-2.0; Base and Large are CC-BY-NC-4.0 (non-commercial). MediaPipe is Apache-2.0.
