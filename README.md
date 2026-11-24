# SeeThru

**Turn your screen into a window.** SeeThru uses your webcam to follow your head and redraws a photo from your exact viewpoint, so the screen behaves like a pane of glass looking into a real 3D scene. Lean left and you see more of the right side. Move closer and the view widens. Near objects slide across far ones.

It is inspired by Johnny Lee's 2007 *Head Tracking for Desktop VR Displays using the Wii Remote*, but uses computer vision in the browser instead of a Wii remote. It works with **any image** and runs on phones, tablets and laptops.

**▶ Live demo:** `https://<username>.github.io/SeeThru/`

> Tip: **close one eye**, or film the screen with another phone. With both eyes open, your brain can tell the screen is flat.

---

## How to use

1. Open the page and press **Start with camera**, then allow camera access. Video is processed on your device and never uploaded.
2. Move your head left, right, up, down, closer and farther.
3. Press 🖼 to open your own photo, or drag and drop one onto the page. Its depth is estimated in your browser.
4. Press ⚙ to open the settings:
   - **Depth**: how strong the 3D effect is.
   - **Smoothing**: steadier versus more responsive.
   - **Scene beyond the edges**: how far the scene extends past the screen edges.
   - **Render for**: centre, left eye or right eye.
   - **Calibrate**: improves accuracy for your camera.

No camera? Press **Try without camera**. You can move the mouse and scroll, or drag, pinch or tilt a phone.

| Keyboard (desktop) | Action |
|---|---|
| `f` | Fullscreen |
| `s` | Settings |
| `c` | Calibrate |
| `e` | Cycle centre / left / right eye |
| `[` `]` | Less / more depth |

### Getting the best illusion
- Set **Screen diagonal** to your real screen size. Phones, tablets and laptops start from sensible guesses.
- Set **Pupil distance** if you know it (it's on glasses prescriptions; 6.3 cm is average).
- **Calibrate:** put your eyes exactly at the calibration distance from the screen (60 cm for a laptop, 35 cm for a phone) and press **Calibrate**. Settings are remembered in your browser.

---

## Deploy on GitHub Pages

1. Create a GitHub repository named **`SeeThru`** and push this folder to the `main` branch, with `stadium.jpg` in the root:
   ```bash
   git init && git add . && git commit -m "SeeThru"
   git branch -M main
   git remote add origin https://github.com/<username>/SeeThru.git
   git push -u origin main
   ```
2. On GitHub, open **Settings → Pages → Build and deployment → Source** and choose **GitHub Actions**.
3. The included workflow (`.github/workflows/pages.yml`) publishes the site on every push. When it finishes, the site is live at `https://<username>.github.io/SeeThru/`.

*Alternative:* choose **Deploy from a branch → `main` / root** instead. Everything uses relative paths, so it also works as-is from any sub-path.

GitHub Pages serves over HTTPS, which browsers require for camera access. To test locally, run `python -m http.server 8000` and open `http://localhost:8000` (localhost is allowed too).

### Optional: instant start for the stadium (recommended)

Without a depth map, the first visitor's browser downloads a small depth model (about 25 MB, cached afterwards) and estimates depth in a few seconds. To skip that step, commit a precomputed **`stadium.depth.png`** next to `stadium.jpg`. Either:
- open the site, wait for "3D ready", then choose **Settings → Download depth map (PNG)** and commit the file, or
- run `pip install torch transformers pillow numpy && python tools/make_depth.py stadium.jpg`.

To change the default image, edit `DEFAULT_IMAGE` and `DEFAULT_DEPTH` at the top of `js/main.js`.

---

## How it works

```
photo ──► depth (Depth Anything V2) ──► 3D mesh behind the glass + background layer ──┐
                                                                                      ├─► off-axis render
webcam ─► MediaPipe face landmarks ─► eye position in cm ─► Kalman filter + prediction ┘     (60+ fps)
```

1. **Head tracking.** MediaPipe Face Landmarker runs in the browser on the GPU.
   - The eye centres come from the eye corners. Irises jump around with your gaze, while corners only move with your head.
   - Distance comes from how spread out about 23 points on the solid parts of the face are. It is converted to centimetres using your pupil distance. This is far steadier than measuring between two points, and turning your head doesn't affect it.
   - A camera model (focal length, position on the bezel, phone rotation) converts the pixels to centimetres relative to the screen.
2. **Smooth, low-lag motion.** A constant-velocity Kalman filter treats distance readings as noisier the farther away you are and ignores sudden bad detections.
   - It is updated whenever a camera frame arrives.
   - It is queried at the display refresh rate for your predicted position when the frame appears. This removes the stepping between camera frames and the processing delay.
3. **Image to 3D.** Depth Anything V2 estimates depth from the single photo, either in your browser (transformers.js) or precomputed.
   - The depth is spread between the nearest object behind the glass and "infinity" on a 1/distance scale, so the sky stays still while the foreground moves strongly.
   - Every pixel sits along its line of sight from your normal seat, so from there you see the original photo exactly.
4. **Edges between near and far objects.** The near layer is cut where depth jumps sharply. A background layer behind it is pushed back and filled with colour taken only from the farther side, so revealed areas look plausible instead of smeared.
5. **The screen always stays full.** The image continues past its edges as a mirrored copy that blurs farther out, done on the GPU. The 3D surface reaches wide enough that every line of sight through the window hits it from any allowed head position, so you never see black.
6. **Window projection.** The view is projected through the *physical* screen rectangle from your eye position (Kooima's "Generalized Perspective Projection"). The scene stays fixed in space behind the glass, exactly like a real window. In a desktop browser window that isn't fullscreen, the window follows where the browser sits on your screen.

---

## Project structure

```
SeeThru/
├── index.html               # page, UI
├── stadium.jpg              # default image (add yours)
├── stadium.depth.png        # optional precomputed depth (instant start)
├── css/style.css            # responsive layout (phone → desktop, safe areas)
├── js/
│   ├── main.js              # app wiring: UI, image loading, tracking → render loop
│   ├── tracker.js           # webcam + MediaPipe → eye positions in cm, calibration
│   ├── kalman.js            # constant-velocity Kalman filter
│   ├── scene.js             # three.js window scene: wide-angle mesh, layers, edge shader
│   ├── depth.js             # depth PNG loading / in-browser Depth Anything / normalisation
│   ├── imageproc.js         # blur, erode, push-pull fill, resampling, layer building
│   └── settings.js          # device presets, saved settings, physical screen geometry
├── tools/make_depth.py      # precompute depth maps offline
├── desktop/                 # native Python version (pygame + OpenGL), see desktop/README.md
└── .github/workflows/pages.yml
```

There is no build step. Libraries load from the jsDelivr CDN: three.js 0.170, MediaPipe Tasks Vision 0.10.14 and transformers.js 3.0.2.

---

## Browser support

The latest Chrome, Edge, Firefox and Safari work, on desktop, Android and iOS 16.4+. SeeThru needs WebGL 2 and camera access over HTTPS. On iPhone, Safari doesn't allow fullscreen for web pages; use **Share → Add to Home Screen** for a nearly full-screen view.

## Troubleshooting

| Problem | Fix |
|---|---|
| Image shakes | Raise **Smoothing** and improve lighting on your face. |
| Feels laggy | Lower **Smoothing** and keep **Motion prediction** on. |
| Moving left shifts the scene the wrong way | Tick **Camera image is mirrored**. |
| 3D too strong or weak, or depth "breathes" | Use **Calibrate** and set the real **Screen diagonal** and **Pupil distance**. |
| Camera doesn't start | Allow the camera permission and make sure the site is HTTPS. Close other apps using the camera. |
| Slow first load of a new photo | The depth model is downloading once (then cached). Commit a `.depth.png` for your default image. |

## Privacy

Everything runs locally in your browser. Camera frames and your photos are never uploaded. The only network requests are to the CDNs that host the libraries and models.

## References

- J. C. Lee, *Hacking the Nintendo Wii Remote*, IEEE Pervasive Computing 2008; video *Head Tracking for Desktop VR Displays using the Wii Remote*, 2007.
- R. Kooima, *Generalized Perspective Projection*, 2008.
- Y. Kartynnik et al., *Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs* (MediaPipe Face Mesh), 2019.
- L. Yang et al., *Depth Anything V2*, NeurIPS 2024.
- M.-L. Shih et al., *3D Photography using Context-aware Layered Depth Inpainting*, CVPR 2020.
- S. Niklaus et al., *3D Ken Burns Effect from a Single Image*, ACM TOG 2019.
- R. E. Kalman, *A New Approach to Linear Filtering and Prediction Problems*, 1960.

Model licences: Depth-Anything-V2-Small and MediaPipe Face Landmarker are Apache-2.0. The Base and Large Depth-Anything-V2 models (optional in `tools/` and `desktop/`) are CC-BY-NC-4.0.
