# SeeThru: desktop (Python) version

This is the native version of SeeThru. It uses OpenGL through pygame, MediaPipe in Python, and Depth-Anything-V2 through PyTorch. It runs locally rather than in a browser, which makes it useful for experimenting and for higher-quality depth models.

```bash
cd desktop
pip install -r requirements.txt torch transformers pillow
python main.py ../stadium.jpg --screen-diag-in 15.6 --ipd-cm 6.3
```

| Key | Action |
|---|---|
| `Esc` / `q` | Quit |
| `c` | Calibrate the focal length (sit at `--calib-dist` cm first) |
| `e` | Render for the centre, left eye or right eye |
| `[` `]` | Make the scene flatter / deeper |
| `,` `.` | Less / more overscan |
| `-` `=` | Less / more smoothing |
| `k` | Turn motion prediction on or off |
| `l` | Turn the occlusion layers on or off |
| `n` `p` | Next / previous image |
| `d` | Show the camera view with tracked points |
| `r` | Reset the filter |
| `m` | Switch to mouse control |

Run `python main.py --help` for all options. The algorithms are the same as in the web version described in the main [README](../README.md).
