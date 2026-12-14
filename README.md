# Palm Print Recognition · 掌纹识别算命系统

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10-5C3EE8?logo=opencv&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D4?logo=windows&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

A desktop palm-print analysis toy built for the **Big Data Analysis** lab
(大数据分析, course 0500091). It captures a palm from a webcam, extracts the
print texture with a **Gabor filter bank**, lets the user trace one of the three
major palm lines with the mouse, and prints a rule-based "reading" derived from
the contour statistics of that region.

Built with OpenCV + scikit-image for the image pipeline and ttkbootstrap for the GUI.

> ⚠️ This is a course exercise in classical image processing. The "fortune
> telling" output is a heuristic on line length / continuity — not divination,
> and not a medical statement.

---

## Demo

| Palm-line reference shown in the app | Web-sourced test palm | Gabor response (6 orientations, OTSU + erosion) |
|:--:|:--:|:--:|
| ![palm lines](docs/images/palm-lines.png) | ![web palm](docs/images/web-palm-input.png) | ![gabor](docs/images/web-palm-gabor.png) |

---

## How it works

```
webcam frame ──► grayscale ──► histogram equalization
                        │
                        ├──► low-pass (Gaussian, FFT domain) + Laplacian  ──► enhanced print
                        │
                        └──► Gabor bank (6 orientations × 1 scale)
                                  └─► OTSU binarization ──► 2×2 erosion
                                        └─► remove_small_objects (min 40 px)
                                              └─► average response map
                                                    └─► ROI traced by mouse
                                                          └─► contour statistics
                                                                └─► reading
```

- **Preprocessing** — `Low_pass_Gausian_process()` builds a Gaussian mask in the
  frequency domain and multiplies it against the FFT of the image, then a
  Laplacian sharpens the ridges.
- **Gabor bank** — `gabor_wavelet()` generates the kernels exactly as described in
  the course guide (`kmax = π/2`, `f = √2`, `σ² = (2π)²`); each of the 6 oriented
  responses is thresholded with OTSU, eroded, and cleaned of small components.
- **Classification** — inside the user's ROI, the number of surviving contours
  decides *broken vs. continuous* (`> 5` contours ⇒ broken), and the summed
  contour area decides *short / normal / long*. Centroid position adds a second
  clause for the head line (imagination vs. balance) and the heart line
  (introverted vs. passionate).

Thresholds are calibrated for 640×480 camera frames.

---

## Project layout

```
Hand palm prints recognition/
├── run/                        # the runnable program
│   ├── 1.py                    #   main program (GUI + algorithm)
│   ├── Start_Palm_Reading.bat  #   one-click launcher for Windows
│   ├── Palmprint/              #   captures + preprocessing results (runtime, git-ignored)
│   └── Pictures/               #   GUI assets (palm.ico, introduce.png)
├── enhanced/                   # bonus task: same algorithm on web images
│   ├── run_web.py              #   headless re-run of 1.py's pipeline
│   ├── webpalm2.png, webpalm4.jpg
│   └── output/                 #   generated Gabor / ROI / per-line evidence
├── 原始掌纹素材/                # 297 palm BMP samples supplied with the course (128×128)
├── docs/
│   ├── images/                 #   screenshots used by this README
│   ├── make_docs_images.py     #   regenerates those screenshots
│   └── smoke_test.py           #   headless check of the pipeline (no camera needed)
├── requirements.txt
└── LICENSE
```

## Requirements

- Windows 10/11 (uses `cv2.CAP_DSHOW` and a `.bat` launcher)
- **Python 3.12+** — numpy 2.5 requires ≥3.12; tested on 3.13.7
- A webcam — optional, only for the live-capture step

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

**One click:** double-click `run\Start_Palm_Reading.bat`.

**Command line:**

```bat
cd run
python 1.py
```

1. **掌纹录入 / Capture Palm** — opens the camera. Hold an open, flat, evenly lit
   palm, press <kbd>Space</kbd> to save a frame to `Palmprint\1.bmp`, then close
   the window. The camera index is probed automatically, preferring an external
   USB camera over the built-in one.
2. **预处理展示 / Show Preprocessing** — pick `gabor滤波器` (Gabor filter) in the
   dropdown for the cleanest ridge map.
3. **开始看手相 / Start Palm Reading** — choose 生命线 (Life), 智慧线 (Head) or
   感情线 (Heart), then in the image window left-click several points along the
   line and double-click to close the polygon. The reading appears in the result
   box. Repeat per line.

Mouse controls inside the ROI window: left-click adds a point, right-click clears
the current trace, double-click closes the polygon.

Steps 2 and 3 pop up a dialog instead of raising a traceback when a prerequisite
is missing (no camera, no capture, no polygon yet).

## Bonus task — web images

`enhanced/run_web.py` replays the identical pipeline headlessly on palm photos
downloaded from the web, substituting a fixed polygon for the manual ROI so the
run is reproducible:

```bat
cd enhanced
python run_web.py
```

Results land in `enhanced/output/` (`webpalm*_gabor.png`, `webpalm*_roi.png`,
`webpalm*_line_*.png`).

## Verifying a change

`docs/smoke_test.py` executes everything in `1.py` above the GUI block, runs the
preprocessing and Gabor pipeline on a test image, and prints the result shape and
value range. It needs no camera or display:

```bat
venv\Scripts\python.exe docs\smoke_test.py
```

## Notes & limitations

- **ASCII paths only.** OpenCV on Windows cannot read/write files under non-ASCII
  paths, which is why the runnable folder is `run` and not a Chinese name.
- **Paths are relative to the script.** `1.py` changes into its own directory on
  start, so `Palmprint/` and `Pictures/` always resolve.
- ROI selection is manual, so results depend on how the polygon is drawn.
- Thresholds are tuned for 640×480 frames; other resolutions need recalibration.
- The Chinese UI strings and readings are kept as submitted for the course.
- **Heart-line branch metric (corrected):** the three heart-line branches all test
  the *average* contour-centroid x position — `< 225` → loyal, `225–275` →
  reserved/introverted, `> 275` → passionate-but-self-centred. The original code
  compared a **sum** of centroids for the first range (so the middle branch was
  effectively unreachable once a palm yielded two or more contours) and the
  centroid of only the *last* contour for the second. On the sample palm both
  versions still land on the same branch.

## Data & attribution

`原始掌纹素材/` is teaching material distributed with the course 0500091 (Big
Data Analysis). It is included here for educational use only, is not part of this
repository's MIT-licensed code, and remains subject to its original terms.

Note: the current code does not read `原始掌纹素材/` — it works on live camera
captures. The 297 samples are kept because they ship with the course.

The web test palm in `enhanced/` was downloaded for the bonus task; it is not
licensed under the MIT license either.

## License

Source code is released under the [MIT License](LICENSE).
