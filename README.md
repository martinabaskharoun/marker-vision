# marker-vision

A camera-based landmark sensor for a mobile robot, built with OpenCV: detect ArUco markers,
estimate their pose with PnP, and turn that into the range and bearing measurements that the EKF in
[amr-nav-stack](https://github.com/martinabaskharoun/amr-nav-stack) expects. The images are rendered
synthetically from known poses, so every estimate can be checked against the exact ground truth.

![detection](results/detection_example.png)

Detected outlines and 3D axes, with the estimate (red) and the ground truth (grey) for each marker.

## What it does

1. **Render** camera images of 15 cm markers at known 3D poses (pinhole camera, 640x480,
   f = 600 px, 56 deg field of view), with blur, sensor noise and lighting changes.
2. **Detect** markers with OpenCV's ArUco detector and sub-pixel corner refinement.
3. **Estimate pose** with `solvePnP` (SQPNP) and convert the marker position to planar range and
   bearing in the robot frame.
4. **Evaluate** accuracy against distance and viewing angle, and robustness to blur and noise.
5. **Fit a sensor model**: the measurement noise and a systematic bias, and test a bias correction
   on samples that were not used for fitting.
6. **Calibrate** the camera from checkerboard images (Zhang's method) and check how many views are needed.

## Results

Each distance uses 150 random views (marker turned up to 60 deg, within 20 deg of the image centre).

| Distance | Detected | Range bias | Range std | Bearing std |
|---|---|---|---|---|
| 1 m | 100 % | 0.3 cm | 0.2 cm | 0.014 deg |
| 2 m | 100 % | 1.5 cm | 1.2 cm | 0.017 deg |
| 3 m | 96 % | 4.6 cm | 3.1 cm | 0.018 deg |
| 4 m | 96 % | 6.9 cm | 7.0 cm | 0.020 deg |
| 5 m | 92 % | 11.5 cm | 6.8 cm | 0.018 deg |
| 6 m | 88 % | 16.4 cm | 9.3 cm | 0.020 deg |

![accuracy](results/accuracy.png)

**Range noise grows with distance squared.** The marker's size in the image falls as 1/d and the
distance is computed from that size, so a fixed corner error in pixels becomes a range error that grows
as d^2. The fit is sigma_r = 0.35 cm x d^2.

**Range is biased: the marker is estimated too far away.** The bias also grows as d^2 (0.46 cm x d^2),
reaching about 16 cm, or 2.7 %, at 6 m. At that distance the marker is only about 15 px wide, and blur
pulls the detected corners slightly inwards, so the marker looks smaller than it is.

**The bias can be corrected.** Subtracting the fitted bias halves the error at long range, measured on
new samples that were not used for the fit:

| Distance | Range RMSE, raw | Range RMSE, corrected |
|---|---|---|
| 2 m | 1.8 cm | 1.2 cm |
| 4 m | 9.7 cm | 6.7 cm |
| 6 m | 18.8 cm | 8.7 cm |

![bias correction](results/bias_correction.png)

**Bearing is very accurate (about 0.02 deg)**, because it only depends on where the marker appears in
the image, not on its size. On a real robot, lens distortion that is not fully calibrated and the
camera mounting angle would dominate the bearing error, so the EKF's assumption of 3 deg is conservative.

### Robustness

![robustness](results/robustness.png)

- Detection stays at 97-100 % up to 1 px of blur at any noise level, drops to 77-100 % at 1.5 px and to
  20-67 % at 2 px. Beyond 2.5 px almost nothing is detected. Motion blur is therefore the main risk on a
  moving robot, which argues for a short exposure time.
- Markers are detected up to 70 deg from head-on and lost at 75 deg.
- At 0.5 m about 10 % of markers are missed, because a marker near the image edge partly leaves the frame.

### Calibration

![calibration](results/calibration.png)

With 30 checkerboard views the focal length is recovered to 0.04 % and the principal point to 0.6 px
(reprojection RMS 0.18 px). Five views already give 0.5 % on the focal length, but the principal point is
still off by about 2 px.

## Using it with amr-nav-stack

The EKF there assumes a constant sigma_r = 10 cm and sigma_b = 3 deg. These measurements suggest a
distance-dependent range noise instead: about 1 cm at 2 m but 12 cm at 6 m. `results/sensor_model.json`
holds the fitted values. A natural next step is to make the EKF's measurement noise R depend on the
measured range and to apply the bias correction before the update.

## Running

```bash
pip install -r requirements.txt
python run_experiments.py           # all experiments and figures (about 2 minutes)
python run_experiments.py --quick   # fewer samples, about 30 s
python -m pytest -q                 # 10 tests
```

## Layout

```
marker_vision/
  camera.py       pinhole model, marker poses, range/bearing conversion
  render.py       synthetic images: markers, checkerboards, blur, noise, lighting
  detect.py       ArUco detection and PnP pose estimation
  calibrate.py    checkerboard views and camera calibration
  experiments.py  accuracy, robustness, bias fitting, calibration experiments
  viz.py          figures
tests/
run_experiments.py
```

## Known limitations

- The images are synthetic: no lens distortion, rolling shutter or reflections. The next step is to
  repeat the experiments with a real webcam and printed markers.
- For small markers, the orientation is sometimes flipped (the well-known ambiguity of a planar target
  seen from far away): in about 5 % of views the estimated tilt is off by roughly 60 deg. Range and
  bearing are not affected, which is why they are used for localization rather than the marker orientation.
- At 5-6 m the range errors form separate clusters rather than one spread, which makes the spread
  estimate jumpy there. I have not tracked down the cause yet.
- In OpenCV 5.0, `SOLVEPNP_IPPE_SQUARE` returned invalid rotations for some perfectly symmetric views,
  so the code uses `SOLVEPNP_SQPNP`, which was equally accurate in the tests.

## References

- S. Garrido-Jurado et al., *Automatic generation and detection of highly reliable fiducial markers
  under occlusion*, Pattern Recognition, 2014 (ArUco)
- Z. Zhang, *A flexible new technique for camera calibration*, IEEE TPAMI, 2000
- G. Terzakis, M. Lourakis, *A consistently fast and globally optimal solution to the
  perspective-n-point problem*, ECCV 2020 (SQPnP)

## License

MIT
