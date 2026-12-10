"""Experiments: accuracy vs distance and viewing angle, robustness to blur and
noise, and calibration accuracy vs number of views."""

from __future__ import annotations

import numpy as np

from .calibrate import board_views, calibrate
from .camera import Camera, marker_pose, range_bearing
from .detect import detect, make_detector
from .render import Effects, render_markers

SIDE_M = 0.15                                    # printed marker size (black square)
DEFAULT_FX = Effects(blur_sigma=0.6, noise_std=3.0)


def _trial(cam, pose, fx, rng, detector, marker_id=7):
    img = render_markers(cam, [(marker_id, pose)], SIDE_M, fx, rng)
    dets = [d for d in detect(img, cam, SIDE_M, detector) if d.marker_id == marker_id]
    gt_r, gt_b = range_bearing(pose.t)
    if not dets:
        return None
    d = dets[0]
    return d.range - gt_r, float(np.angle(np.exp(1j * (d.bearing - gt_b))))


def random_pose(distance, rng, max_yaw=np.deg2rad(60), max_bearing=np.deg2rad(20)):
    yaw = rng.uniform(-max_yaw, max_yaw)
    lateral = distance * np.tan(rng.uniform(-max_bearing, max_bearing))
    height = rng.uniform(-0.1, 0.1)
    return marker_pose(distance, yaw, lateral, height)


def accuracy_vs_distance(cam: Camera, rng, distances=np.arange(0.5, 6.01, 0.5), n=60):
    """Range and bearing errors over random viewing angles at each distance."""
    det = make_detector()
    rows = []
    for d in distances:
        errs = [_trial(cam, random_pose(d, rng), DEFAULT_FX, rng, det) for _ in range(n)]
        ok = np.array([e for e in errs if e is not None])
        rows.append({
            "distance_m": float(d),
            "detection_rate": len(ok) / n,
            "range_bias_m": float(ok[:, 0].mean()) if len(ok) else np.nan,
            "range_std_m": float(ok[:, 0].std()) if len(ok) else np.nan,
            "bearing_std_deg": float(np.degrees(ok[:, 1].std())) if len(ok) else np.nan,
            "range_errors": ok[:, 0].tolist() if len(ok) else [],
        })
    return rows


def fit_noise_model(rows):
    """Fit sigma_r(d) = b * d^2 and a constant sigma_b to the measured spread.

    Range noise grows roughly with d^2: the marker shrinks in the image as 1/d,
    and distance comes from its apparent size, so a fixed corner error in pixels
    turns into a range error proportional to d^2.
    """
    d = np.array([r["distance_m"] for r in rows])
    s = np.array([r["range_std_m"] for r in rows])
    ok = np.isfinite(s)
    b = float(np.sum(s[ok] * d[ok] ** 2) / np.sum(d[ok] ** 4))
    sb = np.nanmedian([r["bearing_std_deg"] for r in rows])
    return {"sigma_r_b_per_m": b, "sigma_b_deg": float(sb)}


def fit_bias_model(rows):
    """Fit the systematic range error as bias(d) = c * d^2 (least squares through 0)."""
    d = np.array([r["distance_m"] for r in rows])
    b = np.array([r["range_bias_m"] for r in rows])
    ok = np.isfinite(b)
    return float(np.sum(b[ok] * d[ok] ** 2) / np.sum(d[ok] ** 4))


def correct_range(r_measured, c):
    """Remove the fitted bias. Uses the measured range, since the true one is unknown."""
    return r_measured - c * r_measured ** 2


def correction_test(cam: Camera, rng, c, distances=(1, 2, 3, 4, 5, 6), n=100):
    """Range RMSE before and after bias correction on fresh samples (not used for fitting)."""
    det = make_detector()
    rows = []
    for d in distances:
        raw, cor = [], []
        for _ in range(n):
            pose = random_pose(d, rng)
            img = render_markers(cam, [(7, pose)], SIDE_M, DEFAULT_FX, rng)
            dets = [x for x in detect(img, cam, SIDE_M, det) if x.marker_id == 7]
            if not dets:
                continue
            gt = range_bearing(pose.t)[0]
            raw.append(dets[0].range - gt)
            cor.append(correct_range(dets[0].range, c) - gt)
        raw, cor = np.array(raw), np.array(cor)
        rows.append({"distance_m": float(d),
                     "rmse_raw_m": float(np.sqrt(np.mean(raw ** 2))),
                     "rmse_corrected_m": float(np.sqrt(np.mean(cor ** 2))),
                     "bias_raw_m": float(raw.mean()), "bias_corrected_m": float(cor.mean())})
    return rows


def accuracy_vs_angle(cam: Camera, rng, yaws_deg=np.arange(0, 76, 5), distance=2.0, n=40):
    det = make_detector()
    rows = []
    for y in yaws_deg:
        errs = []
        for _ in range(n):
            sign = rng.choice([-1, 1])
            errs.append(_trial(cam, marker_pose(distance, sign * np.deg2rad(y)), DEFAULT_FX, rng, det))
        ok = np.array([e for e in errs if e is not None])
        rows.append({"yaw_deg": float(y), "detection_rate": len(ok) / n,
                     "range_rmse_m": float(np.sqrt((ok[:, 0] ** 2).mean())) if len(ok) else np.nan})
    return rows


def robustness(cam: Camera, rng, blurs=(0, 0.5, 1, 1.5, 2, 2.5, 3), noises=(0, 5, 10, 20, 30, 40),
               distance=3.0, n=30):
    """Detection rate on a grid of blur x noise at a fixed, moderately hard pose."""
    det = make_detector()
    rate = np.zeros((len(blurs), len(noises)))
    for i, b in enumerate(blurs):
        for j, s in enumerate(noises):
            fx = Effects(blur_sigma=b, noise_std=s)
            hits = sum(_trial(cam, random_pose(distance, rng, max_yaw=np.deg2rad(30)), fx, rng, det) is not None
                       for _ in range(n))
            rate[i, j] = hits / n
    return {"blurs": list(blurs), "noises": list(noises), "detection_rate": rate.tolist()}


def calibration_vs_views(cam: Camera, rng, counts=(5, 8, 12, 20, 30), repeats=5):
    rows = []
    for n in counts:
        fx_err, cx_err, rms = [], [], []
        for _ in range(repeats):
            imgs, sq = board_views(cam, n, rng)
            res = calibrate(imgs, sq)
            fx_err.append(abs(res.K[0, 0] - cam.fx) / cam.fx * 100)
            cx_err.append(abs(res.K[0, 2] - cam.cx))
            rms.append(res.rms)
        rows.append({"views": n, "fx_error_pct": float(np.mean(fx_err)),
                     "cx_error_px": float(np.mean(cx_err)), "rms_px": float(np.mean(rms))})
    return rows
