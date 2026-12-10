"""Camera calibration from checkerboard images (Zhang's method via OpenCV)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import Camera, MarkerPose, R_FACING, rot_y
from .render import Effects, apply_effects, background, checkerboard_texture, draw_plane


def rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


@dataclass
class CalibrationResult:
    K: np.ndarray
    dist: np.ndarray
    rms: float              # reprojection RMS [px]
    n_images: int


def board_views(cam: Camera, n: int, rng: np.random.Generator, cols: int = 10, rows: int = 7,
                square_m: float = 0.03, fx: Effects | None = None) -> tuple[list[np.ndarray], float]:
    """Render n views of a board tilted in different directions.

    Calibration needs varied orientations: a board always seen head-on cannot
    separate focal length from distance.
    """
    tex = checkerboard_texture(cols, rows)
    w_m = (cols + 2) * square_m  # texture includes a one-square white border
    h_m = (rows + 2) * square_m
    fx = fx or Effects(blur_sigma=0.6, noise_std=3.0)
    images = []
    while len(images) < n:
        R = R_FACING @ rot_y(rng.uniform(-0.6, 0.6)) @ rot_x(rng.uniform(-0.6, 0.6))
        t = np.array([rng.uniform(-0.1, 0.1), rng.uniform(-0.08, 0.08), rng.uniform(0.55, 0.9)])
        img = background(cam, rng)
        if draw_plane(img, tex, w_m, h_m, MarkerPose(R, t), cam):
            images.append(apply_effects(img, fx, rng))
    return images, square_m


def calibrate(images: list[np.ndarray], square_m: float, cols: int = 10, rows: int = 7) -> CalibrationResult:
    pattern = (cols - 1, rows - 1)
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_m
    obj_pts, img_pts = [], []
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for img in images:
        found, corners = cv2.findChessboardCorners(img, pattern)
        if not found:
            continue
        corners = cv2.cornerSubPix(img, corners, (5, 5), (-1, -1), crit)
        obj_pts.append(objp)
        img_pts.append(corners)
    if len(obj_pts) < 5:
        raise RuntimeError(f"only {len(obj_pts)} usable views, need at least 5")
    h, w = images[0].shape[:2]
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, (w, h), None, None)
    return CalibrationResult(K, dist.ravel(), float(rms), len(obj_pts))
