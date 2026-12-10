"""Marker detection and pose estimation."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import Camera, range_bearing
from .render import DICTIONARY


@dataclass
class Detection:
    marker_id: int
    corners: np.ndarray      # 4x2 pixels: top-left, top-right, bottom-right, bottom-left
    rvec: np.ndarray
    tvec: np.ndarray         # marker centre in the camera frame [m]
    range: float             # planar, robot frame [m]
    bearing: float           # planar, robot frame [rad], left positive
    reproj_error: float      # mean corner reprojection error [px]


def make_detector() -> cv2.aruco.ArucoDetector:
    params = cv2.aruco.DetectorParameters()
    # Sub-pixel corner refinement: pose accuracy depends almost entirely on
    # how precisely the four corners are located.
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(DICTIONARY, params)


def object_points(side_m: float) -> np.ndarray:
    """Marker corners in the marker frame, in the order the detector returns them."""
    s = side_m / 2
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)


def detect(img: np.ndarray, cam: Camera, side_m: float, detector=None,
           cam_offset_x: float = 0.0) -> list[Detection]:
    detector = detector or make_detector()
    corners, ids, _ = detector.detectMarkers(img)
    out: list[Detection] = []
    if ids is None:
        return out
    obj = object_points(side_m)
    for c, marker_id in zip(corners, ids.ravel()):
        c = c.reshape(4, 2).astype(np.float64)
        # SQPNP rather than IPPE_SQUARE: in OpenCV 5.0, IPPE_SQUARE returned invalid
        # rotations (huge or NaN values) for some perfectly symmetric views.
        ok, rvec, tvec = cv2.solvePnP(obj, c, cam.K, cam.dist, flags=cv2.SOLVEPNP_SQPNP)
        if not ok or not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)):
            continue
        proj, _ = cv2.projectPoints(obj, rvec, tvec, cam.K, cam.dist)
        err = float(np.mean(np.linalg.norm(proj.reshape(4, 2) - c, axis=1)))
        r, b = range_bearing(tvec.ravel(), cam_offset_x)
        out.append(Detection(int(marker_id), c, rvec.ravel(), tvec.ravel(), r, b, err))
    return out
