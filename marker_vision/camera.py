"""Pinhole camera model and marker poses.

Camera frame: x right, y down, z forward (OpenCV convention).
Robot frame: x forward, y left (planar), as in amr-nav-stack.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Camera:
    width: int = 640
    height: int = 480
    fx: float = 600.0
    fy: float = 600.0
    cx: float = 320.0
    cy: float = 240.0
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]])

    @property
    def hfov_deg(self) -> float:
        return float(np.degrees(2 * np.arctan(self.width / (2 * self.fx))))

    def project(self, points_cam: np.ndarray) -> np.ndarray:
        """Project Nx3 camera-frame points to Nx2 pixels (no distortion)."""
        p = np.asarray(points_cam, dtype=float)
        uv = (self.K @ p.T).T
        return uv[:, :2] / uv[:, 2:3]


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


# Marker facing the camera: marker x = camera x, marker y (up) = -camera y,
# marker normal (z) points back at the camera.
R_FACING = np.array([[1.0, 0.0, 0.0],
                     [0.0, -1.0, 0.0],
                     [0.0, 0.0, -1.0]])


@dataclass
class MarkerPose:
    """Pose of a marker in the camera frame."""
    R: np.ndarray   # 3x3, columns are the marker axes in camera coordinates
    t: np.ndarray   # 3, marker centre in camera coordinates [m]

    def transform(self, pts_marker: np.ndarray) -> np.ndarray:
        return (self.R @ np.asarray(pts_marker, float).T).T + self.t


def marker_pose(distance: float, yaw: float = 0.0, lateral: float = 0.0,
                height: float = 0.0) -> MarkerPose:
    """Marker `distance` m ahead, shifted `lateral` m to the right (camera x),
    `height` m down (camera y), turned by `yaw` rad about its vertical axis."""
    return MarkerPose(R_FACING @ rot_y(yaw), np.array([lateral, height, distance], float))


def range_bearing(t_cam: np.ndarray, cam_offset_x: float = 0.0) -> tuple[float, float]:
    """Planar range and bearing of a point in the robot frame.

    The camera looks along the robot's x axis and sits `cam_offset_x` m ahead
    of the robot centre. Bearing is positive to the left, as in the EKF.
    """
    x_r = t_cam[2] + cam_offset_x
    y_r = -t_cam[0]
    return float(np.hypot(x_r, y_r)), float(np.arctan2(y_r, x_r))
