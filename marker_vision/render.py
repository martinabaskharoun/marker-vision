"""Synthetic camera images: planar textures (markers, checkerboards) placed in 3D
and drawn with a perspective warp, plus blur, sensor noise and lighting changes.

Because every image is generated from a known pose, each detection can be
compared with the exact ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import Camera, MarkerPose

DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
MARGIN = 0.25  # white border around the marker, as a fraction of the marker side


@dataclass
class Effects:
    blur_sigma: float = 0.0      # Gaussian blur [px]
    noise_std: float = 0.0       # additive sensor noise [grey levels]
    gain: float = 1.0            # brightness scale (lighting)
    offset: float = 0.0          # brightness shift


def marker_texture(marker_id: int, px: int = 240) -> np.ndarray:
    """Marker image with a white quiet zone, as it would be printed."""
    m = cv2.aruco.generateImageMarker(DICTIONARY, marker_id, px)
    pad = int(round(MARGIN * px))
    return cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


def checkerboard_texture(cols: int, rows: int, square_px: int = 40) -> np.ndarray:
    """Board with cols x rows squares (so (cols-1) x (rows-1) inner corners)."""
    board = np.indices((rows, cols)).sum(axis=0) % 2
    img = np.kron(board, np.ones((square_px, square_px))).astype(np.uint8) * 255
    return cv2.copyMakeBorder(img, square_px, square_px, square_px, square_px,
                              cv2.BORDER_CONSTANT, value=255)


def background(cam: Camera, rng: np.random.Generator) -> np.ndarray:
    """Smooth grey gradient with some low-frequency texture, so the scene is not flat."""
    yy, xx = np.mgrid[0:cam.height, 0:cam.width].astype(np.float32)
    base = 110 + 40 * (yy / cam.height) + 15 * np.sin(xx / 57.0)
    blobs = cv2.GaussianBlur(rng.normal(0, 25, (cam.height, cam.width)).astype(np.float32), (0, 0), 15)
    return np.clip(base + blobs, 0, 255).astype(np.uint8)


def draw_plane(img: np.ndarray, texture: np.ndarray, width_m: float, height_m: float,
               pose: MarkerPose, cam: Camera) -> bool:
    """Warp `texture` (covering width_m x height_m, centred on the pose) into `img`.

    Returns False if any corner is behind the camera.
    """
    h, w = texture.shape[:2]
    corners_m = np.array([[-width_m / 2, height_m / 2, 0], [width_m / 2, height_m / 2, 0],
                          [width_m / 2, -height_m / 2, 0], [-width_m / 2, -height_m / 2, 0]])
    pc = pose.transform(corners_m)
    if np.any(pc[:, 2] <= 0.05):
        return False
    dst = cam.project(pc).astype(np.float32)
    # OpenCV puts pixel centres at integer coordinates, so the texture's outer
    # edges are at -0.5 and w-0.5, not 0 and w.
    src = np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]], np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    size = (img.shape[1], img.shape[0])
    warped = cv2.warpPerspective(texture, H, size, flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, size, flags=cv2.INTER_LINEAR)
    a = mask.astype(np.float32) / 255.0
    img[:] = (warped * a + img * (1 - a)).astype(np.uint8)
    return True


def apply_effects(img: np.ndarray, fx: Effects, rng: np.random.Generator) -> np.ndarray:
    out = img.astype(np.float32) * fx.gain + fx.offset
    if fx.blur_sigma > 0:
        out = cv2.GaussianBlur(out, (0, 0), fx.blur_sigma)
    if fx.noise_std > 0:
        out = out + rng.normal(0, fx.noise_std, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def render_markers(cam: Camera, markers: list[tuple[int, MarkerPose]], side_m: float,
                   fx: Effects, rng: np.random.Generator) -> np.ndarray:
    """Image of one or more markers. `side_m` is the black square's side length."""
    img = background(cam, rng)
    full = side_m * (1 + 2 * MARGIN)
    for marker_id, pose in markers:
        draw_plane(img, marker_texture(marker_id), full, full, pose, cam)
    return apply_effects(img, fx, rng)
