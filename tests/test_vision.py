import numpy as np
import pytest

from marker_vision.calibrate import board_views, calibrate
from marker_vision.camera import Camera, marker_pose, range_bearing
from marker_vision.detect import detect, object_points
from marker_vision.experiments import correct_range, fit_bias_model
from marker_vision.render import Effects, render_markers

CAM = Camera()
SIDE = 0.15
CLEAN = Effects()


def test_point_on_optical_axis_projects_to_principal_point():
    uv = CAM.project(np.array([[0.0, 0.0, 3.0]]))
    np.testing.assert_allclose(uv, [[CAM.cx, CAM.cy]])


def test_range_bearing_signs():
    # camera x points right, robot y points left: a point to the right has negative bearing
    r, b = range_bearing(np.array([1.0, 0.0, 1.0]))
    assert np.isclose(r, np.sqrt(2)) and np.isclose(b, -np.pi / 4)
    r, b = range_bearing(np.array([0.0, 0.5, 2.0]), cam_offset_x=0.2)
    assert np.isclose(r, 2.2) and np.isclose(b, 0.0)  # height does not count, offset does


@pytest.mark.parametrize("distance,yaw,lateral", [(1.0, 0.0, 0.0), (1.5, 0.6, 0.3), (2.5, -0.8, -0.4)])
def test_clean_render_gives_accurate_pose(distance, yaw, lateral):
    rng = np.random.default_rng(0)
    pose = marker_pose(distance, yaw, lateral)
    dets = detect(render_markers(CAM, [(5, pose)], SIDE, CLEAN, rng), CAM, SIDE)
    assert [d.marker_id for d in dets] == [5]
    r_gt, b_gt = range_bearing(pose.t)
    assert abs(dets[0].range - r_gt) < 0.01 * distance ** 2 + 0.005
    assert abs(dets[0].bearing - b_gt) < np.deg2rad(0.2)
    assert dets[0].reproj_error < 0.5


def test_corner_order_matches_object_points():
    # if the order were wrong, PnP would fit badly and the reprojection error would be large
    rng = np.random.default_rng(1)
    img = render_markers(CAM, [(9, marker_pose(1.2, 0.3, 0.1))], SIDE, CLEAN, rng)
    d = detect(img, CAM, SIDE)[0]
    assert object_points(SIDE).shape == (4, 3) and d.reproj_error < 0.5


def test_several_markers_keep_their_ids():
    rng = np.random.default_rng(2)
    markers = [(1, marker_pose(1.5, 0.0, -0.4)), (2, marker_pose(2.0, 0.3, 0.4))]
    dets = detect(render_markers(CAM, markers, SIDE, CLEAN, rng), CAM, SIDE)
    assert sorted(d.marker_id for d in dets) == [1, 2]


def test_empty_image_and_marker_behind_camera():
    rng = np.random.default_rng(3)
    assert detect(render_markers(CAM, [], SIDE, CLEAN, rng), CAM, SIDE) == []
    behind = marker_pose(-1.0)
    assert detect(render_markers(CAM, [(4, behind)], SIDE, CLEAN, rng), CAM, SIDE) == []


def test_bias_model_recovers_quadratic_bias():
    rows = [{"distance_m": d, "range_bias_m": 0.004 * d ** 2} for d in (1, 2, 3, 4)]
    c = fit_bias_model(rows)
    assert np.isclose(c, 0.004)
    assert abs(correct_range(4.0 + 0.004 * 16, c) - 4.0) < 0.01


def test_calibration_recovers_intrinsics():
    rng = np.random.default_rng(4)
    images, square = board_views(CAM, 15, rng)
    res = calibrate(images, square)
    assert abs(res.K[0, 0] - CAM.fx) / CAM.fx < 0.01
    assert abs(res.K[0, 2] - CAM.cx) < 3 and abs(res.K[1, 2] - CAM.cy) < 3
    assert res.rms < 0.5
