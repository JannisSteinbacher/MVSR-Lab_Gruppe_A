"""Unit tests for the floor-plane distance estimation."""

import math

from dl_autonomous_driving.ground_projection import GroundPlaneProjector
import pytest

# Intrinsics of the simulated 640x480 camera with 60 deg horizontal FOV.
FX = FY = 320.0 / math.tan(math.radians(30.0))
CX, CY = 320.0, 240.0
HEIGHT = 0.20


@pytest.fixture
def projector():
    return GroundPlaneProjector(FX, FY, CX, CY, HEIGHT, image_height=480)


def test_distance_matches_pinhole_geometry(projector):
    # A floor point 2 m ahead appears fy * h / z rows below the horizon.
    v = CY + FY * HEIGHT / 2.0
    point = projector.project(CX, v)
    assert point.z_forward == pytest.approx(2.0)
    assert point.x_right == pytest.approx(0.0)


def test_lateral_offset(projector):
    v = CY + FY * HEIGHT / 4.0
    u = CX + FX * 1.0 / 4.0
    point = projector.project(u, v)
    assert point.z_forward == pytest.approx(4.0)
    assert point.x_right == pytest.approx(1.0)


def test_pixels_at_or_above_horizon_are_not_projected(projector):
    assert projector.project(CX, CY) is None
    assert projector.project(CX, CY - 50.0) is None


def test_min_visible_distance_is_last_row(projector):
    expected = FY * HEIGHT / (479.0 - CY)
    assert projector.min_visible_distance == pytest.approx(expected)
    assert projector.is_cut_off_at_bottom(479.0)
    assert not projector.is_cut_off_at_bottom(400.0)


@pytest.mark.parametrize('pitch', [-0.05, -0.0124, 0.03])
def test_pitched_camera_round_trip(pitch):
    # Project a known floor point into the pitched camera, then back.
    projector = GroundPlaneProjector(FX, FY, CX, CY, HEIGHT, 480, pitch)
    distance, lateral = 5.0, -0.8
    # Rotate the level-frame point (x, h, z) into the pitched camera frame.
    y_cam = HEIGHT * math.cos(pitch) - distance * math.sin(pitch)
    z_cam = HEIGHT * math.sin(pitch) + distance * math.cos(pitch)
    u = CX + FX * lateral / z_cam
    v = CY + FY * y_cam / z_cam
    point = projector.project(u, v)
    assert point.z_forward == pytest.approx(distance)
    assert point.x_right == pytest.approx(lateral)


def test_upward_pitch_moves_horizon_down():
    projector = GroundPlaneProjector(FX, FY, CX, CY, HEIGHT, 480, -0.0124)
    assert projector.horizon_row == pytest.approx(CY + FY * math.tan(0.0124))
    assert projector.project(CX, CY + 3.0) is None


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        GroundPlaneProjector(FX, FY, CX, CY, 0.0, image_height=480)
    with pytest.raises(ValueError):
        GroundPlaneProjector(0.0, FY, CX, CY, HEIGHT, image_height=480)
