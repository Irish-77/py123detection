"""Which boxes a rig can see, and the gap that makes the question worth asking.

This filter decides whether an annotated object counts against a camera-only detector. On Waymo's
five forward-facing cameras it removes about a third of the annotations, so getting it wrong moves
every number from that dataset. Until now it was reachable only through the data-gated dataset
fixtures, which cannot run without converted 123D logs on disk.

The geometry here is written out rather than taken from ``tests/fakes.py``: ``core`` needs nothing
but py123d and numpy, and a test for it should not pull the image stack in. Cameras follow
OpenCV axes, x right, y down, z forward, so a camera at ego yaw 0 maps ego ``(x, y, z)`` to
``(-y, -z, x)``. With ``fx`` at half the width, the horizontal half-field of view is exactly 45
degrees, which keeps every expectation below a round number.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from py123detection.core.visibility import (
    FULL_COVERAGE_DEG,
    MIN_DEPTH_M,
    CameraView,
    RigVisibility,
    coverage_degrees,
    rig_visibility,
)

WIDTH, HEIGHT, FOCAL = 800, 600, 400.0
#: fx = width / 2, so atan(width / 2 fx) is atan(1).
HALF_FOV = np.pi / 4

INTRINSICS = np.array([[FOCAL, 0.0, WIDTH / 2], [0.0, FOCAL, HEIGHT / 2], [0.0, 0.0, 1.0]])


def camera_to_ego(yaw: float, position=(0.0, 0.0, 0.0)) -> np.ndarray:
    """A camera at the origin looking along ego yaw ``yaw``, level with the ground."""
    forward = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    right = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
    down = np.array([0.0, 0.0, -1.0])
    matrix = np.eye(4)
    matrix[:3, :3] = np.stack([right, down, forward], axis=1)
    matrix[:3, 3] = position
    return matrix


def view(yaw: float, half_fov: float = HALF_FOV, name: str = "cam") -> CameraView:
    pose = camera_to_ego(yaw)
    return CameraView(
        name=name,
        bearing=yaw,
        half_fov=half_fov,
        ego_to_camera=np.linalg.inv(pose),
        intrinsics=INTRINSICS,
        width=WIDTH,
        height=HEIGHT,
    )


def rig(*yaws: float) -> RigVisibility:
    views = tuple(view(yaw, name=f"cam{index}") for index, yaw in enumerate(yaws))
    return RigVisibility(views=views, coverage_deg=coverage_degrees(views))


def corners(center, size=(1.0, 1.0, 1.0)) -> np.ndarray:
    """The eight corners of an axis-aligned box, which is all this filter needs."""
    signs = np.array(list(itertools.product([1.0, -1.0], repeat=3)))
    return np.asarray(center, dtype=np.float64) + signs * (np.asarray(size, dtype=np.float64) / 2.0)


class TestCoverage:
    """How much of the circle a rig sees, which is what decides whether the filter runs at all."""

    def test_no_cameras_cover_nothing(self) -> None:
        assert coverage_degrees([]) == 0.0

    def test_one_camera_covers_its_field_of_view(self) -> None:
        assert coverage_degrees([view(0.0)]) == pytest.approx(90.0)

    def test_an_arc_across_zero_is_not_lost(self) -> None:
        """A camera looking along +x has its arc split by the wrap at 0, and both halves count."""
        assert coverage_degrees([view(0.0)]) == pytest.approx(coverage_degrees([view(np.pi)]))

    def test_overlap_is_counted_once(self) -> None:
        """Two cameras pointed the same way see no more of the world than one of them."""
        assert coverage_degrees([view(0.0), view(0.0)]) == pytest.approx(90.0)

    def test_a_partial_overlap_is_the_union(self) -> None:
        """45 degrees apart with 90 degrees each: 135, not 180."""
        assert coverage_degrees([view(0.0), view(np.pi / 4)]) == pytest.approx(135.0)

    def test_disjoint_cameras_add_up(self) -> None:
        assert coverage_degrees([view(0.0), view(np.pi)]) == pytest.approx(180.0)

    def test_four_cameras_ring_the_vehicle(self) -> None:
        yaws = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]
        assert coverage_degrees([view(yaw) for yaw in yaws]) == pytest.approx(360.0)


class TestFullCircleShortCircuit:
    """A rig with no blind sector makes the filter a no-op, and that is decided by coverage alone."""

    def test_the_threshold_is_inclusive(self) -> None:
        assert RigVisibility(views=(), coverage_deg=FULL_COVERAGE_DEG).covers_full_circle
        assert not RigVisibility(views=(), coverage_deg=FULL_COVERAGE_DEG - 0.1).covers_full_circle

    def test_rigs_are_allowed_to_fall_short_of_360(self) -> None:
        """Cameras are built to overlap rather than tile, so the bar is under a full turn."""
        assert FULL_COVERAGE_DEG < 360.0

    def test_coverage_decides_not_the_cameras(self) -> None:
        """One forward camera, but the rig claims the full circle: a box behind is still visible.

        Pinned because the short-circuit is the filter's only fast path, and a mistake in it would
        silently keep every box on every dataset.
        """
        claimed = RigVisibility(views=(view(0.0),), coverage_deg=360.0)
        behind = np.array([-10.0, 0.0, 0.0])
        assert claimed.sees_center(behind)
        assert claimed.sees_corners(corners(behind))

    def test_without_the_short_circuit_the_same_box_is_invisible(self) -> None:
        honest = rig(0.0)
        behind = np.array([-10.0, 0.0, 0.0])
        assert not honest.covers_full_circle
        assert not honest.sees_center(behind)
        assert not honest.sees_corners(corners(behind))


class TestSeesCenter:
    """The cheap test: is the box's bearing inside some camera's horizontal field of view."""

    def test_straight_ahead_is_seen(self) -> None:
        assert rig(0.0).sees_center(np.array([10.0, 0.0, 0.0]))

    def test_just_inside_the_edge_is_seen(self) -> None:
        bearing = HALF_FOV - 0.01
        assert rig(0.0).sees_center(np.array([np.cos(bearing) * 10, np.sin(bearing) * 10, 0.0]))

    def test_just_outside_the_edge_is_not(self) -> None:
        bearing = HALF_FOV + 0.01
        assert not rig(0.0).sees_center(np.array([np.cos(bearing) * 10, np.sin(bearing) * 10, 0.0]))

    def test_a_bearing_either_side_of_pi_is_the_same_bearing(self) -> None:
        """The angle difference is wrapped, so a rear camera sees a box at -pi and at +pi alike.

        Without the wrap these two offsets are about 2 pi apart and the box behind the vehicle is
        dropped by the one camera pointed at it.
        """
        rear = rig(np.pi)
        for bearing in (np.pi - 0.05, -np.pi + 0.05):
            assert rear.sees_center(np.array([np.cos(bearing) * 10, np.sin(bearing) * 10, 0.0]))

    def test_elevation_is_ignored(self) -> None:
        """It is a bearing test. A box far above the camera still counts as seen."""
        assert rig(0.0).sees_center(np.array([10.0, 0.0, 50.0]))

    def test_any_one_camera_is_enough(self) -> None:
        assert rig(0.0, np.pi).sees_center(np.array([-10.0, 0.0, 0.0]))


class TestSeesCorners:
    """The strict test: does any of the eight corners land inside an image."""

    def test_a_box_in_front_is_seen(self) -> None:
        assert rig(0.0).sees_corners(corners([10.0, 0.0, 0.0]))

    def test_a_box_behind_the_camera_is_not(self) -> None:
        assert not rig(0.0).sees_corners(corners([-10.0, 0.0, 0.0]))

    def test_a_box_at_the_camera_is_not(self) -> None:
        """Every corner is nearer than the depth floor, so nothing is in front to project."""
        assert MIN_DEPTH_M > 0.0
        assert not rig(0.0).sees_corners(corners([0.0, 0.0, 0.0], size=(0.05, 0.05, 0.05)))

    def test_a_box_beside_the_image_is_not(self) -> None:
        assert not rig(0.0).sees_corners(corners([10.0, 30.0, 0.0]))

    def test_one_corner_inside_is_enough(self) -> None:
        """A box leaving the frame is still a box the camera saw part of."""
        straddling = corners([10.0, 10.5, 0.0], size=(0.2, 2.0, 0.2))
        assert rig(0.0).sees_corners(straddling)

    def test_it_accounts_for_elevation_where_the_centre_test_does_not(self) -> None:
        """A box high above the camera: in bearing, but off the top of the image."""
        overhead = np.array([10.0, 0.0, 50.0])
        assert rig(0.0).sees_center(overhead)
        assert not rig(0.0).sees_corners(corners(overhead))

    def test_and_the_centre_test_is_the_stricter_one_at_the_horizontal_edge(self) -> None:
        """Neither mode contains the other, which is worth knowing before picking one.

        The centre sits past the field of view while part of the box is still imaged.
        """
        straddling = [10.0, 10.5, 0.0]
        assert not rig(0.0).sees_center(np.array(straddling))
        assert rig(0.0).sees_corners(corners(straddling, size=(0.2, 2.0, 0.2)))


class TestModeDispatch:
    def test_center_and_corners_route_to_their_own_test(self) -> None:
        overhead = np.array([10.0, 0.0, 50.0])
        assert rig(0.0).sees("center", overhead, corners(overhead))
        assert not rig(0.0).sees("corners", overhead, corners(overhead))

    def test_an_unknown_mode_names_the_ones_that_exist(self) -> None:
        with pytest.raises(ValueError, match="center"):
            rig(0.0).sees("centre", np.zeros(3), corners([10.0, 0.0, 0.0]))


def fake_scene(*yaws: float, names=None):
    """A scene exposing only what :func:`rig_visibility` reads from one."""
    names = names or [f"cam{index}" for index in range(len(yaws))]
    cameras = {
        name: SimpleNamespace(
            metadata=SimpleNamespace(
                camera_to_imu_se3=SimpleNamespace(transformation_matrix=camera_to_ego(yaw)),
                intrinsics=SimpleNamespace(camera_matrix=INTRINSICS),
                width=WIDTH,
                height=HEIGHT,
            )
        )
        for name, yaw in zip(names, yaws)
    }
    return SimpleNamespace(get_camera_at_iteration=lambda iteration, name: cameras.get(name))


class TestReadingARig:
    """Turning a log's camera metadata into the geometry above."""

    def test_bearing_and_field_of_view_come_from_the_metadata(self) -> None:
        visibility = rig_visibility(fake_scene(0.0, np.pi / 2), ["cam0", "cam1"])
        assert [v.name for v in visibility.views] == ["cam0", "cam1"]
        assert visibility.views[0].bearing == pytest.approx(0.0)
        assert visibility.views[1].bearing == pytest.approx(np.pi / 2)
        assert visibility.views[0].half_fov == pytest.approx(HALF_FOV)

    def test_a_camera_the_log_does_not_have_is_skipped(self) -> None:
        """A rig table may name more cameras than a given log recorded."""
        visibility = rig_visibility(fake_scene(0.0), ["cam0", "missing"])
        assert [v.name for v in visibility.views] == ["cam0"]
        assert visibility.coverage_deg == pytest.approx(90.0)

    def test_no_cameras_at_all_sees_nothing(self) -> None:
        visibility = rig_visibility(fake_scene(), ["cam0"])
        assert visibility.views == ()
        assert not visibility.covers_full_circle
        assert not visibility.sees_center(np.array([10.0, 0.0, 0.0]))

    def test_the_margin_widens_each_camera(self) -> None:
        """So a box a fraction of a degree past the edge is not dropped over rounding."""
        bearing = HALF_FOV + np.deg2rad(1.0)
        box = np.array([np.cos(bearing) * 10, np.sin(bearing) * 10, 0.0])
        assert not rig_visibility(fake_scene(0.0), ["cam0"]).sees_center(box)
        assert rig_visibility(fake_scene(0.0), ["cam0"], margin_deg=2.0).sees_center(box)

    def test_the_margin_counts_towards_coverage(self) -> None:
        plain = rig_visibility(fake_scene(0.0), ["cam0"])
        widened = rig_visibility(fake_scene(0.0), ["cam0"], margin_deg=5.0)
        assert widened.coverage_deg == pytest.approx(plain.coverage_deg + 10.0)

    def test_the_ego_to_camera_transform_is_the_inverse_of_the_metadata(self) -> None:
        """Corner projection depends on it, and an un-inverted pose puts boxes behind the camera."""
        visibility = rig_visibility(fake_scene(0.0), ["cam0"])
        product = visibility.views[0].ego_to_camera @ camera_to_ego(0.0)
        assert np.allclose(product, np.eye(4))
