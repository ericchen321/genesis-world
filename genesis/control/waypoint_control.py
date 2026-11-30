"""Waypoint interpolation and inverse-kinematics inputs for manipulation tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .scene_config import HorizontalStandFixtureConfig, PlateFixtureConfig, SupportFixtureConfig, VerticalRodFixtureConfig


@dataclass(frozen=True)
class IKConfig:
    respect_joint_limit: bool
    max_solver_iters: int
    damping: float
    pos_tol: float
    rot_tol: float
    max_step_size: float


@dataclass(frozen=True)
class Waypoint:
    step: int
    xyz_m: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float]
    aperture_m: float


def _tuple_floats(values: Sequence[float]) -> tuple[float, ...]:
    return tuple(float(value) for value in values)


def _support_fixture(payload: dict[str, object] | None) -> SupportFixtureConfig | None:
    if payload is None:
        return None
    if payload["type"] == "horizontal_stand":
        return HorizontalStandFixtureConfig(
            type="horizontal_stand",
            base_position_m=tuple(_tuple_floats(payload["base_position_m"])),
            base_size_m=tuple(_tuple_floats(payload["base_size_m"])),
            post_position_m=tuple(_tuple_floats(payload["post_position_m"])),
            post_size_m=tuple(_tuple_floats(payload["post_size_m"])),
            stick_center_m=tuple(_tuple_floats(payload["stick_center_m"])),
            stick_radius_m=float(payload["stick_radius_m"]),
            stick_length_m=float(payload["stick_length_m"]),
            coup_friction=float(payload["coup_friction"]),
        )
    if payload["type"] != "vertical_rod":
        raise ValueError(f"unsupported support fixture type: {payload['type']!r}")
    return VerticalRodFixtureConfig(
        type="vertical_rod",
        shaft_center_xy_m=tuple(_tuple_floats(payload["shaft_center_xy_m"])),
        base_z_m=float(payload["base_z_m"]),
        base_radius_m=float(payload["base_radius_m"]),
        base_height_m=float(payload["base_height_m"]),
        shaft_radius_m=float(payload["shaft_radius_m"]),
        shaft_bottom_z_m=float(payload["shaft_bottom_z_m"]),
        shaft_top_z_m=float(payload["shaft_top_z_m"]),
        head_radius_m=float(payload["head_radius_m"]),
        head_height_m=float(payload["head_height_m"]),
        coup_friction=float(payload["coup_friction"]),
        head_shape=str(payload.get("head_shape", "cylinder")),
    )


def _normalized(quaternion: Sequence[float]) -> np.ndarray:
    value = np.asarray(tuple(quaternion), dtype=np.float64)
    norm = float(np.linalg.norm(value))
    return value / norm


def _slerp(first: np.ndarray, second: np.ndarray, fraction: float) -> np.ndarray:
    dot = float(np.clip(np.dot(first, second), -1.0, 1.0))
    if dot > 0.9995:
        return _normalized((1.0 - fraction) * first + fraction * second)
    angle = float(np.arccos(dot))
    sine = float(np.sin(angle))
    return _normalized(
        (
            np.sin((1.0 - fraction) * angle) / sine * first
            + np.sin(fraction * angle) / sine * second
        )
    )


def _interpolate_quaternions(waypoints: tuple[Waypoint, ...], horizon: int) -> np.ndarray:
    normalized = [_normalized(waypoint.quat_wxyz) for waypoint in waypoints]
    aligned = [normalized[0]]
    for quaternion in normalized[1:]:
        aligned.append(-quaternion if np.dot(aligned[-1], quaternion) < 0.0 else quaternion)
    result = np.empty((horizon, 4), dtype=np.float64)
    steps = np.asarray([waypoint.step for waypoint in waypoints], dtype=np.int64)
    for step in range(horizon):
        if step <= steps[0]:
            result[step] = normalized[0]
            continue
        if step >= steps[-1]:
            result[step] = normalized[-1]
            continue
        upper = int(np.searchsorted(steps, step, side="right"))
        lower = upper - 1
        fraction = (step - steps[lower]) / float(steps[upper] - steps[lower])
        result[step] = _slerp(aligned[lower], aligned[upper], fraction)
    return result
