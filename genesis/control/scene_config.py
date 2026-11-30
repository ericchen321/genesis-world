"""Typed scene configuration shared by the neutral waypoint controller."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from .snap_contact import SnapContactConfig


DEFAULT_TABLE_COLOR_RGBA = (0.36, 0.38, 0.42, 1.0)


@dataclass(frozen=True)
class ObstacleFixtureConfig:
    type: Literal["obstacle"]
    position_m: tuple[float, float, float]
    size_m: tuple[float, float, float]


@dataclass(frozen=True)
class PlateFixtureConfig:
    type: Literal["plate"]
    position_m: tuple[float, float, float]
    radius_m: float
    thickness_m: float
    coup_friction: float


@dataclass(frozen=True)
class ContainerBoxFixtureConfig:
    type: Literal["container_box"]
    origin_m: tuple[float, float, float]
    inner_size_m: tuple[float, float, float]
    wall_thickness_m: float
    bottom_thickness_m: float
    coup_friction: float
    corner_radius_m: float = 0.0
    wall_color_rgba: tuple[float, float, float, float] = (0.80, 0.28, 0.24, 1.0)
    base_color_rgba: tuple[float, float, float, float] = (0.80, 0.28, 0.24, 1.0)


GoalFixtureConfig = ObstacleFixtureConfig | PlateFixtureConfig | ContainerBoxFixtureConfig


@dataclass(frozen=True)
class VerticalRodFixtureConfig:
    type: Literal["vertical_rod"]
    shaft_center_xy_m: tuple[float, float]
    base_z_m: float
    base_radius_m: float
    base_height_m: float
    shaft_radius_m: float
    shaft_bottom_z_m: float
    shaft_top_z_m: float
    head_radius_m: float
    head_height_m: float
    coup_friction: float
    head_shape: Literal["cylinder", "sphere"] = "cylinder"


@dataclass(frozen=True)
class HorizontalStandFixtureConfig:
    type: Literal["horizontal_stand"]
    base_position_m: tuple[float, float, float]
    base_size_m: tuple[float, float, float]
    post_position_m: tuple[float, float, float]
    post_size_m: tuple[float, float, float]
    stick_center_m: tuple[float, float, float]
    stick_radius_m: float
    stick_length_m: float
    coup_friction: float


SupportFixtureConfig = VerticalRodFixtureConfig | HorizontalStandFixtureConfig


@dataclass(frozen=True)
class DirectionalLightConfig:
    direction: tuple[float, float, float]
    color_rgb: tuple[float, float, float]
    intensity: float

    def __post_init__(self) -> None:
        direction = np.asarray(self.direction, dtype=np.float64)
        if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) == 0.0:
            raise ValueError("directional light direction must have three finite components and nonzero norm")
        color = np.asarray(self.color_rgb, dtype=np.float64)
        if color.shape != (3,) or not np.isfinite(color).all() or np.any(color < 0.0) or np.any(color > 1.0):
            raise ValueError("directional light color_rgb must have three finite components in [0, 1]")
        if not np.isfinite(self.intensity) or self.intensity < 0.0:
            raise ValueError("directional light intensity must be finite and nonnegative")


@dataclass(frozen=True)
class DeformableInstanceConfig:
    entity_name: str
    asset: str
    position_m: tuple[float, float, float]
    orientation_xyzw: tuple[float, float, float, float]
    scale: float | tuple[float, float, float] = 1.0
    friction_mu: float = 0.1


@dataclass(frozen=True, kw_only=True)
class SolverConfig:
    """Default accelerated FEM/SAP route, shared by every scene builder."""

    fem_floor_contact_type: str = "tet"
    max_rigid_fem_snap_constraints: int = 0
    enable_rigid_fem_snap_coarse_preconditioner: bool = False
    enable_rigid_fem_snap_coarse_all_materials: bool = False
    enable_qualification_post_final_sap_health: bool = False
    enable_qualification_safety_extrema: bool = False
    enable_fem_self_tet_contact: bool = False
    enable_fem_rigid_mode_deflation: bool = False
    enable_fem_material_coarse_preconditioner: bool = False
    enable_rigid_fem_contact_patch_preconditioner: bool = False
    enable_rigid_fem_contact_tet_schwarz_preconditioner: bool = False
    true_residual_probe_global_substep: int | None = None
    fem_linear_solver: str = "sparse_direct"
    fem_n_newton_iterations: int = 1
    fem_n_pcg_iterations: int = 500
    fem_n_linesearch_iterations: int = 0
    fem_pcg_rtol: float = 0.0
    fem_damping_alpha: float = 0.5
    fem_damping_beta: float = 5e-4
    sap_linear_solver: str = "sparse_direct"
    sap_n_sap_iterations: int = 4
    sap_n_pcg_iterations: int = 100
    sap_n_linesearch_iterations: int = 10
    sap_convergence_atol: float = 1e-5
    sap_convergence_rtol: float = 1e-3
    sap_linesearch_ftol: float = 1e-3
    sap_enriched_pcg_rtol: float = 1e-8
    sap_enriched_pcg_max_iterations: int = 200
    sap_enriched_max_partitions_per_component: int = 8
    sap_enriched_target_tets_per_partition: int = 128
    sap_enriched_pou_smoothing_steps: int = 3
    sap_enriched_qr_rtol: float = 1e-10
    sap_contact_schur_max_rows: int = 4096
    sap_contact_schur_regularization: float = 0.0
    sap_contact_schur_true_residual_rtol: float = 1e-3
    sap_contact_schur_true_residual_atol: float = 1e-8
    sap_contact_schur_max_refinement_steps: int = 0
    sap_contact_schur_compliance_cache_substeps: int = 40
    sap_contact_schur_compliance_cache_max_bytes: int = 2 * 1024**3
    sap_hydroelastic_stiffness: float | None = None
    sap_taud: float | None = None
    snap_contact: SnapContactConfig = SnapContactConfig()


@dataclass(frozen=True)
class SceneConfig(SolverConfig):
    initial_arm_position_rad: tuple[float, ...]
    initial_aperture_m: float
    object_asset: str
    object_position_m: tuple[float, float, float]
    object_orientation_xyzw: tuple[float, float, float, float]
    object_scale: float | tuple[float, float, float]
    object_friction_mu: float
    rigid_coup_friction: float
    goal_fixture: GoalFixtureConfig
    additional_deformables: tuple[DeformableInstanceConfig, ...] = ()
    table_size_m: tuple[float, float, float] = (0.80, 0.80, 0.05)
    table_position_m: tuple[float, float, float] = (0.30, 0.0, -0.025)
    table_color_rgba: tuple[float, float, float, float] = DEFAULT_TABLE_COLOR_RGBA
    table_coup_friction: float | None = None
    rigid_sdf_cell_size_m: float | None = None
    rigid_sdf_max_resolution: int | None = None
    arm_effort_cap_nm: float = 1000.0
    finger_force_cap_n: float = 2000.0
    arm_position_kp: float = 1000.0
    arm_position_kv: float = 50.0
    finger_position_kp: float = 2000.0
    finger_position_kv: float = 100.0
    support_fixture: SupportFixtureConfig | None = None
    gripper_color_rgba: tuple[float, float, float, float] | None = None
    ambient_light_rgb: tuple[float, float, float] = (0.10, 0.10, 0.10)
    directional_light_intensity_scale: float = 1.0
    fill_directional_lights: tuple[DirectionalLightConfig, ...] = ()
    robot_urdf: Path | None = None
    enable_completed_solver_health: bool = False

    def __post_init__(self) -> None:
        names = ("clawhauser", *(obj.entity_name for obj in self.additional_deformables))
        if len(names) != len(set(names)):
            raise ValueError("FEM entity names must be distinct")
        ambient = np.asarray(self.ambient_light_rgb, dtype=np.float64)
        if ambient.shape != (3,) or not np.isfinite(ambient).all() or np.any(ambient < 0.0) or np.any(ambient > 1.0):
            raise ValueError("ambient_light_rgb must have three finite components in [0, 1]")
        if len(self.fill_directional_lights) > 2:
            raise ValueError("at most two fill directional lights are supported")
        if not all(isinstance(light, DirectionalLightConfig) for light in self.fill_directional_lights):
            raise TypeError("fill_directional_lights must contain DirectionalLightConfig values")
        if not np.isfinite(self.fem_pcg_rtol) or self.fem_pcg_rtol < 0.0:
            raise ValueError("fem_pcg_rtol must be finite and nonnegative")
        for name in ("sap_hydroelastic_stiffness", "sap_taud"):
            value = getattr(self, name)
            if value is not None and (not np.isfinite(value) or value <= 0.0):
                raise ValueError(f"{name} must be finite and positive when provided")


@dataclass(frozen=True)
class CameraConfig:
    name: str
    resolution: tuple[int, int]
    position_m: tuple[float, float, float]
    lookat_m: tuple[float, float, float]
    fov_deg: float
    render_every_control_steps: int = 1
    video_fps: int | None = None
