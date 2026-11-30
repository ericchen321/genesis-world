"""The shared in-process Genesis scene builder used by waypoint control."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

import genesis as gs

from .assets.deformable_object import DeformableObjectAsset, load_deformable_object_asset
from .robot_joints import ARM_JOINT_NAMES, FINGER_JOINT_NAMES
from .snap_contact import SnapContactController
from .scene_config import (
    ContainerBoxFixtureConfig,
    DeformableInstanceConfig,
    DEFAULT_TABLE_COLOR_RGBA,
    DirectionalLightConfig,
    GoalFixtureConfig,
    HorizontalStandFixtureConfig,
    ObstacleFixtureConfig,
    PlateFixtureConfig,
    SolverConfig,
    SupportFixtureConfig,
    VerticalRodFixtureConfig,
)


ROBOT_ENTITY_NAME = "airbot_play_g2"
FEM_ENTITY_NAME = "clawhauser"
TABLE_ENTITY_NAME = "table"
OBSTACLE_ENTITY_NAME = "obstacle"
ARM_ACTUATOR_EFFORT_CAP_NM = 1000.0
FINGER_ACTUATOR_FORCE_CAP_N = 2000.0
ARM_POSITION_KP = 1000.0
ARM_POSITION_KV = 50.0
FINGER_POSITION_KP = 2000.0
FINGER_POSITION_KV = 100.0

RENDER_BACKGROUND = (0.90, 0.92, 0.95)
RENDER_ARM_COLOR = (0.045, 0.050, 0.060, 1.0)
RENDER_TABLE_COLOR = DEFAULT_TABLE_COLOR_RGBA
RENDER_OBSTACLE_COLOR = (0.46, 0.22, 0.22, 1.0)
RENDER_ARM_ROUGHNESS = 0.42
RENDER_TABLE_ROUGHNESS = 0.82
RENDER_OBSTACLE_ROUGHNESS = 0.78
RENDER_AMBIENT = (0.10, 0.10, 0.10)
GRIPPER_LINK_NAMES = ("g2_base_link", "g2_left_link", "g2_right_link")


def support_head_geometry(
    shaft_center_xy_m: tuple[float, float],
    shaft_top_z_m: float,
    head_radius_m: float,
    head_height_m: float,
) -> dict[str, tuple[float, float, float] | float]:
    """Return the matched cylinder/sphere rod-head construction poses."""

    shaft_x, shaft_y = shaft_center_xy_m
    cylinder_center = (shaft_x, shaft_y, shaft_top_z_m - head_height_m / 2.0)
    sphere_center = (shaft_x, shaft_y, shaft_top_z_m - head_radius_m)
    return {
        "axis_xy_m": (shaft_x, shaft_y),
        "radius_m": head_radius_m,
        "cylinder_center_m": cylinder_center,
        "cylinder_top_z_m": shaft_top_z_m,
        "sphere_center_m": sphere_center,
        "sphere_top_z_m": shaft_top_z_m,
    }


@dataclass(frozen=True)
class RobotInstanceConfig:
    """An additional robot in the same physical environment."""

    entity_name: str
    base_position_m: tuple[float, float, float]
    base_orientation_xyzw: tuple[float, float, float, float]
    initial_arm_position_rad: tuple[float, ...]
    initial_aperture_m: float = 0.072
    gripper_color_rgba: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class RobotInstanceHandles:
    robot: object
    arm_dofs_idx_local: tuple[int, ...]
    finger_dofs_idx_local: tuple[int, ...]
    arm_qs_idx_local: tuple[int, ...]
    end_effector_link: object
    left_finger_link: object
    right_finger_link: object


@dataclass(frozen=True)
class StaticMeshConfig:
    """A fixed textured mesh with an explicit pose in the task scene."""

    name: str
    file: Path
    position_m: tuple[float, float, float]
    orientation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    collision: bool = False
    friction_mu: float = 0.5
    scale: float | tuple[float, float, float] = 1.0
    collision_file: Path | None = None


@dataclass(frozen=True)
class GenesisSceneConfig(SolverConfig):
    """Direct scene parameters; no external route, profile, or receipt is needed."""

    dt_s: float = 1.0 / 60.0
    substeps: int = 1
    gravity_world_mps2: tuple[float, float, float] = (0.0, 0.0, -9.81)
    floor_height_m: float = 0.0
    seed: int = 0
    persistent_env_count: int = 1
    batch_dofs_info: bool = False
    enable_completed_solver_health: bool = True
    requires_jac_and_ik: bool = False
    initial_arm_position_rad: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    initial_aperture_m: float = 0.072
    robot_base_position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    robot_base_orientation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    additional_deformables: tuple[DeformableInstanceConfig, ...] = ()
    static_meshes: tuple[StaticMeshConfig, ...] = ()
    object_asset: str = "clawhauser"
    object_material_params_file: Path | None = None
    object_position_m: tuple[float, float, float] = (0.30, -0.16, 0.03)
    object_orientation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    object_scale: float | tuple[float, float, float] = 1.0
    object_friction_mu: float = 0.1
    object_hydroelastic_modulus: float | None = None   # FEM hydroelastic modulus (Genesis default 1e7); None = library default
    enable_fem_vertex_constraints: bool = False   # required before FEMEntity.set_vertex_constraints works
    table_size_m: tuple[float, float, float] = (0.80, 0.80, 0.05)
    table_position_m: tuple[float, float, float] = (0.30, 0.0, -0.025)
    table_color_rgba: tuple[float, float, float, float] = RENDER_TABLE_COLOR
    obstacle_size_m: tuple[float, float, float] = (0.45, 0.06, 0.10)
    obstacle_position_m: tuple[float, float, float] = (0.30, 0.0, 0.05)
    rigid_coup_friction: float = 1000.0
    table_coup_friction: float | None = None
    rigid_sdf_cell_size_m: float | None = None
    rigid_sdf_max_resolution: int | None = None
    arm_effort_cap_nm: float = ARM_ACTUATOR_EFFORT_CAP_NM
    finger_force_cap_n: float = FINGER_ACTUATOR_FORCE_CAP_N
    arm_position_kp: float = ARM_POSITION_KP
    arm_position_kv: float = ARM_POSITION_KV
    finger_position_kp: float = FINGER_POSITION_KP
    finger_position_kv: float = FINGER_POSITION_KV
    enable_goal_fixture: bool = True
    additional_robots: tuple[RobotInstanceConfig, ...] = ()
    goal_fixture: GoalFixtureConfig | None = None
    support_fixture: SupportFixtureConfig | None = None
    support_head_shape_variants: tuple[str, ...] | None = None
    support_head_radius_variants: tuple[float, ...] | None = None
    gripper_color_rgba: tuple[float, float, float, float] | None = None
    render_shadows: bool = True
    background_color_rgb: tuple[float, float, float] = RENDER_BACKGROUND
    ambient_light_rgb: tuple[float, float, float] = RENDER_AMBIENT
    directional_light_intensity_scale: float = 1.0
    fill_directional_lights: tuple[DirectionalLightConfig, ...] = ()
    robot_urdf: Path | None = None
    eef_link_name: str = "end_link"
    camera: tuple[str, tuple[float, float, float], tuple[float, float, float], float] | None = None
    additional_cameras: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float], float], ...] = ()
    camera_up_m: tuple[float, float, float] = (0.0, 0.0, 1.0)
    camera_resolution: tuple[int, int] = (960, 640)
    enable_geometry_trace: bool = False
    render_env_idx: int | None = 0
    render_all_envs_separately: bool = False

    def __post_init__(self) -> None:
        fem_names = (FEM_ENTITY_NAME, *(obj.entity_name for obj in self.additional_deformables))
        if len(fem_names) != len(set(fem_names)):
            raise ValueError("FEM entity names must be distinct")
        names = (ROBOT_ENTITY_NAME, *(robot.entity_name for robot in self.additional_robots))
        if len(names) != len(set(names)):
            raise ValueError("robot entity names must be distinct")
        if type(self.dt_s) is not float or not np.isfinite(self.dt_s) or self.dt_s <= 0.0:
            raise ValueError("Genesis scene dt_s must be a positive finite float")
        if type(self.substeps) is not int or self.substeps < 1:
            raise ValueError("Genesis scene substeps must be a positive integer")
        if type(self.persistent_env_count) is not int or self.persistent_env_count < 1:
            raise ValueError("Genesis scene persistent_env_count must be positive")
        if self.fem_floor_contact_type not in ("tet", "vert", "none"):
            raise ValueError("Genesis scene fem_floor_contact_type must be one of: tet, vert, none")
        for name in (
            "fem_n_newton_iterations",
            "fem_n_pcg_iterations",
            "sap_n_sap_iterations",
            "sap_n_pcg_iterations",
            "sap_n_linesearch_iterations",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"Genesis scene {name} must be a positive integer")
        if type(self.fem_n_linesearch_iterations) is not int or self.fem_n_linesearch_iterations < 0:
            raise ValueError("Genesis scene fem_n_linesearch_iterations must be a nonnegative integer")
        if not np.isfinite(self.fem_pcg_rtol) or self.fem_pcg_rtol < 0.0:
            raise ValueError("Genesis scene fem_pcg_rtol must be finite and nonnegative")
        for name in ("fem_damping_alpha", "fem_damping_beta"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"Genesis scene {name} must be finite and nonnegative")
        for name in ("sap_hydroelastic_stiffness", "sap_taud"):
            value = getattr(self, name)
            if value is not None and (not np.isfinite(value) or value <= 0.0):
                raise ValueError(f"Genesis scene {name} must be finite and positive when provided")
        if self.true_residual_probe_global_substep is not None:
            if type(self.true_residual_probe_global_substep) is not int or self.true_residual_probe_global_substep < 0:
                raise ValueError("Genesis scene true_residual_probe_global_substep must be a nonnegative integer or None")
            if self.fem_n_newton_iterations != 1 or self.fem_n_pcg_iterations != 500:
                raise ValueError("true-residual probing requires one FEM Newton iteration and PCG500")
        if self.render_env_idx is not None and (
            type(self.render_env_idx) is not int or not 0 <= self.render_env_idx < self.persistent_env_count
        ):
            raise ValueError("Genesis scene render_env_idx must be a valid physical environment index")
        if self.render_all_envs_separately and self.render_env_idx is not None:
            raise ValueError("render_all_envs_separately cannot use a scalar render_env_idx")
        if self.support_head_shape_variants is not None:
            if len(self.support_head_shape_variants) != self.persistent_env_count:
                raise ValueError("support_head_shape_variants must have one entry per persistent environment")
            if any(shape not in ("cylinder", "sphere") for shape in self.support_head_shape_variants):
                raise ValueError("support_head_shape_variants supports only cylinder and sphere")
        if self.support_head_radius_variants is not None:
            radii = np.asarray(self.support_head_radius_variants, dtype=np.float64)
            if radii.shape != (self.persistent_env_count,):
                raise ValueError("support_head_radius_variants must have one entry per persistent environment")
            if not np.isfinite(radii).all() or np.any(radii <= 0.0):
                raise ValueError("support_head_radius_variants must be finite and positive")
        if len(self.initial_arm_position_rad) != 6:
            raise ValueError("Genesis scene requires six initial arm positions")
        object_scale = np.asarray(self.object_scale, dtype=np.float64)
        numeric = (*self.gravity_world_mps2, self.floor_height_m, self.initial_aperture_m, *object_scale.ravel(), self.object_friction_mu, self.rigid_coup_friction)
        if not np.isfinite(np.asarray(numeric, dtype=np.float64)).all():
            raise ValueError("Genesis scene parameters must be finite")
        if self.initial_aperture_m < 0.0 or np.any(object_scale <= 0.0) or self.object_friction_mu < 0.0 or self.rigid_coup_friction < 0.0:
            raise ValueError("Genesis scene scalar parameters are outside their valid ranges")
        if len(self.robot_base_orientation_xyzw) != 4 or len(self.object_orientation_xyzw) != 4:
            raise ValueError("Genesis scene orientations must be xyzw quaternions")
        if self.gripper_color_rgba is not None:
            color = np.asarray(self.gripper_color_rgba, dtype=np.float64)
            if (
                color.shape != (4,)
                or not np.isfinite(color).all()
                or np.any(color < 0.0)
                or np.any(color > 1.0)
            ):
                raise ValueError(
                    "Genesis scene gripper_color_rgba must have four finite components in [0, 1]"
                )
        ambient = np.asarray(self.ambient_light_rgb, dtype=np.float64)
        if ambient.shape != (3,) or not np.isfinite(ambient).all() or np.any(ambient < 0.0) or np.any(ambient > 1.0):
            raise ValueError("Genesis scene ambient_light_rgb must have three finite components in [0, 1]")
        if len(self.fill_directional_lights) > 2:
            raise ValueError("Genesis scene supports at most two fill directional lights")
        if not all(isinstance(light, DirectionalLightConfig) for light in self.fill_directional_lights):
            raise TypeError("Genesis scene fill_directional_lights must contain DirectionalLightConfig values")


@dataclass(frozen=True)
class DeformableInstanceHandles:
    entity_name: str
    fem: object
    asset: DeformableObjectAsset
    visual_overlay: object
    visual_vertex_indices: np.ndarray


@dataclass(frozen=True)
class GenesisSceneHandles:
    """Public Genesis objects used directly by deterministic rollout code."""

    scene: object
    robot: object
    fem: object
    table: object
    obstacle: object | None
    deformable_asset: DeformableObjectAsset
    deformable_visual_overlay: object
    deformable_visual_vertex_indices: np.ndarray
    goal_fixture_entities: tuple[object, ...]
    support_fixture_entities: tuple[object, ...]
    arm_dofs_idx_local: tuple[int, ...]
    finger_dofs_idx_local: tuple[int, ...]
    arm_qs_idx_local: tuple[int, ...]
    end_effector_link: object
    left_finger_link: object
    right_finger_link: object
    clawhauser_visual_overlay: object
    clawhauser_visual_vertex_indices: np.ndarray
    cameras: tuple[object, ...] = ()
    camera_names: tuple[str, ...] = ()
    robots: tuple[RobotInstanceHandles, ...] = ()
    deformables: tuple[DeformableInstanceHandles, ...] = ()
    static_mesh_entities: tuple[object, ...] = ()
    snap_controller: SnapContactController | None = None


def _xyzw_to_wxyz(value: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return (float(value[3]), float(value[0]), float(value[1]), float(value[2]))


def _rotation_matrix_xyzw(value: tuple[float, float, float, float]) -> np.ndarray:
    x, y, z, w = (float(component) for component in value)
    return np.asarray(
        (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
            (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
            (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


def _fem_construction_pose(
    asset: DeformableObjectAsset,
    position_m: tuple[float, float, float],
    orientation_xyzw: tuple[float, float, float, float],
    *,
    scale: float | tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    translation = np.asarray(position_m, dtype=np.float64)
    rotation = _rotation_matrix_xyzw(orientation_xyzw)
    centroid = scale * np.asarray(asset.mesh.vertices, dtype=np.float64).mean(axis=0)
    construction_position = translation + rotation @ centroid - centroid
    return tuple(float(value) for value in construction_position), _xyzw_to_wxyz(orientation_xyzw)


def _resolve_one_dof_joints(entity: object, names: tuple[str, ...]) -> tuple[int, ...]:
    indices: list[int] = []
    for name in names:
        joint = entity.get_joint(name=name)
        if joint is None or joint.name != name or joint.n_dofs != 1 or len(joint.dofs_idx_local) != 1:
            raise ValueError(f"Genesis scene could not resolve one-DOF joint {name}")
        indices.append(int(joint.dofs_idx_local[0]))
    if len(set(indices)) != len(indices):
        raise ValueError("Genesis scene joint indices must be distinct")
    return tuple(indices)


def _add_robot(
    scene: gs.Scene, config: GenesisSceneConfig, instance: RobotInstanceConfig, assets_dir: Path,
):
    robot_material_options = {
        "enable_coup_collision": True,
        "coup_collision_links": ("g2_left_link", "g2_right_link"),
        "coup_friction": config.rigid_coup_friction,
    }
    if config.rigid_sdf_cell_size_m is not None:
        robot_material_options["sdf_cell_size"] = config.rigid_sdf_cell_size_m
    if config.rigid_sdf_max_resolution is not None:
        robot_material_options["sdf_max_res"] = config.rigid_sdf_max_resolution
    robot_material = gs.materials.Rigid(
        **robot_material_options,
    )
    urdf_path = config.robot_urdf or assets_dir / "robots/play_g2/urdf/play_g2.genesis.urdf"
    spec = gs.entities.Rigid(
        morph=gs.morphs.URDF(
            file=str(urdf_path),
            fixed=True,
            collision=True,
            merge_fixed_links=False,
            convexify=False,
            decimate=False,
            watertighten=None,
            recompute_inertia=False,
            pos=instance.base_position_m,
            quat=_xyzw_to_wxyz(instance.base_orientation_xyzw),
        ),
        material=robot_material,
        surface=gs.surfaces.Rough(color=RENDER_ARM_COLOR, roughness=RENDER_ARM_ROUGHNESS),
        name=instance.entity_name,
    )
    if instance.gripper_color_rgba is not None:
        spec.select(gs.indices.Link.named(*GRIPPER_LINK_NAMES)).set_surface(
            gs.surfaces.Rough(color=instance.gripper_color_rgba, roughness=RENDER_ARM_ROUGHNESS),
        )
    return scene.add_entity(spec=spec)


def _add_static_mesh(scene: object, prop: StaticMeshConfig) -> object:
    """Keep the original visual when an explicit closed collision mesh is supplied."""
    separate_collision = prop.collision and prop.collision_file is not None
    mesh_options = dict(
        pos=prop.position_m, scale=prop.scale,
        quat=_xyzw_to_wxyz(prop.orientation_xyzw), fixed=True,
        convexify=False, decimate=False, file_meshes_are_zup=True, align=False,
    )
    material_options = dict(coup_friction=prop.friction_mu, sdf_cell_size=0.005, sdf_max_res=128)
    visible = scene.add_entity(
        morph=gs.morphs.Mesh(file=str(prop.file), collision=prop.collision and not separate_collision,
                            **mesh_options),
        material=gs.materials.Rigid(enable_coup_collision=prop.collision and not separate_collision,
                                    **material_options),
        surface=gs.surfaces.Rough(roughness=0.6), name=prop.name,
    )
    if separate_collision:
        scene.add_entity(
            morph=gs.morphs.Mesh(file=str(prop.collision_file), collision=True,
                                visualization=False, watertighten=None, **mesh_options),
            material=gs.materials.Rigid(enable_coup_collision=True, **material_options),
            name=f"{prop.name}_collision",
        )
    # Only the unchanged visible entity belongs in the portable visual recording.
    return visible


def _initialize_robot(robot: object, config: GenesisSceneConfig,
                      instance: RobotInstanceConfig) -> RobotInstanceHandles:
    arm_indices = _resolve_one_dof_joints(robot, ARM_JOINT_NAMES)
    finger_indices = _resolve_one_dof_joints(robot, FINGER_JOINT_NAMES)
    robot.set_dofs_force_range(
        np.full(6, -config.arm_effort_cap_nm, dtype=np.float64),
        np.full(6, config.arm_effort_cap_nm, dtype=np.float64),
        dofs_idx_local=arm_indices,
    )
    robot.set_dofs_force_range(
        np.full(2, -config.finger_force_cap_n, dtype=np.float64),
        np.full(2, config.finger_force_cap_n, dtype=np.float64),
        dofs_idx_local=finger_indices,
    )
    robot.set_dofs_kp(
        np.full(6, config.arm_position_kp, dtype=np.float64),
        dofs_idx_local=arm_indices,
    )
    robot.set_dofs_kv(
        np.full(6, config.arm_position_kv, dtype=np.float64),
        dofs_idx_local=arm_indices,
    )
    robot.set_dofs_kp(
        np.full(2, config.finger_position_kp, dtype=np.float64),
        dofs_idx_local=finger_indices,
    )
    robot.set_dofs_kv(
        np.full(2, config.finger_position_kv, dtype=np.float64),
        dofs_idx_local=finger_indices,
    )
    arm_qs_indices = tuple(int(robot.get_joint(name=name).qs_idx_local[0]) for name in ARM_JOINT_NAMES)
    left_link = robot.get_link(name="g2_left_link")
    right_link = robot.get_link(name="g2_right_link")
    end_effector_link = robot.get_link(name=config.eef_link_name)
    if left_link is None or right_link is None:
        raise RuntimeError("Genesis scene could not resolve both physical G2 finger links")
    if end_effector_link is None:
        raise RuntimeError(f"Genesis scene could not resolve the EEF link {config.eef_link_name}")
    arm = np.repeat(np.asarray(instance.initial_arm_position_rad, dtype=np.float64)[None, :], config.persistent_env_count, axis=0)
    fingers = np.full((config.persistent_env_count, 2), instance.initial_aperture_m / 2.0, dtype=np.float64)
    robot.set_dofs_position(arm, dofs_idx_local=arm_indices, zero_velocity=True)
    robot.set_dofs_position(fingers, dofs_idx_local=finger_indices, zero_velocity=True)
    return RobotInstanceHandles(robot, arm_indices, finger_indices, arm_qs_indices,
                                end_effector_link, left_link, right_link)


def build_genesis_scene(
    config: GenesisSceneConfig,
    *,
    assets_dir: Path,
    precision: str = "64",
    deformable_asset: DeformableObjectAsset | None = None,
) -> GenesisSceneHandles:
    """Construct one Genesis scene in the current process and return its handles."""

    if not isinstance(config, GenesisSceneConfig):
        raise TypeError("build_genesis_scene requires GenesisSceneConfig")
    # Capacity is shared across environments and robots. Zero requests the
    # automatically sized default; coarse material blocks also need the handler
    # when capture is explicitly disabled.
    snap_capacity = config.max_rigid_fem_snap_constraints or max(
        (2 * config.snap_contact.points_per_finger * config.persistent_env_count
         * (1 + len(config.additional_robots))) if config.snap_contact.enabled else 0,
        int(config.enable_rigid_fem_snap_coarse_preconditioner),
    )

    canonical_asset = load_deformable_object_asset(config.object_asset, assets_dir)
    if deformable_asset is None:
        asset = canonical_asset
    else:
        if not isinstance(deformable_asset, DeformableObjectAsset):
            raise TypeError("deformable_asset must be a DeformableObjectAsset")
        if deformable_asset.name != config.object_asset:
            raise ValueError("injected deformable asset name differs from scene config")
        if (
            deformable_asset.mesh_path.resolve() != canonical_asset.mesh_path.resolve()
            or not np.array_equal(deformable_asset.mesh.vertices, canonical_asset.mesh.vertices)
            or not np.array_equal(deformable_asset.mesh.tetrahedra, canonical_asset.mesh.tetrahedra)
        ):
            raise ValueError("injected deformable asset mesh identity differs from canonical asset")
        asset = deformable_asset
    if not config.enable_goal_fixture:
        fixture = None
    elif config.goal_fixture is None:
        fixture = ObstacleFixtureConfig(
            type="obstacle",
            position_m=config.obstacle_position_m,
            size_m=config.obstacle_size_m,
        )
    else:
        fixture = config.goal_fixture
    fill_lights = tuple(
        gs.options.vis.DirectionalLight(
            dir=light.direction,
            color=light.color_rgb,
            intensity=light.intensity,
        )
        for light in config.fill_directional_lights
    )
    sap_options_kwargs: dict[str, object] = {}
    if config.sap_hydroelastic_stiffness is not None:
        sap_options_kwargs["hydroelastic_stiffness"] = config.sap_hydroelastic_stiffness
    if config.sap_taud is not None:
        sap_options_kwargs["sap_taud"] = config.sap_taud
    gs.init(backend=gs.gpu, precision=precision, seed=config.seed)
    scene = gs.Scene(
        renderer=gs.renderers.Rasterizer(),
        vis_options=gs.options.VisOptions(
            shadow=config.render_shadows,
            plane_reflection=False,
            rendered_envs_idx=(
                None
                if config.render_all_envs_separately or config.render_env_idx is None
                else (config.render_env_idx,)
            ),
            split_envs=config.render_all_envs_separately,
            background_color=config.background_color_rgb,
            ambient_light=config.ambient_light_rgb,
            lights=[
                gs.options.vis.DirectionalLight(
                    dir=(-0.6, -0.8, -1.0),
                    color=(1.0, 1.0, 1.0),
                    intensity=12.0 * config.directional_light_intensity_scale,
                ),
                gs.options.vis.DirectionalLight(
                    dir=(0.6, 0.3, -0.7),
                    color=(1.0, 1.0, 1.0),
                    intensity=4.0 * config.directional_light_intensity_scale,
                ),
                *fill_lights,
            ],
        ),
        sim_options=gs.options.SimOptions(
            dt=config.dt_s, substeps=config.substeps, gravity=config.gravity_world_mps2,
        ),
        profiling_options=gs.options.ProfilingOptions(show_FPS=False),
        fem_options=gs.options.FEMOptions(
            use_implicit_solver=True,
            linear_solver=config.fem_linear_solver,
            enable_rigid_mode_deflation=config.enable_fem_rigid_mode_deflation,
            enable_material_coarse_preconditioner=config.enable_fem_material_coarse_preconditioner,
            enable_sap_free_motion_predictor=config.fem_linear_solver == "pcg",
            n_newton_iterations=config.fem_n_newton_iterations,
            n_pcg_iterations=config.fem_n_pcg_iterations,
            n_linesearch_iterations=config.fem_n_linesearch_iterations,
            damping_alpha=config.fem_damping_alpha,
            damping_beta=config.fem_damping_beta,
        ),
        coupler_options=gs.options.SAPCouplerOptions(
            linear_solver=config.sap_linear_solver,
            n_sap_iterations=config.sap_n_sap_iterations,
            n_pcg_iterations=config.sap_n_pcg_iterations,
            n_linesearch_iterations=config.sap_n_linesearch_iterations,
            sap_convergence_atol=config.sap_convergence_atol,
            sap_convergence_rtol=config.sap_convergence_rtol,
            linesearch_ftol=config.sap_linesearch_ftol,
            enable_fem_self_collision=config.enable_fem_self_tet_contact,
            enable_rigid_fem_contact=True,
            max_rigid_fem_snap_constraints=snap_capacity,
            enable_rigid_fem_snap_coarse_preconditioner=config.enable_rigid_fem_snap_coarse_preconditioner,
            enable_rigid_fem_snap_coarse_all_materials=config.enable_rigid_fem_snap_coarse_all_materials,
            enable_rigid_fem_contact_patch_preconditioner=config.enable_rigid_fem_contact_patch_preconditioner,
            enable_rigid_fem_contact_tet_schwarz_preconditioner=(
                config.enable_rigid_fem_contact_tet_schwarz_preconditioner
            ),
            rigid_rigid_contact_type="none",
            enable_rigid_floor_contact=False,
            enable_completed_solver_health=config.enable_completed_solver_health,
            **sap_options_kwargs,
        ),
        rigid_options=gs.options.RigidOptions(
            enable_collision=True,
            batch_dofs_info=config.batch_dofs_info,
        ),
        show_viewer=False,
    )
    if config.fem_floor_contact_type != "none":
        scene.add_entity(
            gs.morphs.Plane(pos=(0.0, 0.0, config.floor_height_m), visualization=False),
            name="fem_ground_plane",
        )
    primary_instance = RobotInstanceConfig(
        ROBOT_ENTITY_NAME, config.robot_base_position_m, config.robot_base_orientation_xyzw,
        config.initial_arm_position_rad, config.initial_aperture_m, config.gripper_color_rgba,
    )
    robot_instances = (primary_instance, *config.additional_robots)
    robot_entities = tuple(_add_robot(scene, config, instance, assets_dir) for instance in robot_instances)
    robot = robot_entities[0]
    primary_deformable = DeformableInstanceConfig(
        FEM_ENTITY_NAME, config.object_asset, config.object_position_m,
        config.object_orientation_xyzw, config.object_scale, config.object_friction_mu,
    )
    deformable_instances = (primary_deformable, *config.additional_deformables)
    assets = (asset, *(load_deformable_object_asset(obj.asset, assets_dir) for obj in config.additional_deformables))
    fem_entities = []
    for index, (instance, instance_asset) in enumerate(zip(deformable_instances, assets)):
        fem_position, fem_quaternion = _fem_construction_pose(
            instance_asset, instance.position_m, instance.orientation_xyzw, scale=instance.scale,
        )
        entity = scene.add_entity(
            morph=gs.morphs.TetMesh(file=str(instance_asset.mesh_path), scale=instance.scale,
                                    pos=fem_position, quat=fem_quaternion, visualization=False),
            material=gs.materials.FEM.Elastic(
                model="linear_corotated", friction_mu=instance.friction_mu,
                heterogeneous=gs.materials.FEM.HeterogeneousMaterial(file=str(
                    config.object_material_params_file if index == 0 and config.object_material_params_file
                    else instance_asset.params_path)),
                **({"hydroelastic_modulus": config.object_hydroelastic_modulus} if config.object_hydroelastic_modulus is not None else {}),
            ), name=instance.entity_name,
        )
        fem_entities.append(entity)
    fem = fem_entities[0]
    table = scene.add_entity(
        morph=gs.morphs.Box(
            size=config.table_size_m,
            pos=config.table_position_m,
            quat=(1.0, 0.0, 0.0, 0.0),
            fixed=True,
            collision=True,
        ),
        material=gs.materials.Rigid(
            enable_coup_collision=config.table_coup_friction is not None,
            coup_collision_links=None,
            coup_friction=(0.1 if config.table_coup_friction is None else config.table_coup_friction),
        ),
        surface=gs.surfaces.Rough(color=config.table_color_rgba, roughness=RENDER_TABLE_ROUGHNESS),
        name=TABLE_ENTITY_NAME,
    )
    support_fixture_entities: tuple[object, ...] = ()
    if isinstance(config.support_fixture, VerticalRodFixtureConfig):
        support_fixture = config.support_fixture
        shaft_x, shaft_y = support_fixture.shaft_center_xy_m
        rod_material = gs.materials.Rigid(
            enable_coup_collision=True,
            coup_collision_links=None,
            coup_friction=support_fixture.coup_friction,
        )
        rod_base = scene.add_entity(
            morph=gs.morphs.Cylinder(
                radius=support_fixture.base_radius_m,
                height=support_fixture.base_height_m,
                pos=(shaft_x, shaft_y, support_fixture.base_z_m + support_fixture.base_height_m / 2.0),
                quat=(1.0, 0.0, 0.0, 0.0),
                fixed=True,
                collision=True,
            ),
            material=rod_material,
            surface=gs.surfaces.Rough(color=RENDER_OBSTACLE_COLOR, roughness=RENDER_OBSTACLE_ROUGHNESS),
            name="vertical_rod_base",
        )
        rod_shaft = scene.add_entity(
            morph=gs.morphs.Cylinder(
                radius=support_fixture.shaft_radius_m,
                height=support_fixture.shaft_top_z_m - support_fixture.shaft_bottom_z_m,
                pos=(
                    shaft_x,
                    shaft_y,
                    (support_fixture.shaft_bottom_z_m + support_fixture.shaft_top_z_m) / 2.0,
                ),
                quat=(1.0, 0.0, 0.0, 0.0),
                fixed=True,
                collision=True,
            ),
            material=gs.materials.Rigid(
                enable_coup_collision=True,
                coup_collision_links=None,
                coup_friction=support_fixture.coup_friction,
            ),
            surface=gs.surfaces.Rough(color=RENDER_OBSTACLE_COLOR, roughness=RENDER_OBSTACLE_ROUGHNESS),
            name="vertical_rod",
        )
        head_variants = config.support_head_shape_variants
        head_radii = config.support_head_radius_variants

        def head_morph(shape: str, radius_m: float) -> object:
            head_geometry = support_head_geometry(
                support_fixture.shaft_center_xy_m,
                support_fixture.shaft_top_z_m,
                radius_m,
                support_fixture.head_height_m,
            )
            if shape == "sphere":
                return gs.morphs.Sphere(
                    radius=radius_m,
                    pos=head_geometry["sphere_center_m"],
                    quat=(1.0, 0.0, 0.0, 0.0), fixed=True, collision=True,
                )
            return gs.morphs.Cylinder(
                radius=radius_m, height=support_fixture.head_height_m,
                pos=head_geometry["cylinder_center_m"], quat=(1.0, 0.0, 0.0, 0.0), fixed=True, collision=True,
            )
        rod_head = scene.add_entity(
            morph=(
                tuple(
                    head_morph(shape, support_fixture.head_radius_m if head_radii is None else head_radii[env])
                    for env, shape in enumerate(head_variants)
                )
                if head_variants is not None
                else head_morph(support_fixture.head_shape, support_fixture.head_radius_m)
            ),
            material=gs.materials.Rigid(
                enable_coup_collision=True,
                coup_collision_links=None,
                coup_friction=support_fixture.coup_friction,
            ),
            surface=gs.surfaces.Rough(color=RENDER_OBSTACLE_COLOR, roughness=RENDER_OBSTACLE_ROUGHNESS),
            name="vertical_rod_head",
        )
        support_fixture_entities = (rod_base, rod_shaft, rod_head)
    elif isinstance(config.support_fixture, HorizontalStandFixtureConfig):
        support_fixture = config.support_fixture
        stand_morphs = (
            ("horizontal_stand_base", gs.morphs.Box(
                pos=support_fixture.base_position_m, size=support_fixture.base_size_m,
                fixed=True, collision=True,
            )),
            ("horizontal_stand_post", gs.morphs.Box(
                pos=support_fixture.post_position_m, size=support_fixture.post_size_m,
                fixed=True, collision=True,
            )),
            ("horizontal_stand_stick", gs.morphs.Cylinder(
                pos=support_fixture.stick_center_m, radius=support_fixture.stick_radius_m,
                height=support_fixture.stick_length_m,
                quat=(float(np.sqrt(0.5)), float(np.sqrt(0.5)), 0.0, 0.0),
                fixed=True, collision=True,
            )),
        )
        support_fixture_entities = tuple(
            scene.add_entity(
                morph=morph,
                material=gs.materials.Rigid(
                    enable_coup_collision=True, coup_collision_links=None,
                    coup_friction=support_fixture.coup_friction,
                ),
                surface=gs.surfaces.Rough(
                    color=RENDER_OBSTACLE_COLOR, roughness=RENDER_OBSTACLE_ROUGHNESS,
                ),
                name=name,
            )
            for name, morph in stand_morphs
        )
    elif config.support_fixture is not None:
        raise TypeError(f"unsupported support fixture config: {type(config.support_fixture).__name__}")
    obstacle: object | None = None
    if isinstance(fixture, ObstacleFixtureConfig):
        obstacle = scene.add_entity(
            morph=gs.morphs.Box(
                size=fixture.size_m,
                pos=fixture.position_m,
                quat=(1.0, 0.0, 0.0, 0.0),
                fixed=True,
                collision=True,
            ),
            material=gs.materials.Rigid(
                enable_coup_collision=True,
                coup_collision_links=None,
            ),
            surface=gs.surfaces.Rough(color=RENDER_OBSTACLE_COLOR, roughness=RENDER_OBSTACLE_ROUGHNESS),
            name=OBSTACLE_ENTITY_NAME,
        )
        goal_fixture_entities = (obstacle,)
    elif isinstance(fixture, PlateFixtureConfig):
        plate = scene.add_entity(
            morph=gs.morphs.Cylinder(
                radius=fixture.radius_m,
                height=fixture.thickness_m,
                pos=fixture.position_m,
                quat=(1.0, 0.0, 0.0, 0.0),
                fixed=True,
                collision=True,
            ),
            material=gs.materials.Rigid(
                enable_coup_collision=True,
                coup_friction=fixture.coup_friction,
            ),
            surface=gs.surfaces.Rough(color=RENDER_OBSTACLE_COLOR, roughness=RENDER_OBSTACLE_ROUGHNESS),
            name="goal_plate",
        )
        goal_fixture_entities = (plate,)
    elif isinstance(fixture, ContainerBoxFixtureConfig):
        cx, cy, z0 = fixture.origin_m
        ix, iy, iz = fixture.inner_size_m
        wall = fixture.wall_thickness_m
        bottom = fixture.bottom_thickness_m
        ox, oy = ix + 2.0 * wall, iy + 2.0 * wall
        radius = fixture.corner_radius_m
        wall_z = z0 + bottom + iz / 2.0
        material = gs.materials.Rigid(enable_coup_collision=True, coup_friction=fixture.coup_friction)
        wall_surface = gs.surfaces.Rough(color=fixture.wall_color_rgba, roughness=0.55)
        y_wall_length = ox - 2.0 * radius if radius > 0.0 else ox
        x_wall_length = oy - 2.0 * radius if radius > 0.0 else iy
        container_bottom = scene.add_entity(
            morph=gs.morphs.Box(
                size=(ox, oy, bottom),
                pos=(cx, cy, z0 + bottom / 2.0),
                quat=(1.0, 0.0, 0.0, 0.0),
                fixed=True,
                collision=True,
            ),
            material=material,
            surface=gs.surfaces.Rough(color=fixture.base_color_rgba, roughness=0.7),
            name="goal_container_bottom",
        )
        wall_entities = []
        for name, size, offset in (
            ("y_negative", (y_wall_length, wall, iz), (0.0, -(oy - wall) / 2.0)),
            ("y_positive", (y_wall_length, wall, iz), (0.0, +(oy - wall) / 2.0)),
            ("x_negative", (wall, x_wall_length, iz), (-(ox - wall) / 2.0, 0.0)),
            ("x_positive", (wall, x_wall_length, iz), (+(ox - wall) / 2.0, 0.0)),
        ):
            wall_entities.append(scene.add_entity(
                morph=gs.morphs.Box(size=size, pos=(cx + offset[0], cy + offset[1], wall_z), fixed=True, collision=True),
                material=material, surface=wall_surface, name=f"goal_container_wall_{name}",
            ))
        post_entities = []
        if radius > 0.0:
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    post_entities.append(scene.add_entity(
                        morph=gs.morphs.Cylinder(radius=radius, height=iz, pos=(cx + sx * (ox / 2.0 - radius), cy + sy * (oy / 2.0 - radius), wall_z), fixed=True, collision=True),
                        material=material, surface=wall_surface, name=f"goal_container_post_{sx:+.0f}_{sy:+.0f}",
                    ))
        goal_fixture_entities = (container_bottom, *wall_entities, *post_entities)
    elif fixture is None:
        goal_fixture_entities = ()
    else:
        raise TypeError(f"unsupported goal fixture config: {type(fixture).__name__}")
    visual_meshes = [instance_asset.visual_mesh for instance_asset in assets]
    deformables = tuple(DeformableInstanceHandles(
        instance.entity_name, entity, instance_asset,
        scene.add_entity(
            spec=gs.entities.Kinematic(
                morph=gs.morphs.MeshSet(files=(visual_mesh,), fixed=True),
                dynamic_vertices=gs.surfaces.DynamicVertices(is_batched=True),
                name=f"{instance.entity_name}__visual_overlay",
            ),
        ), instance_asset.physics_vertex_indices,
    ) for instance, entity, instance_asset, visual_mesh in zip(deformable_instances, fem_entities, assets, visual_meshes))
    visual_overlay = deformables[0].visual_overlay
    visual_vertex_indices = deformables[0].visual_vertex_indices
    camera_views = (() if config.camera is None else (config.camera,)) + config.additional_cameras
    camera_envs = ((None,) if config.render_all_envs_separately or config.render_env_idx is None
                   else (config.render_env_idx,))
    cameras = tuple(
        scene.add_camera(res=config.camera_resolution, pos=position, lookat=lookat, up=config.camera_up_m, fov=fov,
                         GUI=False, env_idx=env_idx)
        for _name, position, lookat, fov in camera_views for env_idx in camera_envs
    )
    camera_names = tuple(name for name, *_ in camera_views for _ in camera_envs)
    static_mesh_entities = tuple(_add_static_mesh(scene, prop) for prop in config.static_meshes)
    scene.build(n_envs=config.persistent_env_count)
    envs_idx = torch.arange(config.persistent_env_count, dtype=gs.tc_int, device=gs.device)
    for obj in deformables:
        if obj.fem.n_vertices != len(obj.asset.mesh.vertices) or obj.fem.n_elements != len(obj.asset.mesh.tetrahedra):
            raise RuntimeError("Genesis FEM topology differs from the checked-in deformable asset")
        positions = obj.fem.get_verts_pos()
        indices = torch.as_tensor(obj.visual_vertex_indices, dtype=torch.int64, device=gs.device)
        obj.visual_overlay.set_vverts(positions.index_select(1, indices), envs_idx=envs_idx)
    robots = tuple(_initialize_robot(entity, config, instance)
                   for entity, instance in zip(robot_entities, robot_instances))
    primary = robots[0]
    if config.enable_geometry_trace:
        scene.enable_completed_physical_substep_geometry_trace()
    handles = GenesisSceneHandles(
        scene=scene,
        robot=robot,
        fem=fem,
        table=table,
        obstacle=obstacle,
        deformable_asset=asset,
        deformable_visual_overlay=visual_overlay,
        deformable_visual_vertex_indices=visual_vertex_indices,
        goal_fixture_entities=goal_fixture_entities,
        support_fixture_entities=support_fixture_entities,
        arm_dofs_idx_local=primary.arm_dofs_idx_local,
        finger_dofs_idx_local=primary.finger_dofs_idx_local,
        arm_qs_idx_local=primary.arm_qs_idx_local,
        end_effector_link=primary.end_effector_link,
        left_finger_link=primary.left_finger_link,
        right_finger_link=primary.right_finger_link,
        clawhauser_visual_overlay=visual_overlay,
        clawhauser_visual_vertex_indices=visual_vertex_indices,
        cameras=cameras,
        camera_names=camera_names,
        robots=robots,
        deformables=deformables,
        static_mesh_entities=static_mesh_entities,
    )
    controller = SnapContactController(handles, config.snap_contact, config.persistent_env_count)
    handles = replace(handles, snap_controller=controller)
    controller.handles = handles
    scene.register_pre_step_callback(controller.before_step)
    return handles
