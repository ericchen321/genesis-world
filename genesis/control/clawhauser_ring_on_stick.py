"""Single-arm, snap-assisted Clawhauser ring insertion onto a horizontal stick."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import yaml

from .assets.deformable_object import DeformableObjectAsset
from .assets.medit import reconstruct_boundary_faces
from .snap_contact import SnapContactConfig, _finger_collision_mesh, _link_frame, load_snap_contact_config, select_snap_patches
from .contact_scene import (
    GenesisSceneConfig, GenesisSceneHandles, _rotation_matrix_xyzw, build_genesis_scene,
)
from .bimanual import _write_json, host, jsonable, render_bimanual_frames as render_frames, step_physics
from .waypoint_control import IKConfig, Waypoint, _interpolate_quaternions, _support_fixture


PHASES = ((15, "settle"), (60, "approach"), (90, "close"), (120, "snap_hold"),
          (165, "lift"), (195, "turn"), (225, "transport"), (255, "align"),
          (300, "insert"), (315, "inserted_hold"), (330, "release"),
          (360, "settle_on_stick"), (390, "retreat"), (420, "free_hang"))
PREVIEW_STEPS = {"initial": 0, "grasp": 119, "lift": 164, "insertion": 314, "retreat": 389}
STICK_ENTITY_NAME = "horizontal_stand_stick"


@dataclass(frozen=True)
class RingGeometryConfig:
    part_label: int
    local_hole_center_m: tuple[float, float, float]
    snap_bounds_local_m: tuple[tuple[float, float, float], tuple[float, float, float]]


@dataclass(frozen=True)
class RingOnStickConfig:
    scene: GenesisSceneConfig
    ik: IKConfig
    waypoints: tuple[Waypoint, ...]
    control_freq: int
    horizon: int
    render_every_control_steps: int
    video_fps: int
    ring_geometry: RingGeometryConfig
    snap_contact: SnapContactConfig
    release_step: int
    effective: dict


@dataclass(frozen=True)
class RingTargets:
    xyz_m: np.ndarray
    quat_wxyz: np.ndarray
    aperture_m: np.ndarray


@dataclass(frozen=True)
class RingProbeSet:
    ring_vertex_ids: np.ndarray
    body_vertex_ids: np.ndarray
    snap_candidate_vertex_ids: np.ndarray
    world_rest_vertices: np.ndarray
    world_rest_hole_center_m: np.ndarray
    world_rest_ring_normal: np.ndarray


def phase_at(step: int) -> str:
    return next(name for stop, name in PHASES if step < stop)


def load_ring_on_stick_config(path: Path) -> RingOnStickConfig:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    control = payload["control"]
    # The task timeline and rendered frame rate are part of this experiment's definition.
    if (control["B"], control["H"], control["control_freq"],
        control["simulation_substeps_per_control_step"],
        control["render_every_control_steps"], control["video_fps"]) != (1, 420, 30, 20, 1, 30):
        raise ValueError("ring-on-stick requires B=1, H=420, 30 Hz, 20 substeps and one 30 fps frame per step")
    cameras = tuple((item["name"], tuple(item["position_m"]), tuple(item["lookat_m"]),
                     float(item["fov_deg"])) for item in payload["cameras"])
    scene_values = {key: tuple(value) if isinstance(value, list) else value
                    for key, value in payload["scene"].items()}
    scene_values["support_fixture"] = _support_fixture(payload["scene"]["support_fixture"])
    snap_values = {"attach_start_step": 90, "attach_stop_step": 120, **payload.get("snap_contact", {})}
    release_step = int(snap_values.pop("release_step", 315))
    scene_values["snap_contact"] = load_snap_contact_config(snap_values)
    scene = GenesisSceneConfig(
        **scene_values, seed=int(payload["seed"]), dt_s=1.0 / control["control_freq"],
        substeps=int(control["simulation_substeps_per_control_step"]), persistent_env_count=1,
        requires_jac_and_ik=True, enable_goal_fixture=False,
        eef_link_name=control["eef_link_name"], camera=cameras[0], additional_cameras=cameras[1:],
        camera_resolution=tuple(payload["camera_resolution"]),
    )
    waypoints = tuple(Waypoint(
        step=int(row["step"]), xyz_m=tuple(row["xyz_m"]),
        quat_wxyz=tuple(row["quat_wxyz"]), aperture_m=float(row["aperture_m"]),
    ) for row in payload["waypoints"])
    geometry = payload["ring_geometry"]
    return RingOnStickConfig(
        scene, IKConfig(**payload["ik"]), waypoints, int(control["control_freq"]), int(control["H"]),
        int(control["render_every_control_steps"]), int(control["video_fps"]),
        RingGeometryConfig(int(geometry["part_label"]), tuple(geometry["local_hole_center_m"]),
                           tuple(tuple(row) for row in geometry["snap_bounds_local_m"])),
        scene.snap_contact, release_step, payload,
    )


def interpolate_ring_targets(config: RingOnStickConfig) -> RingTargets:
    steps = np.arange(config.horizon)
    knots = [waypoint.step for waypoint in config.waypoints]
    xyz = np.column_stack([np.interp(steps, knots, [waypoint.xyz_m[axis] for waypoint in config.waypoints])
                           for axis in range(3)])
    aperture = np.interp(steps, knots, [waypoint.aperture_m for waypoint in config.waypoints])
    return RingTargets(xyz, _interpolate_quaternions(config.waypoints, config.horizon), aperture)


def resolve_ring_probes(asset: DeformableObjectAsset, config: RingOnStickConfig) -> RingProbeSet:
    faces, _ = reconstruct_boundary_faces(asset.mesh.tetrahedra)
    ring_elements = np.asarray(asset.material_arrays["tet_part_labels"]).reshape(-1) == config.ring_geometry.part_label
    ring_ids = np.intersect1d(np.unique(faces), np.unique(asset.mesh.tetrahedra[ring_elements]))
    lower, upper = np.asarray(config.ring_geometry.snap_bounds_local_m)
    local = asset.mesh.vertices
    candidates = ring_ids[np.all((local[ring_ids] >= lower) & (local[ring_ids] <= upper), axis=1)]
    rotation = _rotation_matrix_xyzw(config.scene.object_orientation_xyzw)
    translation = np.asarray(config.scene.object_position_m)
    vertices = local @ rotation.T * config.scene.object_scale + translation
    hole = (rotation @ np.asarray(config.ring_geometry.local_hole_center_m)
            * config.scene.object_scale + translation)
    return RingProbeSet(ring_ids, np.setdiff1d(np.arange(len(local)), ring_ids), candidates,
                        vertices, hole, rotation @ np.asarray((0.0, 0.0, 1.0)))


def fit_ring_geometry(probes: RingProbeSet, positions: np.ndarray) -> dict:
    """Rigid least-squares fit of the fixed rest ring, including reflection correction."""
    rest = probes.world_rest_vertices[probes.ring_vertex_ids]
    current = positions[probes.ring_vertex_ids]
    rest_center, current_center = rest.mean(axis=0), current.mean(axis=0)
    u, _singular_values, vt = np.linalg.svd((rest - rest_center).T @ (current - current_center))
    proper = np.eye(3)
    proper[2, 2] = np.linalg.det(u @ vt)
    rotation = u @ proper @ vt
    fitted = (rest - rest_center) @ rotation + current_center
    return {
        "hole_center_m": (probes.world_rest_hole_center_m - rest_center) @ rotation + current_center,
        "ring_normal": probes.world_rest_ring_normal @ rotation,
        "ring_fit_rms_m": float(np.sqrt(np.mean(np.sum((fitted - current) ** 2, axis=1)))),
        "body_position_m": positions[probes.body_vertex_ids].mean(axis=0),
    }


def solve_ring_commands(handles: GenesisSceneHandles, config: RingOnStickConfig,
                        targets: RingTargets) -> tuple[np.ndarray, list[dict]]:
    """Solve robot targets with an IK warm start; leave physics and the FEM state untouched."""
    import genesis as gs
    import torch

    commands = np.empty((len(targets.xyz_m), 8), dtype=np.float64)
    warm = handles.robot.get_qpos().clone()
    errors = []
    for step in range(len(commands)):
        solved, error = handles.robot.inverse_kinematics(
            link=handles.end_effector_link,
            pos=torch.as_tensor(targets.xyz_m[step:step + 1], dtype=gs.tc_float, device=gs.device),
            quat=torch.as_tensor(targets.quat_wxyz[step:step + 1], dtype=gs.tc_float, device=gs.device),
            init_qpos=warm, max_samples=1, dofs_idx_local=handles.arm_dofs_idx_local,
            return_error=True, **asdict(config.ik),
        )
        commands[step, :6] = host(solved)[0, handles.arm_qs_idx_local]
        commands[step, 6:] = targets.aperture_m[step] / 2.0
        warm = solved
        errors.append({"step": step, "error": host(error).tolist()})
    # Persist the exact dispatched precision in a portable float64 archive.
    commands = host(torch.as_tensor(commands, dtype=gs.tc_float, device=gs.device)).astype(np.float64)
    return commands, errors


class RingSnapController:
    """Capture a two-finger ring patch once, then clear it before opening at step 315."""

    def __init__(self, handles: GenesisSceneHandles, probes: RingProbeSet, config: RingOnStickConfig,
                 destination: Path, progress):
        handles.snap_controller.use_external_controller()
        self.handles, self.config = handles, config.snap_contact
        self.release_at, self.destination, self.progress = config.release_step, destination, progress
        self.candidates = probes.snap_candidate_vertex_ids
        self.activation_step = None
        self.release_step = None
        self.warned_unsnapped = False
        self.fingers = tuple((link, _finger_collision_mesh(link)) for link in
                             (handles.left_finger_link, handles.right_finger_link)) if self.config.enabled else ()
        self.bindings = {"asset": handles.deformable_asset.name,
                         "contact_mechanism": "snap-assisted" if self.config.enabled else "native_contact",
                         "activation_step": None, "release_step": None, "patches": [], "rows": []}
        _write_json(destination / "snap_bindings.json", self.bindings)

    def _select_patches(self, positions: np.ndarray) -> list[dict]:
        configured = self.config.vertex_ids_by_finger
        if configured is None:
            return select_snap_patches(self.candidates, positions, self.fingers, self.config)

        import igl

        patches = []
        for vertex_ids, (link, mesh) in zip(configured, self.fingers):
            vertex_ids = np.asarray(vertex_ids, dtype=np.int64)
            link_position, link_rotation = _link_frame(link)
            local = (positions[vertex_ids] - link_position) @ link_rotation
            distances, *_ = igl.signed_distance(
                local, np.asarray(mesh.vertices), np.asarray(mesh.faces))
            coordinates = positions[vertex_ids]
            patches.append({
                "vertex_ids": vertex_ids.tolist(),
                "signed_distances_m": distances.tolist(),
                "capture_positions_m": coordinates.tolist(),
                "patch_spread_m": float(np.linalg.norm(
                    coordinates[:, None] - coordinates, axis=2).max()),
                "patch_rank": int(np.linalg.matrix_rank(coordinates - coordinates.mean(axis=0))),
                "selection": "configured_vertex_ids",
            })
        return patches

    def before_step(self, step: int) -> None:
        if not self.config.enabled:
            return
        if step == self.release_at:
            self.handles.scene.clear_rigid_fem_snap_constraints()
            self.release_step = step
            self.bindings["release_step"] = step
            self.bindings["active_rows_after_clear"] = len(self.handles.scene.get_rigid_fem_snap_constraints()["rows"])
            _write_json(self.destination / "snap_bindings.json", self.bindings)
            self.progress(f"Snap cleared before dispatching step {step}; capture permanently disabled")
        if self.release_step is not None or self.activation_step is not None:
            return
        if self.config.attach_stop_step is not None and step >= self.config.attach_stop_step:
            if not self.warned_unsnapped:
                self.progress("WARNING ring remained unsnapped: no two-finger patch in the capture window")
                self.warned_unsnapped = True
            return
        if step < self.config.attach_start_step:
            return
        positions = host(self.handles.fem.get_verts_pos())[0]
        patches = self._select_patches(positions)
        if not all(patch["vertex_ids"] for patch in patches):
            return
        indices, links, stiffness = [], [], []
        for side, patch, (link, _mesh) in zip(("left", "right"), patches, self.fingers):
            count = len(patch["vertex_ids"])
            indices.extend(patch["vertex_ids"])
            links.extend([link] * count)
            stiffness.extend([self.config.stiffness_per_finger_npm / count] * count)
            patch.update(finger=side, rigid_link_name=str(link.name),
                         stiffness_per_row_npm=self.config.stiffness_per_finger_npm / count)
        row_ids = self.handles.scene.add_rigid_fem_snap_constraints(
            self.handles.fem, indices, links, stiffness,
            damping_time_s=self.config.damping_time_s, env_idx=0,
        )
        rows = [row for row in self.handles.scene.get_rigid_fem_snap_constraints()["rows"]
                if row["row_id"] in row_ids]
        for patch, (link, _mesh) in zip(patches, self.fingers):
            own_rows = [row for row in rows if row["rigid_link_idx"] == int(link.idx)]
            patch["row_ids"] = [row["row_id"] for row in own_rows]
            patch["link_local_anchors_m"] = [row["local_anchor_m"] for row in own_rows]
        self.activation_step = step
        self.bindings.update(activation_step=step, patches=patches, rows=rows)
        _write_json(self.destination / "snap_bindings.json", self.bindings)
        self.progress(f"Ring snap attached before step {step}: counts={[len(p['vertex_ids']) for p in patches]}, rows={list(row_ids)}")

    def telemetry(self, positions: np.ndarray) -> dict:
        current = self.handles.scene.get_rigid_fem_snap_constraints()
        rows, dt = current["rows"], current["substep_dt_s"]
        result = {"enabled": self.config.enabled, "attached": bool(rows), "active_count": len(rows),
                  "activation_step": self.activation_step, "release_step": self.release_step,
                  "selected_vertex_ids": [vertex for patch in self.bindings["patches"] for vertex in patch["vertex_ids"]],
                  "impulse_scope": "last_physical_substep", "substep_dt_s": dt,
                  "completed_physical_substep_index": current["completed_physical_substep_index"],
                  "fingers": {}}
        all_errors = []
        for side, (link, _mesh) in zip(("left", "right"), self.fingers):
            own_rows = [row for row in rows if row["rigid_link_idx"] == int(link.idx)]
            position, rotation = _link_frame(link)
            errors = [float(np.linalg.norm(positions[row["vertex_idx_local"]]
                                           - (position + rotation @ row["local_anchor_m"]))) for row in own_rows]
            all_errors.extend(errors)
            impulse = np.asarray([row["impulse_world_ns"] for row in own_rows], dtype=np.float64).reshape(-1, 3).sum(0)
            force = impulse / dt if dt is not None else np.zeros(3)
            result["fingers"][side] = {
                "active_count": len(own_rows), "vertex_ids": [row["vertex_idx_local"] for row in own_rows],
                "mean_error_m": float(np.mean(errors)) if errors else None,
                "max_error_m": max(errors) if errors else None,
                "fem_impulse_world_ns": impulse.tolist(), "fem_force_world_n": force.tolist(),
                "rigid_force_world_n": (-force).tolist(),
            }
        result["mean_error_m"] = float(np.mean(all_errors)) if all_errors else None
        result["max_error_m"] = max(all_errors) if all_errors else None
        return result


def aggregate_stick_contacts(handles: GenesisSceneHandles, batch: object) -> dict:
    impulse = np.asarray(batch.normal_impulse_ns, dtype=np.float64)
    selected = ((np.asarray(batch.env_idx) == 0)
                & (np.asarray(batch.fem_entity_idx) == int(handles.fem.idx))
                & (np.asarray(batch.fem_entity_names, dtype=object) == str(handles.fem.name))
                & (np.asarray(batch.rigid_entity_names, dtype=object) == STICK_ENTITY_NAME)
                & (impulse > 0.0)
                & np.asarray([getattr(mode, "value", mode) != "NO_CONTACT" for mode in batch.modes], dtype=bool))
    count = int(selected.sum())
    return {"active_contact_count": count, "normal_impulse_ns": float(impulse[selected].sum()),
            "mean_contact_point_m": np.asarray(batch.point_m)[selected].mean(0).tolist() if count else None,
            "impulse_scope": "last_physical_substep"}


def robot_telemetry(handles: GenesisSceneHandles) -> dict:
    dofs = host(handles.robot.get_dofs_position(
        dofs_idx_local=(*handles.arm_dofs_idx_local, *handles.finger_dofs_idx_local))).reshape(8)
    return {"eef_xyz_m": host(handles.end_effector_link.get_pos()).reshape(3).tolist(),
            "eef_quat_wxyz": host(handles.end_effector_link.get_quat()).reshape(4).tolist(),
            "controlled_dof_positions": dofs.tolist(), "aperture_m": float(dofs[6:].sum())}


def collect_ring_telemetry(handles: GenesisSceneHandles, config: RingOnStickConfig,
                           probes: RingProbeSet, targets: RingTargets, dispatched: np.ndarray,
                           step: int, snap: RingSnapController,
                           positions: np.ndarray | None = None) -> dict:
    if positions is None:
        positions = host(handles.fem.get_verts_pos())[0]
    geometry = fit_ring_geometry(probes, positions)
    stand = config.scene.support_fixture
    center = np.asarray(stand.stick_center_m)
    tip = center - np.asarray((0.0, stand.stick_length_m / 2.0, 0.0))
    hole = geometry["hole_center_m"]
    return jsonable({
        "step": step, "simulation_time_s": (step + 1) / config.control_freq, "phase": phase_at(step),
        "target_eef_xyz_m": targets.xyz_m[step], "target_eef_quat_wxyz": targets.quat_wxyz[step],
        "target_aperture_m": targets.aperture_m[step], "commanded_controlled_dof_positions": dispatched,
        "robot": robot_telemetry(handles), **geometry, "object_min_z_m": float(positions[:, 2].min()),
        "hole_radial_distance_to_stick_axis_m": float(np.linalg.norm((hole - center)[[0, 2]])),
        "insertion_distance_from_tip_m": float(hole[1] - tip[1]),
        "ring_normal_stick_axis_alignment_abs": float(abs(geometry["ring_normal"][1])),
        "snap": snap.telemetry(positions),
        "stick_contact": aggregate_stick_contacts(handles, handles.scene.get_rigid_fem_contacts()),
    })


def write_ring_report(destination: Path, run: dict) -> None:
    lines = ["# Clawhauser ring-on-stick run", "", f"Status: {run['status']}; mode: {run['mode']}.",
             "", "This experiment uses snap-assisted grasping and native rigid–FEM stick contact.",
             f"Completed {run['last_completed_step'] + 1} / {run['horizon']} control steps "
             f"at {run['control_freq']} Hz, with {run['physics_substeps_completed']} physical substeps."]
    if run["mode"] == "scene":
        lines.append("Kinematic preview only; the object remains at rest and no physical step was executed.")
    telemetry_path = destination / "telemetry.jsonl"
    if telemetry_path.is_file():
        rows = [json.loads(line) for line in telemetry_path.read_text().splitlines()]
        attached = [row for row in rows if row["snap"]["active_count"]]
        free_hang = [row for row in rows if row["phase"] == "free_hang"]
        lines.extend(["", f"Snap active in {len(attached)} recorded control states."])
        if rows:
            last = rows[-1]
            lines.append(f"Final hole center: {last['hole_center_m']}; object minimum Z: {last['object_min_z_m']:.6f} m.")
        if free_hang:
            lines.append(
                f"Free-hang observations: {len(free_hang)} states; "
                f"{sum(row['stick_contact']['active_contact_count'] > 0 for row in free_hang)} with positive stick impulse; "
                f"maximum snap rows {max(row['snap']['active_count'] for row in free_hang)}; "
                f"minimum object Z {min(row['object_min_z_m'] for row in free_hang):.6f} m."
            )
        lines.append("These observations require joint review with the videos; completion alone does not assert manipulation success.")
    if "error_message" in run:
        lines.extend(["", f"Error: {run['error_type']}: {run['error_message']}"])
    if run.get("encoded_videos"):
        lines.append("")
        for name, video in run["encoded_videos"].items():
            lines.append(f"{name}: {video['frame_count']} frames, {video['fps']} fps, {video['duration_s']:.3f} s; `{video['path']}`.")
    lines.extend(["", "Artifacts:", ""])
    lines.extend(f"- `{path}`" for path in run["artifacts"].values())
    (destination / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_ring_on_stick_experiment(
    config_path: Path, destination: Path, *, assets_dir: Path, precision: str = "64", mode: str,
                                  max_steps: int | None = None, preview: str = "initial",
                                  rgb: bool = True) -> None:
    import genesis as gs
    import torch

    if mode not in ("scene", "rollout"):
        raise ValueError("mode must be scene or rollout")
    config = load_ring_on_stick_config(config_path)
    if max_steps is not None and not 1 <= max_steps <= config.horizon:
        raise ValueError(f"--max-steps must be between 1 and {config.horizon}")
    destination = Path(destination).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "config.yaml").write_text(yaml.safe_dump(config.effective, sort_keys=False))
    artifacts = ["config.yaml", "run.json", "run.log", "rest_geometry.json", "REPORT.md"]
    if mode == "rollout":
        artifacts += ["commands.npz", "ik_errors.json", "snap_bindings.json", "telemetry.jsonl", "final_fem_state.npz"]
        if rgb:
            artifacts.append("frames")
    else:
        artifacts += ["frames", "preview.json"]
    run = {"mode": mode, "precision": precision, "asset": config.scene.object_asset, "status": "building", "phase": "initialization",
           "contact_mechanism": "snap-assisted" if config.snap_contact.enabled else "native_contact",
           "physical_evidence": mode == "rollout",
           "last_completed_step": -1, "horizon": config.horizon, "control_freq": config.control_freq,
           "simulation_time_s": 0.0, "physics_substeps_per_control_step": config.scene.substeps,
           "physics_substeps_completed": 0, "video_fps": config.video_fps,
           "render_every_control_steps": config.render_every_control_steps, "first_rendered_step": 0,
           "camera_names": [config.scene.camera[0], *[camera[0] for camera in config.scene.additional_cameras]],
           "rgb_enabled": bool(rgb and mode == "rollout"),
           "artifacts": {name: str(destination / name) for name in artifacts},
           "preview": preview if mode == "scene" else None}
    _write_json(destination / "run.json", run)
    physics_step_wall_s = []
    with (destination / "run.log").open("a", buffering=1) as log:
        def progress(message: str) -> None:
            print(message, flush=True)
            log.write(message + "\n")

        try:
            progress(f"{mode} Clawhauser ring-on-stick; {run['contact_mechanism']}; output={destination}")
            handles = build_genesis_scene(config.scene, assets_dir=assets_dir, precision=precision)
            probes = resolve_ring_probes(handles.deformable_asset, config)
            counts = {"ring_vertices": len(probes.ring_vertex_ids), "body_vertices": len(probes.body_vertex_ids),
                      "snap_candidates": len(probes.snap_candidate_vertex_ids)}
            _write_json(destination / "rest_geometry.json", {**asdict(probes), "counts": counts,
                        "ring_geometry": asdict(config.ring_geometry),
                        "object_min_z_m": float(probes.world_rest_vertices[:, 2].min())})
            progress(f"Rest geometry counts: {counts}")
            targets = interpolate_ring_targets(config)
            controlled_dofs = (*handles.arm_dofs_idx_local, *handles.finger_dofs_idx_local)
            if mode == "scene":
                step = PREVIEW_STEPS[preview]
                selected = RingTargets(targets.xyz_m[step:step + 1], targets.quat_wxyz[step:step + 1],
                                       targets.aperture_m[step:step + 1])
                commands, errors = solve_ring_commands(handles, config, selected)
                handles.robot.set_dofs_position(commands[:1], dofs_idx_local=controlled_dofs, zero_velocity=True)
                render_frames(handles, destination, 0,
                              preview_label=f"KINEMATIC PREVIEW: {preview}; layout/reach only; object at rest")
                actual = robot_telemetry(handles)
                _write_json(destination / "preview.json", {
                    "physical_evidence": False, "preview": preview, "target_step": step, "robot": actual,
                    "target_xyz_m": selected.xyz_m[0], "target_quat_wxyz": selected.quat_wxyz[0],
                    "target_aperture_m": selected.aperture_m[0], "ik_errors": errors,
                    "position_error_m": float(np.linalg.norm(np.asarray(actual["eef_xyz_m"]) - selected.xyz_m[0])),
                    "object_aabb_m": [probes.world_rest_vertices.min(0), probes.world_rest_vertices.max(0)],
                })
                progress(f"Kinematic preview {preview}: {actual}; IK error={errors}")
                run.update(status="preview_complete", phase="kinematic_preview")
                return
            commands, errors = solve_ring_commands(handles, config, targets)
            _write_json(destination / "ik_errors.json", {"rows": errors})
            initial = commands[0].copy()
            # Only the robot is initialized. No object resets occur during the episode.
            handles.robot.set_dofs_position(initial[None], dofs_idx_local=controlled_dofs, zero_velocity=True)
            config.effective["scene"]["initial_arm_position_rad"] = initial[:6].tolist()
            config.effective["scene"]["initial_aperture_m"] = float(initial[6:].sum())
            (destination / "config.yaml").write_text(yaml.safe_dump(config.effective, sort_keys=False))
            np.savez(destination / "commands.npz", commands=commands,
                     initial_controlled_dof_positions=initial, horizon=config.horizon, control_freq=config.control_freq,
                     target_xyz_m=targets.xyz_m, target_quat_wxyz=targets.quat_wxyz,
                     target_aperture_m=targets.aperture_m, ik_errors=np.asarray([row["error"] for row in errors]))
            dispatch = torch.as_tensor(commands, dtype=gs.tc_float, device=gs.device)
            snap = RingSnapController(handles, probes, config, destination, progress)
            horizon = config.horizon if max_steps is None else max_steps
            run.update(status="running", actual_initial_controlled_dof_positions=robot_telemetry(handles)["controlled_dof_positions"])
            _write_json(destination / "run.json", run)
            progress(f"IK solved {len(commands)} targets; executing the first {horizon} control steps")
            with (destination / "telemetry.jsonl").open("w", buffering=1) as telemetry:
                for step in range(horizon):
                    snap.before_step(step)
                    handles.robot.control_dofs_position(dispatch[step:step + 1], dofs_idx_local=controlled_dofs)
                    physics_step_wall_s.append(step_physics(handles.scene))
                    positions = host(handles.fem.get_verts_pos())[0]
                    run.update(last_completed_step=step, phase=phase_at(step),
                               simulation_time_s=(step + 1) / config.control_freq,
                               physics_substeps_completed=(step + 1) * config.scene.substeps)
                    row = collect_ring_telemetry(
                        handles, config, probes, targets, commands[step], step, snap, positions)
                    telemetry.write(json.dumps(row) + "\n")
                    if rgb:
                        render_frames(handles, destination, step)
                    _write_json(destination / "run.json", run)
                    progress(f"step={step} phase={row['phase']} time={row['simulation_time_s']:.3f}s "
                             f"min_z={row['object_min_z_m']:.6f} snap={row['snap']['active_count']} "
                             f"radial={row['hole_radial_distance_to_stick_axis_m']:.6f} "
                             f"stick_contacts={row['stick_contact']['active_contact_count']}")
            np.savez(destination / "final_fem_state.npz", positions_m=host(handles.fem.get_verts_pos())[0],
                     velocities_mps=host(handles.fem.get_verts_vel())[0], tetrahedra=handles.deformable_asset.mesh.tetrahedra,
                     part_labels=handles.deformable_asset.material_arrays["tet_part_labels"],
                     last_completed_step=run["last_completed_step"])
            run["status"] = "complete" if horizon == config.horizon else "prefix_complete"
            progress(f"Finished {horizon} steps. Encode the persisted rollout frames separately.")
        finally:
            # Preserve a failed prefix without catching or suppressing the original exception.
            if physics_step_wall_s:
                run["physics_step_wall_s"] = physics_step_wall_s
                run["physics_total_wall_s"] = sum(physics_step_wall_s)
            kind, error, tb = sys.exc_info()
            if error is not None:
                run.update(status="failed", error_type=kind.__name__, error_message=str(error))
                traceback.print_exception(kind, error, tb, file=log)
            _write_json(destination / "run.json", run)
            write_ring_report(destination, run)


def encode_ring_run(destination: Path) -> dict:
    """Encode persisted contiguous physical frames; no simulator or IK is started."""
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont

    destination = Path(destination).expanduser().resolve()
    run = json.loads((destination / "run.json").read_text())
    if run["mode"] == "scene":
        raise ValueError("kinematic previews cannot be encoded as physical episodes")
    videos = {}
    for camera in run["camera_names"]:
        directory = destination / "frames" / camera
        steps = []
        while (directory / f"{len(steps):06d}.png").is_file():
            steps.append(len(steps))
        if run["status"] == "complete" and len(steps) != run["horizon"]:
            raise ValueError(f"complete run camera {camera} must have {run['horizon']} contiguous frames; found {len(steps)}")
        if not steps:
            raise ValueError(f"no contiguous rollout frames for {camera}")
        path = destination / f"{camera}.mp4"
        with imageio.get_writer(path, fps=30, codec="libx264", macro_block_size=None,
                                ffmpeg_params=["-crf", "18", "-pix_fmt", "yuv420p"]) as writer:
            for step in steps:
                with Image.open(directory / f"{step:06d}.png") as source:
                    frame = source.convert("RGB")
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 0, 188, 34), fill="#15191e")
                draw.text((10, 5), "snap-assisted", font=ImageFont.truetype("DejaVuSans.ttf", 22), fill="white")
                writer.append_data(np.asarray(frame))
        videos[camera] = {"path": str(path), "frame_count": len(steps), "fps": 30,
                          "duration_s": len(steps) / 30.0, "frame_steps": steps}
        run["artifacts"][f"{camera}.mp4"] = str(path)
    run["encoded_videos"] = videos
    _write_json(destination / "run.json", run)
    write_ring_report(destination, run)
    with (destination / "run.log").open("a") as log:
        log.write("Encoded videos: " + json.dumps(videos) + "\n")
    return videos
