"""Continuous compliant-grasp dinosaur demos with configurable choreography."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import yaml

from .assets.medit import reconstruct_boundary_faces
from .snap_contact import SnapContactConfig, _finger_collision_mesh, _link_frame, load_snap_contact_config, select_snap_patches
from .contact_scene import GenesisSceneConfig, RobotInstanceConfig, StaticMeshConfig, _rotation_matrix_xyzw, build_genesis_scene
from .scene_config import DirectionalLightConfig
from .bimanual import (
    BimanualTargets, _robot_telemetry, contact_center_offsets, set_robot_configuration,
    _write_json, host, interpolate_bimanual_targets, jsonable, render_bimanual_frames,
    solve_bimanual_commands, step_bimanual_scene,
)
from .waypoint_control import IKConfig, Waypoint, _normalized, _slerp

ROLES = ("neck", "tail")
PHASES = ((30, "initial"), (90, "approach"), (120, "close"), (135, "grip_hold"),
          (195, "lift"), (225, "airborne_hold"), (285, "compress"),
          (315, "compressed_hold"), (345, "recover"), (405, "stretch"),
          (435, "stretched_hold"), (450, "relax"))


@dataclass(frozen=True)
class DinoDemoConfig:
    scene: GenesisSceneConfig
    ik: IKConfig
    roles: tuple[str, str]
    waypoints: tuple[tuple[Waypoint, ...], ...]
    control_freq: int
    horizon: int
    snap_contact: SnapContactConfig
    regions: dict
    effective: dict


def load_config(path):
    payload = yaml.safe_load(Path(path).read_text())
    roles = tuple(row["role"] for row in payload["robots"])
    robots = tuple(RobotInstanceConfig(
        row["entity_name"], tuple(row["base_position_m"]), tuple(row["base_orientation_xyzw"]),
        tuple(row["initial_arm_position_rad"]), row["initial_aperture_m"], tuple(row["gripper_color_rgba"]),
    ) for row in payload["robots"])
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in payload["scene"].items()}
    values["snap_contact"] = load_snap_contact_config(payload.get("snap_contact"))
    values["fill_directional_lights"] = tuple(DirectionalLightConfig(
        tuple(row["direction"]), tuple(row["color_rgb"]), row["intensity"])
        for row in payload["scene"].get("fill_directional_lights", []))
    values["static_meshes"] = tuple(StaticMeshConfig(
        name=row["name"], file=Path(row["file"]), position_m=tuple(row["position_m"]),
        orientation_xyzw=tuple(row.get("orientation_xyzw", (0,0,0,1))),
        collision=row.get("collision",False), scale=row.get("scale",1.0),
    ) for row in payload["scene"].get("static_meshes", []))
    cameras = tuple((row["name"], tuple(row["position_m"]), tuple(row["lookat_m"]), row["fov_deg"])
                    for row in payload["cameras"])
    control = payload["control"]
    scene = GenesisSceneConfig(
        **values, dt_s=1.0 / control["control_freq"],
        substeps=control["simulation_substeps_per_control_step"], seed=payload["seed"],
        requires_jac_and_ik=True, enable_goal_fixture=False,
        robot_base_position_m=robots[0].base_position_m,
        robot_base_orientation_xyzw=robots[0].base_orientation_xyzw,
        initial_arm_position_rad=robots[0].initial_arm_position_rad,
        initial_aperture_m=robots[0].initial_aperture_m,
        gripper_color_rgba=robots[0].gripper_color_rgba, additional_robots=robots[1:],
        camera=cameras[0], additional_cameras=cameras[1:], camera_resolution=tuple(payload["camera_resolution"]),
    )
    waypoints = tuple(tuple(Waypoint(row["step"], tuple(row["xyz_m"]), tuple(row["quat_wxyz"]),
                                     row["aperture_m"]) for row in payload["waypoints"][role]) for role in roles)
    return DinoDemoConfig(scene, IKConfig(**payload["ik"]), roles, waypoints, control["control_freq"],
                          control["H"], scene.snap_contact,
                          payload["regions"], payload)


def smooth_targets(config, offsets):
    """Ease contact-center motion and orientation before converting to EEF targets."""
    targets = interpolate_bimanual_targets(config)
    xyz, aperture, quaternions = targets.xyz_m.copy(), targets.aperture_m.copy(), targets.quat_wxyz.copy()
    for role, knots in enumerate(config.waypoints):
        aligned = [_normalized(knots[0].quat_wxyz)]
        for knot in knots[1:]:
            q = _normalized(knot.quat_wxyz)
            aligned.append(-q if np.dot(aligned[-1], q) < 0.0 else q)
        for index, (left, right) in enumerate(zip(knots, knots[1:])):
            steps = np.arange(left.step, right.step + 1)
            u = (steps - left.step) / (right.step - left.step)
            s = u * u * (3.0 - 2.0 * u)
            xyz[steps, role] = ((1.0 - s[:, None]) * np.asarray(left.xyz_m)
                                + s[:, None] * np.asarray(right.xyz_m))
            aperture[steps, role] = (1.0 - s) * left.aperture_m + s * right.aperture_m
            quaternions[steps, role] = [_slerp(aligned[index], aligned[index+1], float(fraction)) for fraction in s]
        for step in range(config.horizon):
            q = quaternions[step, role]
            xyz[step, role] -= _rotation_matrix_xyzw(tuple(q[[1, 2, 3, 0]])) @ offsets[role]
    return BimanualTargets(xyz, quaternions, aperture)


class DinoGrasps:
    """Attach only nearby bilateral finger patches; all subsequent motion is solved by SAP/FEM."""
    def __init__(self, handles, config, destination):
        handles.snap_controller.use_external_controller()
        self.handles, self.config, self.destination = handles, config.snap_contact, destination
        self.roles = config.roles
        self.windows = {role: tuple(config.effective.get("grasp_windows", {}).get(
            role, (self.config.attach_start_step, self.config.attach_stop_step))) for role in config.roles}
        self.bindings = {}
        vertices = handles.deformable_asset.mesh.vertices
        faces, _ = reconstruct_boundary_faces(handles.deformable_asset.mesh.tetrahedra)
        surface = np.unique(faces)
        self.candidates = {}
        self.fingers = {}
        for role, robot in zip(config.roles, handles.robots):
            low, high = np.asarray(config.regions[role])
            eligible = np.flatnonzero(np.all((vertices >= low) & (vertices <= high), axis=1))
            self.candidates[role] = np.intersect1d(surface, eligible)
            self.fingers[role] = tuple((link, _finger_collision_mesh(link))
                                      for link in (robot.left_finger_link, robot.right_finger_link))

    def before_step(self, step):
        if not self.config.enabled:
            return
        active_roles = [role for role in self.roles if self.windows[role][0] <= step and (
            self.windows[role][1] is None or step < self.windows[role][1])]
        if not active_roles:
            return
        positions = host(self.handles.fem.get_verts_pos())[0]
        for role in active_roles:
            if role in self.bindings:
                continue
            patches = select_snap_patches(self.candidates[role], positions, self.fingers[role], self.config)
            if not all(patch["vertex_ids"] for patch in patches):
                continue
            for (link, _), patch in zip(self.fingers[role], patches):
                ids = patch["vertex_ids"]
                self.handles.scene.add_rigid_fem_snap_constraints(
                    self.handles.fem, ids, [link] * len(ids),
                    [self.config.stiffness_per_finger_npm / len(ids)] * len(ids),
                    damping_time_s=self.config.damping_time_s,
                )
                patch["link_idx"] = link.idx
            self.bindings[role] = {"step": step, "patches": patches}
            _write_json(self.destination / "snap_bindings.json", self.bindings)
            print(f"Captured {role}: {[len(p['vertex_ids']) for p in patches]} vertices before step {step}", flush=True)
        for role in self.roles:
            stop = self.windows[role][1]
            if stop is not None and step == stop - 1 and role not in self.bindings:
                print(f"WARNING: {role} has no bilateral grasp", flush=True)

    def measurements(self, positions):
        rows = self.handles.scene.get_rigid_fem_snap_constraints()["rows"]
        result = {}
        for role in self.roles:
            errors = []
            for link, _ in self.fingers[role]:
                origin, rotation = _link_frame(link)
                for row in rows:
                    if row["rigid_link_idx"] == link.idx:
                        anchor = origin + rotation @ np.asarray(row["local_anchor_m"])
                        errors.append(float(np.linalg.norm(positions[row["vertex_idx_local"]] - anchor)))
            result[role] = {"active_count": len(errors), "max_error_m": max(errors, default=0.0)}
        return result


def measurements(rest, positions, tets, region_ids):
    centered = rest - rest.mean(0)
    current = positions - positions.mean(0)
    u, _, vt = np.linalg.svd(centered.T @ current)
    rotation = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    residual = np.linalg.norm(current - centered @ rotation, axis=1)
    rest_edges = rest[tets[:, 1:]] - rest[tets[:, :1]]
    edges = positions[tets[:, 1:]] - positions[tets[:, :1]]
    relative_volume = np.linalg.det(edges) / np.linalg.det(rest_edges)
    centers = {name: positions[ids].mean(0) for name, ids in region_ids.items()}
    role_a, role_b = tuple(region_ids)
    span = float(np.linalg.norm(centers[role_a] - centers[role_b]))
    result = {"min_z_m": float(positions[:, 2].min()), "center_m": positions.mean(0),
            "aabb_m": [positions.min(0), positions.max(0)],
            "shape_residual_rms_m": float(np.sqrt(np.mean(residual ** 2))),
            "shape_residual_p95_m": float(np.percentile(residual, 95)),
            "grasp_span_m": span,
            "region_centers_m": centers, "inverted_tet_count": int(np.sum(relative_volume <= 0)),
            "volume_ratio_min": float(relative_volume.min()), "volume_ratio_max": float(relative_volume.max())}
    if (role_a, role_b) == ROLES:
        result["neck_tail_distance_m"] = span
    return result


def run_demo(
    config_path: Path, destination: Path, *, assets_dir: Path, precision: str = "64",
    mode: str = "rollout", max_steps: int | None = None, preview_step: int = 0, rgb: bool = True,
) -> None:
    import genesis as gs
    import torch

    destination = Path(destination).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=False)
    config = load_config(config_path)
    mechanism = "native_contact_plus_local_snap" if config.snap_contact.enabled else "native_contact"
    (destination / "config.yaml").write_text(yaml.safe_dump(config.effective, sort_keys=False))
    phases = config.effective.get("phases", [
        {"end_step": stop, "name": name, "label": name.replace("_", " ").title()} for stop, name in PHASES
    ])
    run = {"mode": mode, "status": "building", "last_completed_step": -1, "horizon": config.horizon,
           "control_freq": config.control_freq, "video_fps": config.control_freq,
           "substeps_per_control": config.scene.substeps, "render_every_control_steps": 1 if rgb or mode == "scene" else None,
           "first_rendered_step": 0 if rgb or mode == "scene" else None,
           "rgb_enabled": bool(rgb or mode == "scene"),
           "camera_names": [config.scene.camera[0], *[c[0] for c in config.scene.additional_cameras]],
           "contact_mechanism": mechanism, "phases": phases, "precision": precision,
           "video_keyframes": config.effective.get("video_keyframes", [0, 119, 194, 284, 404, 449])}
    _write_json(destination / "run.json", run)
    handles = build_genesis_scene(config.scene, assets_dir=assets_dir, precision=precision)
    offsets = contact_center_offsets(handles)
    targets = smooth_targets(config, offsets)
    _write_json(destination / "contact_center_offsets.json", {"roles": config.roles, "offsets_m": offsets})
    if mode == "scene":
        selected = BimanualTargets(targets.xyz_m[preview_step:preview_step+1],
                                   targets.quat_wxyz[preview_step:preview_step+1],
                                   targets.aperture_m[preview_step:preview_step+1])
        commands, errors = solve_bimanual_commands(handles, config, selected, roles=config.roles)
        set_robot_configuration(handles, commands[0])
        render_bimanual_frames(handles, destination, 0, preview_label="SCENE / IK PREVIEW")
        grasps = DinoGrasps(handles, config, destination)
        positions = host(handles.fem.get_verts_pos())[0]
        patches = {role: select_snap_patches(grasps.candidates[role], positions,
                                            grasps.fingers[role], config.snap_contact) for role in config.roles}
        _write_json(destination / "preview.json", {"step": preview_step, "ik_errors": errors,
                    "robots": _robot_telemetry(handles, roles=config.roles), "nearby_finger_patches": patches})
        run["status"] = "preview_complete"
    else:
        commands, errors = solve_bimanual_commands(handles, config, targets, roles=config.roles)
        _write_json(destination / "ik_errors.json", {"rows": errors})
        set_robot_configuration(handles, commands[0])
        np.savez(destination / "commands.npz", commands=commands, target_xyz_m=targets.xyz_m,
                 target_quat_wxyz=targets.quat_wxyz, target_aperture_m=targets.aperture_m,
                 roles=config.roles, control_freq=config.control_freq)
        dispatch = torch.as_tensor(commands, dtype=gs.tc_float, device=gs.device)
        rest = host(handles.fem.get_verts_pos())[0].copy()
        grasps = DinoGrasps(handles, config, destination)
        region_ids = grasps.candidates
        state_dir = destination / "states"
        state_dir.mkdir()
        np.savez(destination / "initial_state.npz", positions_m=rest,
                 tetrahedra=handles.deformable_asset.mesh.tetrahedra)
        horizon = config.horizon if max_steps is None else min(config.horizon, max_steps)
        physics_step_wall_s = []
        run.update(status="running", requested_execution_steps=horizon)
        started = time.monotonic()
        try:
            with (destination / "telemetry.jsonl").open("w", buffering=1) as telemetry:
                for step in range(horizon):
                    grasps.before_step(step)
                    physics_step_wall_s.append(step_bimanual_scene(handles, dispatch[step]))
                    positions = host(handles.fem.get_verts_pos())[0]
                    robots = _robot_telemetry(handles, roles=config.roles)
                    np.savez(state_dir / f"{step:06d}.npz", positions_m=positions,
                             robot_dofs=np.asarray([r["controlled_dof_positions"] for r in robots]))
                    shape = measurements(rest, positions, handles.deformable_asset.mesh.tetrahedra, region_ids)
                    phase = next(row["name"] for row in phases if step < row["end_step"])
                    row = {"step": step, "simulation_time_s": (step+1)/config.control_freq, "phase": phase,
                           "object": shape, "robots": robots, "grasps": grasps.measurements(positions)}
                    telemetry.write(json.dumps(jsonable(row)) + "\n")
                    if rgb:
                        render_bimanual_frames(handles, destination, step)
                    run.update(last_completed_step=step, simulation_time_s=(step+1)/config.control_freq,
                               elapsed_s=time.monotonic()-started, phase=phase)
                    _write_json(destination / "run.json", run)
                    if step % 15 == 0 or step == horizon-1:
                        print(f"step={step} phase={phase} zmin={shape['min_z_m']:.4f} "
                              f"span={shape['grasp_span_m']:.4f} "
                              f"shape_rms={shape['shape_residual_rms_m']:.4f} "
                              f"inverted={shape['inverted_tet_count']}", flush=True)
        finally:
            run["physics_step_wall_s"] = physics_step_wall_s
            run["physics_total_wall_s"] = sum(physics_step_wall_s)
            _write_json(destination / "run.json", run)
        run["status"] = "complete" if horizon == config.horizon else "prefix_complete"
    _write_json(destination / "run.json", run)
    print(f"Finished: {run['status']}", flush=True)
