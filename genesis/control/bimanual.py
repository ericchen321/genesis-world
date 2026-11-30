"""Shared bimanual commands, observations and Genesis camera output."""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from enum import Enum
import json
from pathlib import Path
import time

import numpy as np
import torch

from genesis.utils.misc import tensor_to_array

from .contact_scene import GenesisSceneHandles
from .snap_contact import _finger_collision_mesh, _link_frame
from .waypoint_control import _interpolate_quaternions


@dataclass(frozen=True)
class BimanualTargets:
    xyz_m: np.ndarray
    quat_wxyz: np.ndarray
    aperture_m: np.ndarray


def host(value: object) -> np.ndarray:
    return tensor_to_array(value) if isinstance(value, torch.Tensor) else np.asarray(value)


def jsonable(value: object) -> object:
    if is_dataclass(value):
        return jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.ndarray, torch.Tensor)):
        return host(value).tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    return value


def interpolate_bimanual_targets(config) -> BimanualTargets:
    steps = np.arange(config.horizon)
    xyz = np.empty((config.horizon, 2, 3), dtype=np.float64)
    quat = np.empty((config.horizon, 2, 4), dtype=np.float64)
    aperture = np.empty((config.horizon, 2), dtype=np.float64)
    for role, waypoints in enumerate(config.waypoints):
        knots = [w.step for w in waypoints]
        for axis in range(3):
            xyz[:, role, axis] = np.interp(steps, knots, [w.xyz_m[axis] for w in waypoints])
        quat[:, role] = _interpolate_quaternions(waypoints, config.horizon)
        aperture[:, role] = np.interp(steps, knots, [w.aperture_m for w in waypoints])
    return BimanualTargets(xyz, quat, aperture)


def solve_bimanual_commands(handles: GenesisSceneHandles, config,
                            targets: BimanualTargets, *, roles: tuple[str, ...]) -> tuple[np.ndarray, list[dict]]:
    """IK only changes warm-start arrays; it never advances physics or resets the object."""
    import genesis as gs
    import torch

    commands = np.empty((len(targets.xyz_m), 2, 8), dtype=np.float64)
    errors = []
    for role_index, robot in enumerate(handles.robots):
        warm = robot.robot.get_qpos().clone()
        for step in range(len(commands)):
            if step and (np.array_equal(targets.xyz_m[step, role_index], targets.xyz_m[step - 1, role_index])
                         and np.array_equal(targets.quat_wxyz[step, role_index], targets.quat_wxyz[step - 1, role_index])):
                commands[step, role_index, :6] = commands[step - 1, role_index, :6]
                commands[step, role_index, 6:] = targets.aperture_m[step, role_index] / 2.0
                errors.append(dict(errors[-1], step=step))
                continue
            solved, error = robot.robot.inverse_kinematics(
                link=robot.end_effector_link,
                pos=torch.as_tensor(targets.xyz_m[step, role_index][None], dtype=gs.tc_float, device=gs.device),
                quat=torch.as_tensor(targets.quat_wxyz[step, role_index][None], dtype=gs.tc_float, device=gs.device),
                init_qpos=warm, max_samples=1, dofs_idx_local=robot.arm_dofs_idx_local,
                return_error=True, **asdict(config.ik),
            )
            commands[step, role_index, :6] = host(solved)[0, robot.arm_qs_idx_local]
            commands[step, role_index, 6:] = targets.aperture_m[step, role_index] / 2.0
            warm = solved
            errors.append({"step": step, "role": roles[role_index], "error": host(error).tolist()})
        print(f"IK solved {roles[role_index]}: {len(commands)} targets", flush=True)
    # Archive the exact numbers representable by the dispatch tensor, stored as float64.
    commands = host(torch.as_tensor(commands, dtype=gs.tc_float, device=gs.device)).astype(np.float64)
    return commands, errors


def step_bimanual_scene(handles: GenesisSceneHandles, commands: torch.Tensor) -> float:
    """Both control writes precede exactly one shared scene step."""
    for role_index, robot in enumerate(handles.robots):
        robot.robot.control_dofs_position(
            commands[role_index:role_index + 1],
            dofs_idx_local=(*robot.arm_dofs_idx_local, *robot.finger_dofs_idx_local),
        )
    return step_physics(handles.scene)


def _robot_telemetry(handles: GenesisSceneHandles, *, roles: tuple[str, ...]) -> list[dict]:
    records = []
    for role, robot in zip(roles, handles.robots):
        dofs = host(robot.robot.get_dofs_position(
            dofs_idx_local=(*robot.arm_dofs_idx_local, *robot.finger_dofs_idx_local))).reshape(8)
        records.append({"role": role, "eef_xyz_m": host(robot.end_effector_link.get_pos()).reshape(3).tolist(),
                        "eef_quat_wxyz": host(robot.end_effector_link.get_quat()).reshape(4).tolist(),
                        "controlled_dof_positions": dofs.tolist(), "aperture_m": float(dofs[6:].sum())})
    return records


def render_bimanual_frames(handles: GenesisSceneHandles, destination: Path, step: int,
                          *, preview_label: str | None = None) -> None:
    import genesis as gs
    import torch
    from PIL import Image, ImageDraw

    for obj in handles.deformables:
        positions = obj.fem.get_verts_pos()
        indices = torch.as_tensor(obj.visual_vertex_indices, dtype=torch.int64, device=gs.device)
        obj.visual_overlay.set_vverts(positions.index_select(1, indices),
                                     envs_idx=torch.tensor([0], dtype=gs.tc_int, device=gs.device))
    for name, camera in zip(handles.camera_names, handles.cameras):
        rgb, *_ = camera.render(rgb=True, depth=False, segmentation=False, normal=False)
        pixels = host(rgb)
        if pixels.ndim == 4:
            pixels = pixels[0]
        frame = Image.fromarray(pixels.astype(np.uint8))
        if preview_label is not None:
            ImageDraw.Draw(frame).rectangle((0, 0, frame.width, 30), fill="black")
            ImageDraw.Draw(frame).text((10, 8), preview_label, fill="white")
        path = destination / "frames" / name / f"{step:06d}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.save(path)


def _write_json(path: Path, payload: dict) -> None:
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(jsonable(payload), indent=2) + "\n")
    pending.replace(path)


def contact_center_offsets(handles) -> np.ndarray:
    """Measure each finger collision mesh center in end_link coordinates, then average the pair."""
    offsets = []
    for robot in handles.robots:
        origin, rotation = _link_frame(robot.end_effector_link)
        centers = []
        for finger in (robot.left_finger_link, robot.right_finger_link):
            mesh = _finger_collision_mesh(finger)
            finger_origin, finger_rotation = _link_frame(finger)
            center_world = mesh.bounds.mean(axis=0) @ finger_rotation.T + finger_origin
            centers.append((center_world - origin) @ rotation)
        offsets.append(np.mean(centers, axis=0))
    return np.asarray(offsets)


def set_robot_configuration(handles, commands):
    for robot, row in zip(handles.robots, commands):
        robot.robot.set_dofs_position(row[None],
            dofs_idx_local=(*robot.arm_dofs_idx_local, *robot.finger_dofs_idx_local), zero_velocity=True)

def step_physics(scene) -> float:
    """Measure the wall time of one physics step after pending control writes complete."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    scene.step(update_visualizer=False, refresh_visualizer=False)
    torch.cuda.synchronize()
    return time.perf_counter() - start
