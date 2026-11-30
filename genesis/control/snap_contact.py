"""Shared local surface snapping for waypoint, batched and multi-robot scenes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from genesis.utils.misc import tensor_to_array

from .assets.medit import reconstruct_boundary_faces


def host(value):
    return tensor_to_array(value) if isinstance(value, torch.Tensor) else np.asarray(value)


@dataclass(frozen=True)
class SnapContactConfig:
    enabled: bool = True
    attach_start_step: int = 0
    attach_stop_step: int | None = None
    near_surface_m: float = 0.002
    # Optional restriction to surfaces facing the opposing finger.
    inward_normal_min_cosine: float | None = None
    points_per_finger: int = 4
    stiffness_per_finger_npm: float = 10000.0
    damping_time_s: float = 0.01
    release_step: int | None = None
    release_on_open: bool = True
    part_ids: tuple[int, ...] | None = None
    deformable_names: tuple[str, ...] | None = None
    robot_names: tuple[str, ...] | None = None
    # Robot entity name -> asset-rest OBB {center_m, axes, bounds_m, part_ids?}.
    snap_regions: dict[str, dict] | None = None
    vertex_ids_by_finger: tuple[tuple[int, ...], tuple[int, ...]] | None = None


def load_snap_contact_config(payload: dict | None = None) -> SnapContactConfig:
    values = dict(payload or {})
    scalar_types = {
        "enabled": bool,
        "release_on_open": bool,
        "attach_start_step": int,
        "attach_stop_step": int,
        "release_step": int,
        "points_per_finger": int,
        "near_surface_m": float,
        "inward_normal_min_cosine": float,
        "stiffness_per_finger_npm": float,
        "damping_time_s": float,
    }
    for name, value_type in scalar_types.items():
        if name in values and values[name] is not None:
            values[name] = value_type(values[name])
    for name in ("part_ids", "deformable_names", "robot_names"):
        if values.get(name) is not None:
            values[name] = tuple(values[name])
    return SnapContactConfig(**values)


class SnapContactController:
    """Acquire bilateral surface patches on closing commands; release on opening.

    Installed on the shared scene's pre-step callback so all stepping entry points
    use the same default. ``snap_regions`` may assign each robot entity an
    asset-rest-frame OBB (and optional part ids) when multiple grippers need
    distinct semantic patches on the same deformable.
    """

    def __init__(self, handles, config: SnapContactConfig, batch_size: int):
        self.handles, self.config = handles, config
        self.enabled = config.enabled
        self.step = 0
        self.events = []
        self.robots = tuple(robot for robot in handles.robots if
                            config.robot_names is None or robot.robot.name in config.robot_names)
        self.objects = tuple(obj for obj in handles.deformables if
                             config.deformable_names is None or obj.fem.name in config.deformable_names)
        self.fingers = {}
        self.candidates = {}
        self.previous_aperture = {
            robot.robot.idx: host(robot.robot.get_dofs_position(
                dofs_idx_local=robot.finger_dofs_idx_local)).reshape(batch_size, 2).sum(1)
            for robot in self.robots
        }
        self.closing = {robot.robot.idx: np.zeros(batch_size, dtype=bool) for robot in self.robots}
        self.batch_size = batch_size

    def use_external_controller(self):
        """A specialized task owns capture and release instead of the default policy."""
        self.enabled = False

    def _prepare_geometry(self):
        if self.fingers:
            return
        for robot in self.robots:
            self.fingers[robot.robot.idx] = tuple(
                (link, _finger_collision_mesh(link))
                for link in (robot.left_finger_link, robot.right_finger_link)
            )
            region = (self.config.snap_regions or {}).get(robot.robot.name)
            for obj in self.objects:
                faces, owners = reconstruct_boundary_faces(obj.asset.mesh.tetrahedra)
                candidates = np.unique(faces)
                part_ids = self.config.part_ids if region is None else region.get(
                    "part_ids", self.config.part_ids)
                if part_ids is not None:
                    labels = obj.asset.material_arrays["tet_part_labels"]
                    if region is None:
                        part_vertices = np.unique(obj.asset.mesh.tetrahedra[np.isin(labels, part_ids)])
                        candidates = np.intersect1d(candidates, part_vertices)
                    else:
                        candidates = np.unique(faces[np.isin(labels[owners], part_ids)])
                if region is not None:
                    vertices = obj.asset.mesh.vertices
                    center = np.asarray(region["center_m"], dtype=np.float64)
                    axes = np.asarray(region["axes"], dtype=np.float64)
                    axes = axes / np.linalg.norm(axes, axis=1)[:, None]
                    lower, upper = np.asarray(region["bounds_m"], dtype=np.float64)
                    coordinates = (vertices - center) @ axes.T
                    eligible = np.flatnonzero(np.all(
                        (coordinates >= lower) & (coordinates <= upper), axis=1))
                    candidates = np.intersect1d(candidates, eligible)
                self.candidates[(robot.robot.idx, obj.fem.idx)] = candidates

    def _release(self, env_idx, robot_idx):
        # Genesis' public clear API is entity-wide. Compact its native rows to
        # release just this environment/gripper without recapturing other anchors.
        handler = self.handles.scene.sim.coupler.rigid_fem_snap
        retained = [row for row in handler.bindings if
                    (row["env_idx"], row["rigid_entity_idx"]) != (env_idx, robot_idx)]
        removed = len(handler.bindings) - len(retained)
        if not removed:
            return
        for destination, row in enumerate(retained):
            handler._copy_binding_row(destination, row["row_id"])
        handler.bindings = [dict(row, row_id=i) for i, row in enumerate(retained)]
        handler.n_contact_pairs[None] = len(retained)
        handler.completed_substep = None
        coarse = self.handles.scene.sim.coupler.rigid_fem_snap_coarse
        if coarse is not None:
            coarse.active.fill(False)
        self.events.append(dict(event="release", step=self.step, env_idx=env_idx,
                                robot_idx=robot_idx, count=removed))

    def before_step(self):
        if not self.enabled:
            return
        from genesis.utils.misc import qd_to_torch

        # Read the current position targets, not measured aperture: deformation
        # under load must not look like an intentional open/release command.
        targets = host(qd_to_torch(self.handles.scene.sim.rigid_solver.dofs_state.ctrl_pos, transpose=True))
        handler = self.handles.scene.sim.coupler.rigid_fem_snap
        released = self.config.release_step is not None and self.step >= self.config.release_step
        in_window = self.step >= self.config.attach_start_step and (
            self.config.attach_stop_step is None or self.step < self.config.attach_stop_step)
        positions = {}
        for robot in self.robots:
            idx = robot.robot.idx
            finger_dofs = [robot.robot.dof_start + dof for dof in robot.finger_dofs_idx_local]
            apertures = targets[:, finger_dofs].sum(1)
            delta = apertures - self.previous_aperture[idx]
            self.closing[idx][delta < -1e-9] = True
            self.closing[idx][delta > 1e-9] = False
            self.previous_aperture[idx] = apertures.copy()
            for env_idx in range(self.batch_size):
                if released or (self.config.release_on_open and delta[env_idx] > 1e-9):
                    self._release(env_idx, idx)
                if released or not in_window or not self.closing[idx][env_idx]:
                    continue
                if any(row["env_idx"] == env_idx and row["rigid_entity_idx"] == idx
                       for row in handler.bindings):
                    continue
                self._prepare_geometry()
                for obj in self.objects:
                    if obj.fem.idx not in positions:
                        positions[obj.fem.idx] = host(obj.fem.get_verts_pos())
                    patches = select_snap_patches(self.candidates[(idx, obj.fem.idx)],
                                                  positions[obj.fem.idx][env_idx],
                                                  self.fingers[idx], self.config, env_idx)
                    if not all(patch["vertex_ids"] for patch in patches):
                        continue
                    indices, links, stiffness = [], [], []
                    for patch, (link, _) in zip(patches, self.fingers[idx]):
                        count = len(patch["vertex_ids"])
                        indices.extend(patch["vertex_ids"])
                        links.extend([link] * count)
                        stiffness.extend([self.config.stiffness_per_finger_npm / count] * count)
                    self.handles.scene.add_rigid_fem_snap_constraints(
                        obj.fem, indices, links, stiffness, damping_time_s=self.config.damping_time_s, env_idx=env_idx)
                    self.events.append(dict(event="attach", step=self.step, env_idx=env_idx,
                                            robot_idx=idx, fem_entity_name=obj.fem.name, patches=patches))
                    break
        self.step += 1

    def telemetry(self, env_idx):
        handler = self.handles.scene.sim.coupler.rigid_fem_snap
        rows = [] if handler is None else [row for row in handler.bindings if row["env_idx"] == env_idx]
        robots = {}
        for robot in self.robots:
            robot_rows = [row for row in rows if row["rigid_entity_idx"] == robot.robot.idx]
            robots[robot.robot.name] = {
                "active_count": len(robot_rows),
                "vertex_ids": [row["vertex_idx_local"] for row in robot_rows],
            }
        return {"enabled": self.config.enabled, "active_count": len(rows),
                "vertex_ids": [row["vertex_idx_local"] for row in rows], "robots": robots}


def _link_frame(link: object, env_idx: int = 0) -> tuple[np.ndarray, np.ndarray]:
    from .contact_scene import _rotation_matrix_xyzw

    position = host(link.get_pos(relative=False)).reshape(-1, 3)[env_idx]
    quaternion = host(link.get_quat(relative=False)).reshape(-1, 4)[env_idx]
    return position, _rotation_matrix_xyzw(tuple(quaternion[[1, 2, 3, 0]]))


def _finger_collision_mesh(link: object) -> object:
    """Cache actual scaled collision geometry, including every geom-to-link transform."""
    import trimesh
    from .contact_scene import _rotation_matrix_xyzw

    position, rotation = _link_frame(link)
    meshes = []
    for geom in link.geoms:
        mesh = geom.get_trimesh().copy()
        geom_position = host(geom.get_pos(relative=False)).reshape(-1, 3)[0]
        geom_quaternion = host(geom.get_quat(relative=False)).reshape(-1, 4)[0]
        geom_rotation = _rotation_matrix_xyzw(tuple(geom_quaternion[[1, 2, 3, 0]]))
        mesh.vertices = (np.asarray(mesh.vertices) @ geom_rotation.T + geom_position - position) @ rotation
        meshes.append(mesh)
    return trimesh.util.concatenate(meshes)


def select_snap_patches(candidate_ids: np.ndarray, positions: np.ndarray,
                        fingers: tuple[tuple[object, object], ...], config: SnapContactConfig, env_idx: int = 0) -> list[dict]:
    """Bounded exact mesh queries, unique ownership, then spatially spread surface points."""
    import igl

    nearby = []
    frames = [_link_frame(link, env_idx) for link, _mesh in fingers]
    centers = [p + rotation @ mesh.bounds.mean(axis=0)
               for (_link, mesh), (p, rotation) in zip(fingers, frames)]
    for finger_index, ((_link, mesh), (p, rotation)) in enumerate(zip(fingers, frames)):
        local = (positions[candidate_ids] - p) @ rotation
        box = mesh.bounds
        mask = np.all((local >= box[0] - config.near_surface_m) &
                      (local <= box[1] + config.near_surface_m), axis=1)
        ids, local = candidate_ids[mask], local[mask]
        distances = np.empty(len(ids), dtype=np.float64)
        face_indices = np.empty(len(ids), dtype=np.int64)
        for start in range(0, len(ids), 16):
            distances[start:start + 16], face_indices[start:start + 16], *_ = igl.signed_distance(
                local[start:start + 16], np.asarray(mesh.vertices), np.asarray(mesh.faces))
        selected = np.abs(distances) <= config.near_surface_m
        if config.inward_normal_min_cosine is not None:
            inward = (centers[1 - finger_index] - centers[finger_index]) @ rotation
            inward /= np.linalg.norm(inward)
            selected &= mesh.face_normals[face_indices] @ inward >= config.inward_normal_min_cosine
        nearby.append({int(vertex): float(distance) for vertex, distance in zip(ids[selected], distances[selected])})
    owners = {}
    for finger_index, candidates in enumerate(nearby):
        for vertex, distance in candidates.items():
            preference = (abs(distance), finger_index)
            if vertex not in owners or preference < owners[vertex][0]:
                owners[vertex] = (preference, finger_index)
    patches = []
    for finger_index, candidates in enumerate(nearby):
        remaining = sorted(vertex for vertex in candidates if owners[vertex][1] == finger_index)
        selected = []
        if remaining:
            selected.append(min(remaining, key=lambda vertex: (abs(candidates[vertex]), vertex)))
            remaining.remove(selected[0])
        while remaining and len(selected) < config.points_per_finger:
            vertex = min(remaining, key=lambda item: (
                -float(np.linalg.norm(positions[selected] - positions[item], axis=1).min()), item))
            selected.append(vertex)
            remaining.remove(vertex)
        coordinates = positions[selected]
        spread = float(np.linalg.norm(coordinates[:, None] - coordinates, axis=2).max()) if selected else 0.0
        rank = int(np.linalg.matrix_rank(coordinates - coordinates.mean(axis=0), tol=1e-5)) if selected else 0
        patches.append({"vertex_ids": selected, "signed_distances_m": [candidates[v] for v in selected],
                        "capture_positions_m": coordinates.tolist(), "patch_spread_m": spread, "patch_rank": rank})
    return patches
