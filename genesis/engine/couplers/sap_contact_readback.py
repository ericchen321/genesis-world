"""Public ownership and completed contact records for SAP."""

from enum import IntEnum
from typing import NamedTuple

import numpy as np
import quadrants as qd
import torch

from genesis.engine.rigid_fem_contact import (
    RigidFEMContactBatch,
    RigidFEMContactMode,
    RigidFEMContactNotReadyError,
    RigidFEMContactOwnershipReceipt,
    RigidFEMContactUnavailableError,
    RigidFEMWhitelistEntry,
    RigidFEMWhitelistReceipt,
)
from genesis.utils.data import Data, DataKind, Size, field
from genesis.utils.misc import qd_to_numpy


CONTACTS = Size("readback_contacts")


class RigidFEMReadbackMode(IntEnum):
    STICK = 0
    SLIDE = 1
    NO_CONTACT = 2


class SAPContactReadbackState(Data, kind=DataKind.SCRATCH, shape=(CONTACTS,)):
    """Solved contact quantities captured before the solvers integrate."""

    normal_impulse: qd.Tensor = field(float)
    tangential_impulse: qd.Tensor = field((float, 3))
    tangential_velocity: qd.Tensor = field((float, 3), labels="friction_details")
    mode: qd.Tensor = field(int, labels="friction_details")


class RigidFEMContactReadback:
    """Build-time provenance and readback of the latest solved native SAP contacts."""

    def __init__(
        self,
        rigid_entities,
        rigid_geoms,
        fem_entities,
        faces_range,
        n_faces: int,
        n_elements: int,
        capacity: int,
        ground_height: float | None,
        substep_dt: float,
    ) -> None:
        self.state = SAPContactReadbackState(sizes=dict(readback_contacts=capacity)) if capacity else None
        self._completed: tuple[int, int] | None = None
        self._substep_dt = substep_dt
        self._n_elements = n_elements
        self._links = {link.idx: link for entity in rigid_entities for link in entity.links}
        self._face_geom_idx = np.full(n_faces, -1, dtype=np.int64)
        self._fem_entities = tuple(fem_entities)
        self._fem_element_ends = np.array(
            [entity.el_start + entity.n_elements for entity in fem_entities], dtype=np.int64
        )
        allowed_geoms = set()
        for geom, (start, end) in zip(rigid_geoms, faces_range, strict=True):
            if end > start:
                self._face_geom_idx[start:end] = geom.idx
                allowed_geoms.add(geom.idx)

        entries = []
        for entity in rigid_entities:
            links = tuple(link for link in entity.links if any(geom.idx in allowed_geoms for geom in link.geoms))
            geoms = tuple(geom for link in links for geom in link.geoms if geom.idx in allowed_geoms)
            requested = entity.material.coup_collision_links
            entries.append(
                RigidFEMWhitelistEntry(
                    rigid_entity_idx=entity.idx,
                    rigid_entity_name=entity.name,
                    collision_enabled=bool(entity.material.needs_coup and entity.material.enable_coup_collision),
                    requested_link_names=None if requested is None else tuple(requested),
                    resolved_link_indices=tuple(link.idx for link in links),
                    resolved_link_names=tuple(link.name for link in links),
                    resolved_geom_indices=tuple(geom.idx for geom in geoms),
                    enabled_face_count=sum(geom.n_faces for geom in geoms),
                    total_face_count=entity.n_faces,
                )
            )
        enabled = self._face_geom_idx >= 0
        whitelist = RigidFEMWhitelistReceipt(
            entries=tuple(entries),
            enabled_face_count=int(enabled.sum()),
            total_face_count=n_faces,
            face_enabled_by_index=dict(enumerate(enabled.tolist())),
        )
        self.ownership = RigidFEMContactOwnershipReceipt(
            whitelist_receipt=whitelist,
            rigid_fem_contact_enabled=True,
            floor_tet_contact_enabled=False,
            floor_height_m=ground_height,
        )

    def complete(self, scene_step: int, substep: int) -> None:
        """Mark the snapshot available for a completed coupling pass."""
        self._completed = (scene_step, substep)

    def reset(self) -> None:
        """Invalidate the snapshot until the next completed substep."""
        self._completed = None

    def read(self, pairs) -> RigidFEMContactBatch:
        """Materialize an immutable batch in stable contact order."""
        if self._completed is None:
            raise RigidFEMContactNotReadyError("No SAP substep has completed since scene build or reset.")
        n_contacts = 0 if pairs is None else qd_to_numpy(pairs.n_pairs, transpose=True).item()
        if n_contacts:
            prefix = slice(n_contacts)
            assert self.state is not None
            env_idx = qd_to_numpy(pairs.batch_idx, row_mask=prefix, transpose=True).astype(np.int64)
            rigid_link_idx = qd_to_numpy(pairs.link_idx, row_mask=prefix, transpose=True).astype(np.int64)
            elem_idx = qd_to_numpy(pairs.geom_idx0, row_mask=prefix, transpose=True).astype(np.int64)
            keys = qd_to_numpy(pairs.key, row_mask=prefix, transpose=True)
            faces_idx = (keys // self._n_elements).astype(np.int64)
            if np.any(faces_idx >= len(self._face_geom_idx)) or np.any(self._face_geom_idx[faces_idx] < 0):
                raise RigidFEMContactUnavailableError("SAP rigid–FEM contact references a face outside its ownership.")
            rigid_geom_idx = self._face_geom_idx[faces_idx]
            links = tuple(self._links[i_link] for i_link in rigid_link_idx)
            rigid_entity_idx = np.array([link.entity.idx for link in links], dtype=np.int64)
            owners = np.searchsorted(self._fem_element_ends, elem_idx, side="right")
            fem_entities = tuple(self._fem_entities[i_entity] for i_entity in owners)
            fem_entity_idx = np.array([entity.idx for entity in fem_entities], dtype=np.int64)
            fem_element_idx_local = elem_idx - np.array([entity.el_start for entity in fem_entities], dtype=np.int64)

            positions = qd_to_numpy(pairs.contact_pos, row_mask=prefix, transpose=True).astype(np.float64)
            normal = qd_to_numpy(pairs.normal, row_mask=prefix, transpose=True).astype(np.float64)
            signed_gap = qd_to_numpy(pairs.contact_info.phi0, row_mask=prefix, transpose=True).astype(np.float64)
            normal_impulse = qd_to_numpy(self.state.normal_impulse, row_mask=prefix, transpose=True).astype(np.float64)
            tangential_impulse = qd_to_numpy(
                self.state.tangential_impulse, row_mask=prefix, transpose=True
            ).astype(np.float64)
            tangential_velocity = qd_to_numpy(
                self.state.tangential_velocity, row_mask=prefix, transpose=True
            ).astype(np.float64)
            mode_values = qd_to_numpy(self.state.mode, row_mask=prefix, transpose=True)
            # Normalize at public double precision and remove rounding drift off the contact plane.
            normal /= np.linalg.norm(normal, axis=1)[:, None]
            tangential_impulse -= np.sum(tangential_impulse * normal, axis=1)[:, None] * normal
            tangential_velocity -= np.sum(tangential_velocity * normal, axis=1)[:, None] * normal
        else:
            env_idx = rigid_entity_idx = rigid_link_idx = rigid_geom_idx = np.empty(0, dtype=np.int64)
            fem_entity_idx = fem_element_idx_local = faces_idx = mode_values = np.empty(0, dtype=np.int64)
            links = fem_entities = ()
            positions = normal = tangential_impulse = tangential_velocity = np.empty((0, 3), dtype=np.float64)
            signed_gap = normal_impulse = np.empty(0, dtype=np.float64)

        ordered = np.lexsort(
            (
                positions[:, 2],
                positions[:, 1],
                positions[:, 0],
                faces_idx,
                fem_element_idx_local,
                fem_entity_idx,
                rigid_geom_idx,
                rigid_link_idx,
                rigid_entity_idx,
                env_idx,
            )
        )
        completed_scene_step, completed_substep = self._completed
        return RigidFEMContactBatch(
            env_idx=env_idx[ordered],
            rigid_entity_idx=rigid_entity_idx[ordered],
            rigid_link_idx=rigid_link_idx[ordered],
            rigid_geom_idx=rigid_geom_idx[ordered],
            fem_entity_idx=fem_entity_idx[ordered],
            fem_element_idx_local=fem_element_idx_local[ordered],
            rigid_entity_names=tuple(links[i_row].entity.name for i_row in ordered),
            rigid_link_names=tuple(links[i_row].name for i_row in ordered),
            fem_entity_names=tuple(fem_entities[i_row].name for i_row in ordered),
            point_m=positions[ordered],
            normal_world=normal[ordered],
            signed_gap_m=signed_gap[ordered],
            penetration_m=np.maximum(-signed_gap[ordered], 0.0),
            normal_impulse_ns=normal_impulse[ordered],
            tangential_impulse_world_ns=tangential_impulse[ordered],
            relative_tangential_velocity_world_mps=tangential_velocity[ordered],
            modes=tuple(RigidFEMContactMode[RigidFEMReadbackMode(mode_values[i_row]).name] for i_row in ordered),
            completed_scene_step=completed_scene_step,
            completed_substep=completed_substep,
            dt_s=self._substep_dt,
            whitelist_receipt=self.ownership.whitelist_receipt,
        )


class FEMFEMContactReadback:
    """Read native hydroelastic FEM–FEM contacts with their entity-local tet identities."""

    def __init__(self, fem_entities, contact_pairs, capacity: int, substep_dt: float):
        self.state = (
            SAPContactReadbackState(sizes=dict(readback_contacts=capacity), unused=dict(friction_details=True))
            if capacity else None
        )
        self._completed: tuple[int, int] | None = None
        self._substep_dt = substep_dt
        self._pairs = contact_pairs
        self._entities = tuple(entity for entity in fem_entities if entity.n_elements)
        self._element_ends = np.array([entity.el_start + entity.n_elements for entity in self._entities])

    def complete(self, scene_step: int, substep: int) -> None:
        self._completed = (scene_step, substep)

    def reset(self) -> None:
        self._completed = None

    def read(self):
        if self._completed is None:
            raise RigidFEMContactNotReadyError("No SAP FEM–FEM substep has completed since scene build or reset.")
        pairs = self._pairs
        count = int(pairs.n_pairs[None])
        rows = []
        if count:
            prefix = slice(count)
            env_indices = qd_to_numpy(pairs.batch_idx, row_mask=prefix, transpose=True)
            elems0 = qd_to_numpy(pairs.geom_idx0, row_mask=prefix, transpose=True)
            elems1 = qd_to_numpy(pairs.geom_idx1, row_mask=prefix, transpose=True)
            owners0 = np.searchsorted(self._element_ends, elems0, side="right")
            owners1 = np.searchsorted(self._element_ends, elems1, side="right")
            positions = qd_to_numpy(pairs.contact_pos, row_mask=prefix, transpose=True)
            normals = qd_to_numpy(pairs.normal, row_mask=prefix, transpose=True)
            gaps = qd_to_numpy(pairs.contact_info.phi0, row_mask=prefix, transpose=True)
            normal_impulses = qd_to_numpy(self.state.normal_impulse, row_mask=prefix, transpose=True)
            tangential_impulses = qd_to_numpy(self.state.tangential_impulse, row_mask=prefix, transpose=True)
            for i in range(count):
                entity0, entity1 = self._entities[owners0[i]], self._entities[owners1[i]]
                rows.append(
                    dict(
                        env_idx=int(env_indices[i]),
                        fem_entity_idx0=entity0.idx,
                        fem_entity_idx1=entity1.idx,
                        fem_entity_name0=entity0.name,
                        fem_entity_name1=entity1.name,
                        element_idx_global0=int(elems0[i]),
                        element_idx_global1=int(elems1[i]),
                        element_idx_local0=int(elems0[i]) - entity0.el_start,
                        element_idx_local1=int(elems1[i]) - entity1.el_start,
                        contact_point_m=positions[i].tolist(),
                        normal_world=normals[i].tolist(),
                        signed_gap_m=float(gaps[i]),
                        gap_definition="hydroelastic_effective_phi0",
                        normal_impulse_ns=float(normal_impulses[i]),
                        tangential_impulse_world_ns=tangential_impulses[i].tolist(),
                    )
                )
            rows.sort(
                key=lambda row: (
                    row["env_idx"], row["fem_entity_idx0"], row["fem_entity_idx1"],
                    row["element_idx_local0"], row["element_idx_local1"], *row["contact_point_m"],
                )
            )

        scene_step, substep = self._completed
        return dict(
            rows=rows, completed_scene_step_index=scene_step, completed_physical_substep_index=substep,
            dt_s=self._substep_dt,
        )


class SAPDirectStepHealth(NamedTuple):
    """Diagnostics of the accepted representation of a direct Newton direction."""

    rows: int
    residual_norm: float
    converged: bool


def measure_sap_direct_step(
    columns: torch.Tensor,
    jacobian_values: torch.Tensor,
    hessians: torch.Tensor,
    direction: torch.Tensor,
    gradient: torch.Tensor,
    fem_lower: torch.Tensor,
    rigid_mass: torch.Tensor,
    relative_tolerance: float,
) -> SAPDirectStepHealth:
    """Measure the residual of (A + J^T G J) x = -g using the current operator."""
    direction = direction.to(dtype=torch.float64)
    gradient = gradient.to(dtype=torch.float64)
    hessians = hessians.to(dtype=torch.float64)
    rigid_mass = rigid_mass.to(dtype=torch.float64)
    n_fem = fem_lower.shape[0]
    fem_direction = direction[:n_fem]
    lower = fem_lower.to_sparse_coo().coalesce()
    i_r, i_c = lower.indices()
    values = lower.values().to(dtype=torch.float64)
    product_fem = torch.zeros_like(fem_direction)
    product_fem.index_add_(0, i_r, values * fem_direction[i_c])
    off_diagonal = i_r != i_c
    product_fem.index_add_(0, i_c[off_diagonal], values[off_diagonal] * fem_direction[i_r[off_diagonal]])
    product_rigid = rigid_mass @ direction[n_fem:]
    residual = gradient + torch.cat((product_fem, product_rigid))

    if columns.numel():
        is_slot = columns >= 0
        cols_safe = columns.clamp(min=0)
        jacobian = torch.where(is_slot[..., None], jacobian_values, 0.0).to(dtype=torch.float64)
        velocity = (jacobian * direction[cols_safe, None]).sum(dim=1)
        dual = (hessians @ velocity[..., None])[..., 0]
        residual.index_add_(0, cols_safe[is_slot], (jacobian * dual[:, None, :]).sum(dim=-1)[is_slot])
        rows = int(jacobian.count_nonzero(dim=1).count_nonzero().item())
    else:
        rows = 0
    residual_norm = float(torch.linalg.vector_norm(residual).item())
    rhs_norm = float(torch.linalg.vector_norm(gradient).item())
    return SAPDirectStepHealth(rows, residual_norm, residual_norm <= relative_tolerance * rhs_norm)
