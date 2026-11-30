"""Material-region coarse modes shared by the SAP preconditioners."""

from typing import NamedTuple

import numpy as np
import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.simt as su
from genesis.engine.solvers.fem_solver import (
    VERTICES,
    FEMInfo,
    FEMState,
    FEMVertexConstraints,
    func_elastic_product,
    func_element_mapping_matrix,
    func_is_vertex_free,
)
from genesis.utils.data import ENVS, Data, DataKind, Size, field

MATERIAL_COARSE = "material_coarse"
COARSE_REGIONS = Size("sap_coarse_regions")
COARSE_VERTICES = Size("sap_coarse_vertices")
COARSE_ELEMENTS = Size("sap_coarse_elements")


class SAPMaterialCoarseInfo(Data, kind=DataKind.CONSTANT):
    """Overlapping vertex support and incident elements of each material region."""

    groups_vertex_start: qd.Tensor = field(int, shape=(COARSE_REGIONS + 1,))
    groups_vertices: qd.Tensor = field(int, shape=(COARSE_VERTICES,))
    groups_element_start: qd.Tensor = field(int, shape=(COARSE_REGIONS + 1,))
    groups_elements: qd.Tensor = field(int, shape=(COARSE_ELEMENTS,))
    groups_element_support: qd.Tensor = field(int, shape=(COARSE_ELEMENTS,))
    vertices_group_start: qd.Tensor = field(int, shape=(VERTICES + 1,))
    vertices_groups: qd.Tensor = field(int, shape=(COARSE_VERTICES,))
    vertices_preferred_group: qd.Tensor = field(int, shape=(VERTICES,))


class SAPMaterialCoarseState(Data, kind=DataKind.SCRATCH, shape=(COARSE_REGIONS, ENVS)):
    """The origin and Galerkin block of the six rigid motions of each region."""

    center: qd.Tensor = field((float, 3))
    active: qd.Tensor = field(bool)
    free_hessian: qd.Tensor = field((float, (6, 6)))
    inverse: qd.Tensor = field((float, (6, 6)))
    solution: qd.Tensor = field((float, 6))


class SAPMaterialCoarseLayout(NamedTuple):
    n_groups: int
    groups_vertex_start: np.ndarray
    groups_vertices: np.ndarray
    groups_element_start: np.ndarray
    groups_elements: np.ndarray
    groups_element_support: np.ndarray
    vertices_group_start: np.ndarray
    vertices_groups: np.ndarray
    vertices_preferred_group: np.ndarray


def build_material_coarse_layout(regions, tetrahedra: np.ndarray, n_vertices: int) -> SAPMaterialCoarseLayout:
    """Pack the two directions of the incidence between regions and vertices."""
    n_groups = len(regions)
    vertices = np.concatenate([region.verts_idx for region in regions], dtype=gs.np_int)
    elements = np.concatenate([region.elements_idx for region in regions], dtype=gs.np_int)
    groups_vertex_start = np.cumsum([0, *(len(region.verts_idx) for region in regions)], dtype=gs.np_int)
    groups_element_start = np.cumsum([0, *(len(region.elements_idx) for region in regions)], dtype=gs.np_int)
    membership = np.zeros(len(elements), dtype=gs.np_int)
    preferred_group = np.full(n_vertices, -1, dtype=gs.np_int)
    preferred_modulus = np.full(n_vertices, -np.inf, dtype=gs.np_float)
    for group, region in enumerate(regions):
        youngs_modulus = region.mu * (3.0 * region.lam + 2.0 * region.mu) / (region.lam + region.mu)
        preferred = region.verts_idx[youngs_modulus > preferred_modulus[region.verts_idx]]
        preferred_group[preferred] = group
        preferred_modulus[preferred] = youngs_modulus
        begin, end = groups_element_start[group : group + 2]
        supported_corners = np.isin(tetrahedra[region.elements_idx], region.verts_idx)
        membership[begin:end] = supported_corners @ np.array([1, 2, 4, 8], dtype=gs.np_int)

    vertices_group_start = np.empty(n_vertices + 1, dtype=gs.np_int)
    vertices_group_start[0] = 0
    np.cumsum(np.bincount(vertices, minlength=n_vertices), out=vertices_group_start[1:])
    groups = np.repeat(np.arange(n_groups, dtype=gs.np_int), np.diff(groups_vertex_start))
    vertices_groups = groups[np.argsort(vertices, kind="stable")]
    return SAPMaterialCoarseLayout(
        n_groups,
        groups_vertex_start,
        vertices,
        groups_element_start,
        elements,
        membership,
        vertices_group_start,
        vertices_groups,
        preferred_group,
    )


@qd.func
def func_region_basis(offset: qd.types.vector(3)) -> qd.types.matrix(3, 6):
    """Map translation and angular coefficients to a vertex velocity."""
    basis = qd.Matrix.zero(gs.qd_float, 3, 6)
    basis[:, :3] = qd.Matrix.identity(gs.qd_float, 3)
    basis[:, 3:] = -gu.qd_vec_to_skew(offset)
    return basis


@qd.func
def func_region_has_vertex(i_g: int, i_v: int, regions: SAPMaterialCoarseInfo) -> bool:
    """Return whether a vertex takes part in a material region."""
    enabled = False
    for i in range(regions.vertices_group_start[i_v], regions.vertices_group_start[i_v + 1]):
        enabled = enabled or regions.vertices_groups[i] == i_g
    return enabled


@qd.func
def func_prepare_material_coarse(
    incidence_start: qd.Tensor,
    fem_state: FEMState,
    coarse: SAPMaterialCoarseState,
    fem_info: FEMInfo,
    vertex_constraints: FEMVertexConstraints,
    regions: SAPMaterialCoarseInfo,
    fem_config: qd.template(),
    use_cooperative_kernels: qd.template(),
    use_all_materials: qd.template(),
):
    """Assemble the inertial and elastic region Hessians once per physical substep."""
    N_LANES = qd.static(32 if use_cooperative_kernels else 1)
    n_groups, n_envs = coarse.active.shape
    for i_t in range(n_groups * n_envs * N_LANES):
        i_lane = i_t % N_LANES
        i_g = i_t // N_LANES % n_groups
        i_b = i_t // (n_groups * N_LANES)
        begin = regions.groups_vertex_start[i_g]
        end = regions.groups_vertex_start[i_g + 1]
        is_constrained = vertex_constraints.envs_n_constraints[i_b] > 0
        n_active = 0
        n_free = 0
        center = qd.Vector.zero(gs.qd_float, 3)
        for i in range((end - begin + N_LANES - 1) // N_LANES):
            i_k = begin + i * N_LANES + i_lane
            if i_k < end:
                i_v = regions.groups_vertices[i_k]
                if func_is_vertex_free(i_v, i_b, is_constrained, vertex_constraints):
                    center = center + fem_state.vertices.pos[i_v, i_b]
                    n_free = n_free + 1
                    if qd.static(not use_all_materials):
                        if (
                            regions.vertices_preferred_group[i_v] == i_g
                            and incidence_start[i_v + 1, i_b] > incidence_start[i_v, i_b]
                        ):
                            n_active = n_active + 1
        if qd.static(N_LANES > 1):
            n_free = su.qd_block_sum(n_free)
            if qd.static(not use_all_materials):
                n_active = su.qd_block_sum(n_active)
            for j in qd.static(range(3)):
                center[j] = su.qd_block_sum(center[j])
        if i_lane == 0:
            coarse.center[i_g, i_b] = center / qd.max(1, n_free)
            coarse.active[i_g, i_b] = n_free > 0 and (use_all_materials or n_active > 0)

    for i_t in range(n_groups * n_envs * 6 * N_LANES):
        i_lane = i_t % N_LANES
        i_mode = i_t // N_LANES % 6
        i_g = i_t // (N_LANES * 6) % n_groups
        i_b = i_t // (n_groups * N_LANES * 6)
        projected = qd.Vector.zero(gs.qd_float, 6)
        if coarse.active[i_g, i_b]:
            center = coarse.center[i_g, i_b]
            is_constrained = vertex_constraints.envs_n_constraints[i_b] > 0
            dt2 = fem_info.dt2[None]
            inertia_factor = dt2 * (fem_info.damping_alpha_dt[None] + 1.0)
            begin = regions.groups_vertex_start[i_g]
            end = regions.groups_vertex_start[i_g + 1]
            for i in range((end - begin + N_LANES - 1) // N_LANES):
                i_k = begin + i * N_LANES + i_lane
                if i_k < end:
                    i_v = regions.groups_vertices[i_k]
                    if func_is_vertex_free(i_v, i_b, is_constrained, vertex_constraints):
                        P = func_region_basis(fem_state.vertices.pos[i_v, i_b] - center)
                        projected = projected + fem_info.vertices.mass_over_dt2[i_v] * inertia_factor * (
                            P.transpose() @ P[:, i_mode]
                        )

            begin = regions.groups_element_start[i_g]
            end = regions.groups_element_start[i_g + 1]
            for i in range((end - begin + N_LANES - 1) // N_LANES):
                i_k = begin + i * N_LANES + i_lane
                if i_k < end:
                    i_e = regions.groups_elements[i_k]
                    vertex_ids = fem_info.elements.el2v[i_e]
                    support = regions.groups_element_support[i_k]
                    offsets = qd.Matrix.zero(gs.qd_float, 3, 4)
                    delta = qd.Matrix.zero(gs.qd_float, 3, 4)
                    for k in qd.static(range(4)):
                        i_v = vertex_ids[k]
                        if support & (1 << k) and func_is_vertex_free(i_v, i_b, is_constrained, vertex_constraints):
                            offset = fem_state.vertices.pos[i_v, i_b] - center
                            offsets[:, k] = offset
                            delta[:, k] = func_region_basis(offset)[:, i_mode]
                        else:
                            support = support & ~(1 << k)
                    S = func_element_mapping_matrix(i_e, fem_info)
                    _, dP = func_elastic_product(i_e, i_b, S, delta, fem_state, fem_info, fem_config)
                    forces = fem_info.elements.V[i_e] * dt2 * fem_info.damping_beta_factor[None] * dP @ S.transpose()
                    for k in qd.static(range(4)):
                        if support & (1 << k):
                            projected = projected + func_region_basis(offsets[:, k]).transpose() @ forces[:, k]
        if qd.static(N_LANES > 1):
            for j in qd.static(range(6)):
                projected[j] = su.qd_block_sum(projected[j])
        if i_lane == 0:
            coarse.free_hessian[i_g, i_b][:, i_mode] = projected


@qd.func
def func_material_coarse_residual(
    i_g: int,
    i_b: int,
    i_lane: int,
    residual: qd.Tensor,
    fem_state: FEMState,
    coarse: SAPMaterialCoarseState,
    vertex_constraints: FEMVertexConstraints,
    regions: SAPMaterialCoarseInfo,
    use_cooperative_kernels: qd.template(),
):
    """Restrict the current residual to the material-region motion modes."""
    N_LANES = qd.static(32 if use_cooperative_kernels else 1)
    begin = regions.groups_vertex_start[i_g]
    end = regions.groups_vertex_start[i_g + 1]
    is_constrained = vertex_constraints.envs_n_constraints[i_b] > 0
    center = coarse.center[i_g, i_b]
    rhs = qd.Vector.zero(gs.qd_float, 6)
    for i in range((end - begin + N_LANES - 1) // N_LANES):
        i_k = begin + i * N_LANES + i_lane
        if i_k < end:
            i_v = regions.groups_vertices[i_k]
            if func_is_vertex_free(i_v, i_b, is_constrained, vertex_constraints):
                P = func_region_basis(fem_state.vertices.pos[i_v, i_b] - center)
                rhs = rhs + P.transpose() @ residual[i_v, i_b]
    if qd.static(N_LANES > 1):
        for j in qd.static(range(6)):
            rhs[j] = su.qd_block_sum(rhs[j])
    return rhs
