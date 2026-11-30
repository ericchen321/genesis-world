"""Direct Newton steps for SAP with the contact tangent of the current iterate."""

from dataclasses import dataclass

import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch


from genesis.engine.couplers.sap_contact_patch import ContactPatchHealth, ContactPatchSAPLinearSolver, ContactPatchSolveData
from genesis.engine.couplers.sap_enriched_pcg import EnrichedSAPLinearSolver
from genesis.utils.cudss_sparse import CudssDeviceSpdFactor
from genesis.utils.misc import tensor_to_array


@dataclass(frozen=True)
class ContactSchurSettings:
    regularization: float
    residual_rtol: float
    residual_atol: float
    refinement_steps: int
    compliance_cache_substeps: int
    compliance_cache_max_bytes: int


class SAPContactSchurSolver:
    """Solve the velocity-space Newton system using the exact active-contact Hessians."""

    def __init__(
        self,
        full_hessian: bool,
        *,
        method: str = "contact_schur",
        max_iterations: int = 200,
        rtol: float = 1e-8,
        rank_rtol: float = 1e-10,
        settings: ContactSchurSettings | None = None,
    ) -> None:
        self._full_hessian = full_hessian
        self._method = method
        self._max_iterations = max_iterations
        self._rtol = rtol
        self._rank_rtol = rank_rtol
        self._settings = settings
        self.patch_health: ContactPatchHealth | None = None
        self._compliance: torch.Tensor | None = None
        self._compliance_step = -1
        self._factor: CudssDeviceSpdFactor | None = None

    def close(self) -> None:
        if self._factor is not None:
            self._factor.close()
            self._factor = None

    def solve(
        self,
        columns: torch.Tensor,
        jacobian_values: torch.Tensor,
        hessians: torch.Tensor,
        gradient: torch.Tensor,
        fem_system,
        rigid_mass: torch.Tensor,
        geometry: torch.Tensor | None = None,
        *,
        substep: int = 0,
        patch_data: ContactPatchSolveData | None = None,
        report_health: bool = False,
    ) -> torch.Tensor:
        """Return the Newton direction. Sparse factors and contact algebra use double precision."""
        n_constraints, n_slots = columns.shape
        n_axes = hessians.shape[-1]
        n_dofs = gradient.numel()
        device = gradient.device
        hessians = hessians.to(dtype=torch.float64)
        gradient = gradient.to(dtype=torch.float64)
        rigid_mass = rigid_mass.to(dtype=torch.float64)

        if n_constraints == 0 and self._method != "contact_patch_pcg":
            n_fem_dofs = n_dofs - rigid_mass.shape[0]
            return torch.cat(
                (
                    fem_system.solve(-gradient[:n_fem_dofs]) if n_fem_dofs else gradient[:n_fem_dofs],
                    torch.linalg.solve(rigid_mass, -gradient[n_fem_dofs:]),
                )
            )

        groups = torch.arange(n_constraints, device=device)
        axes = torch.arange(n_axes, device=device)
        row_indices = groups[:, None] * n_axes + axes
        jacobian_values = jacobian_values.to(dtype=torch.float64)
        active = (columns[:, :, None] >= 0) & (jacobian_values.abs() > 0.0)
        jacobian = torch.sparse_coo_tensor(
            torch.stack(
                (
                    row_indices[:, None, :].expand(-1, n_slots, -1)[active],
                    columns[:, :, None].expand(-1, -1, n_axes)[active],
                )
            ),
            jacobian_values[active],
            (n_constraints * n_axes, n_dofs),
        ).coalesce()

        if self._full_hessian or self._method != "contact_schur":
            q = row_indices[:, :, None].expand(-1, -1, n_axes)
            p = row_indices[:, None, :].expand(-1, n_axes, -1)
            active = hessians.abs() > 0.0
            contact_hessian = torch.sparse_coo_tensor(
                torch.stack((q[active], p[active])), hessians[active], (n_constraints * n_axes,) * 2
            ).coalesce()
            if fem_system is None:
                fem = torch.sparse_coo_tensor(
                    torch.empty((2, 0), dtype=torch.long, device=device),
                    gradient[:0],
                    (0, 0),
                ).coalesce()
            else:
                fem = fem_system.lower_csr().to(dtype=torch.float64).to_sparse_coo().coalesce()
            if self._method in ("enriched_pcg", "contact_patch_pcg"):
                positions = fem.indices()
                below = positions[0] > positions[1]
                fem_full = torch.sparse_coo_tensor(
                    torch.cat((positions, positions.flip(0)[:, below]), dim=1),
                    torch.cat((fem.values(), fem.values()[below])),
                    fem.shape,
                ).coalesce()
                if self._method == "contact_patch_pcg":
                    assert patch_data is not None
                    patch_solver = ContactPatchSAPLinearSolver(
                        jacobian, contact_hessian, fem_full, rigid_mass, *patch_data, rank_rtol=self._rank_rtol,
                    )
                    direction = patch_solver.solve(
                        -gradient, self._max_iterations, self._rtol, report_health=report_health,
                    )
                    if patch_solver.health is not None:
                        health = patch_solver.health
                        if self.patch_health is not None and self.patch_health.budget_exhausted:
                            health = health._replace(budget_exhausted=True)
                        self.patch_health = health
                    return direction

                assert geometry is not None
                enriched = EnrichedSAPLinearSolver(
                    jacobian, contact_hessian, fem_full, rigid_mass, fem_system,
                    geometry.to(dtype=torch.float64), self._rank_rtol,
                )
                return enriched.solve(-gradient, self._max_iterations, self._rtol)

            GJ = torch.sparse.mm(contact_hessian, jacobian).coalesce()
            update = torch.sparse.mm(jacobian.transpose(0, 1).coalesce(), GJ).coalesce()

            rigid = rigid_mass.tril().to_sparse_coo().coalesce()
            coords = update.indices()
            lower = coords[0] >= coords[1]
            lower_matrix = torch.sparse_coo_tensor(
                torch.cat((fem.indices(), rigid.indices() + fem.shape[0], coords[:, lower]), dim=1),
                torch.cat((fem.values(), rigid.values(), update.values()[lower])),
                (n_dofs,) * 2,
            ).coalesce().to_sparse_csr()

            if not self._full_hessian:
                lower = sp.csr_matrix(
                    (
                        tensor_to_array(lower_matrix.values()),
                        tensor_to_array(lower_matrix.col_indices()),
                        tensor_to_array(lower_matrix.crow_indices()),
                    ),
                    shape=lower_matrix.shape,
                )
                symmetric = lower + sp.tril(lower, k=-1).T
                solution = spla.spsolve(symmetric.tocsc(), tensor_to_array(-gradient))
                return torch.from_numpy(solution).to(device=device)
            if self._factor is None:
                self._factor = CudssDeviceSpdFactor.from_torch(lower_matrix)
            elif not self._factor.refactor_torch_if_pattern_matches(lower_matrix):
                self.close()
                self._factor = CudssDeviceSpdFactor.from_torch(lower_matrix)
            return self._factor.solve_gpu(-gradient)

        # Eliminate the unconstrained velocities first. Using I + G J A^-1 J^T allows G to have zero rows.
        dense_jacobian = jacobian.to_dense()
        settings = self._settings
        n_fem_dofs = n_dofs - rigid_mass.shape[0]
        if (
            settings is not None
            and settings.compliance_cache_substeps > 0
            and n_fem_dofs * n_fem_dofs * gradient.element_size() <= settings.compliance_cache_max_bytes
            and (
                self._compliance is None
                or not 0 <= substep - self._compliance_step < settings.compliance_cache_substeps
            )
        ):
            identity = torch.eye(n_fem_dofs, dtype=gradient.dtype, device=device)
            self._compliance = fem_system.solve(identity)
            self._compliance_step = substep
        displacement = self._solve_contact_space(
            -gradient, dense_jacobian, hessians, fem_system, rigid_mass, self._compliance
        )
        if settings is not None and (self._compliance is not None or settings.regularization > 0.0):
            fem = fem_system.lower_csr().to(dtype=gradient.dtype).to_sparse_coo().coalesce()
            indices = fem.indices()
            below = indices[0] > indices[1]
            symmetric = torch.sparse_coo_tensor(
                torch.cat((indices, indices.flip(0)[:, below]), dim=1),
                torch.cat((fem.values(), fem.values()[below])),
                fem.shape,
            ).coalesce()
            tolerance = settings.residual_atol + settings.residual_rtol * torch.linalg.vector_norm(gradient)
            for i in range(settings.refinement_steps + 1):
                Jx = (dense_jacobian @ displacement).reshape(n_constraints, n_axes, 1)
                GJx = (hessians @ Jx).reshape(n_constraints * n_axes)
                Ax_fem = torch.sparse.mm(symmetric, displacement[:n_fem_dofs, None])[:, 0]
                Ax_rigid = rigid_mass @ displacement[n_fem_dofs:]
                residual = -gradient - torch.cat((Ax_fem, Ax_rigid)) - dense_jacobian.T @ GJx
                if torch.linalg.vector_norm(residual) <= tolerance:
                    break
                if i == settings.refinement_steps and self._compliance is not None:
                    displacement = self._solve_contact_space(-gradient, dense_jacobian, hessians, fem_system, rigid_mass)
                    break
                if i < settings.refinement_steps:
                    displacement = displacement + self._solve_contact_space(
                        residual, dense_jacobian, hessians, fem_system, rigid_mass, self._compliance
                    )
        return displacement

    def _solve_contact_space(
        self,
        rhs: torch.Tensor,
        jacobian: torch.Tensor,
        hessians: torch.Tensor,
        fem_system,
        rigid_mass: torch.Tensor,
        fem_compliance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        combined = torch.cat((rhs[:, None], jacobian.T), dim=1)
        n_fem_dofs = rhs.size(0) - rigid_mass.shape[0]
        fem_rhs = combined[:n_fem_dofs]
        fem = fem_system.solve(fem_rhs) if fem_compliance is None else fem_compliance @ fem_rhs
        response = torch.cat((fem, torch.linalg.solve(rigid_mass, combined[n_fem_dofs:])), dim=0)
        free_velocity, compliance = response[:, 0], response[:, 1:]
        n_constraints, n_axes, _ = hessians.shape
        J_response = (jacobian @ response).view(n_constraints, n_axes, -1)
        correction = (hessians @ J_response).view(n_constraints * n_axes, -1)
        schur = correction[:, 1:].contiguous()
        diag_shift = 1.0
        if self._settings is not None and self._settings.regularization > 0.0:
            diag_shift = diag_shift + self._settings.regularization * (1.0 + schur.diagonal().abs().amax())
        diagonal = schur.diagonal()
        diagonal.add_(diag_shift)
        return free_velocity - compliance @ torch.linalg.solve(schur, correction[:, 0])
