"""Balanced native-contact preconditioning of an assembled SAP Newton step."""

from typing import NamedTuple

import torch


class ContactPatchSolveData(NamedTuple):
    fem_diagonal_inverse: torch.Tensor
    patch_contacts: torch.Tensor
    contact_points: torch.Tensor
    tetrahedra: torch.Tensor
    vertices_entities: torch.Tensor
    rigid_link_twists: torch.Tensor | None


class ContactPatchHealth(NamedTuple):
    residual_squared: float
    rtz: float
    converged: bool
    budget_exhausted: bool


class SchwarzBlock(NamedTuple):
    fem_dofs: torch.Tensor
    fem_weights: torch.Tensor
    rigid_basis: torch.Tensor
    factor: torch.Tensor


def _orthonormal_range(basis: torch.Tensor, rank_rtol: float) -> torch.Tensor:
    """Return an orthonormal basis of the resolved column space."""
    if basis.shape[1] == 0:
        return basis
    vectors, values, _ = torch.linalg.svd(basis, full_matrices=False)
    return vectors[:, values > rank_rtol * values[0]]


def _rigid_modes(offsets: torch.Tensor) -> torch.Tensor:
    """Return translational and rotational velocities at the points of a patch."""
    axes = torch.eye(3, device=offsets.device, dtype=offsets.dtype).expand(len(offsets), 3, 3)
    rotations = torch.linalg.cross(axes, offsets[:, None, :].expand_as(axes), dim=-1)
    return torch.cat((axes, rotations.transpose(1, 2)), dim=-1)


class ContactPatchSAPLinearSolver:
    """Solve the SAP Newton equations with a balanced patch preconditioner.

    Each group of native contacts between one FEM entity and one rigid link supplies six load modes. The
    unconstrained preconditioner maps them to velocities, which span the coarse correction. The optional local
    level solves overlapping tetrahedron and link subspaces after applying the ordinary block preconditioner.
    """

    def __init__(
        self,
        jacobian: torch.Tensor,
        contact_hessian: torch.Tensor,
        fem_tangent: torch.Tensor,
        rigid_mass: torch.Tensor,
        fem_diagonal_inverse: torch.Tensor,
        patch_contacts: torch.Tensor,
        contact_points: torch.Tensor,
        tetrahedra: torch.Tensor,
        vertices_entities: torch.Tensor,
        rigid_link_twists: torch.Tensor | None,
        *,
        rank_rtol: float = 1e-10,
    ) -> None:
        self._jacobian = jacobian
        self._jacobian_t = jacobian.transpose(0, 1).coalesce()
        self._contact_hessian = contact_hessian
        dtype, device = jacobian.dtype, jacobian.device
        self._fem_tangent = fem_tangent
        self._n_fem_dofs = fem_tangent.shape[0]
        self._rigid_mass = rigid_mass
        self._rigid_factor = torch.linalg.cholesky(rigid_mass)
        self._fem_diagonal_inverse = fem_diagonal_inverse.to(dtype=dtype)
        self._blocks: list[SchwarzBlock] = []
        self.health: ContactPatchHealth | None = None

        n_rows = len(patch_contacts)
        n_axes = jacobian.shape[0] // n_rows if n_rows else 6
        active_tangents = torch.zeros(n_rows, dtype=torch.bool, device=device)
        if n_rows:
            active_tangents[contact_hessian.indices()[0] // n_axes] = True
        active = (patch_contacts[:, 0] >= 0) & active_tangents
        rows = torch.where(active)[0]
        tet_indices, links = patch_contacts[rows].unbind(dim=1)
        groups, group_indices = torch.unique(
            torch.stack((vertices_entities[tetrahedra[tet_indices, 0]], links), dim=-1),
            dim=0,
            return_inverse=True,
        )

        # A patch load lives in the first three, world-frame, components of each of its contact slots.
        patch_basis = []
        modes = torch.zeros((n_rows, n_axes, 6), device=device, dtype=dtype)
        for group in range(len(groups)):
            row = rows[group_indices == group]
            points = contact_points[row].to(dtype=dtype)
            modes[row, :3] = _rigid_modes(points - points.mean(dim=0))
            load = torch.sparse.mm(self._jacobian_t, modes.reshape(n_rows * n_axes, 6))
            patch_basis.append(_orthonormal_range(self._solve_diagonal(load), rank_rtol))
            modes[row, :3] = 0.0

        n_dofs = jacobian.shape[1]
        self._basis = (
            _orthonormal_range(torch.cat(patch_basis, dim=1), rank_rtol)
            if patch_basis
            else torch.empty((n_dofs, 0), device=device, dtype=dtype)
        )
        self._product_basis = self._product(self._basis) if self._basis.shape[1] else self._basis
        coarse = self._basis.T @ self._product_basis
        self._coarse_factor = torch.linalg.cholesky((coarse + coarse.T) * 0.5)

        if rigid_link_twists is not None and len(rows):
            pairs = torch.unique(patch_contacts[rows], dim=0)
            vertices = tetrahedra[pairs[:, 0]]
            coords = torch.arange(3, device=device)
            fem_dofs = (3 * vertices[:, :, None] + coords).reshape(len(pairs), 12)
            multiplicity = torch.bincount(fem_dofs.reshape(fem_dofs.numel()), minlength=self._n_fem_dofs)
            link_multiplicity = torch.bincount(pairs[:, 1], minlength=rigid_link_twists.shape[0])
            unique_links = torch.unique(pairs[:, 1]).tolist()
            rigid_bases = {
                link: _orthonormal_range(
                    torch.cholesky_solve(rigid_link_twists[link].to(dtype=dtype), self._rigid_factor), rank_rtol
                )
                for link in unique_links
            }
            dof_columns = torch.arange(12, device=device)
            for dofs, link in zip(fem_dofs, pairs[:, 1].tolist()):
                rigid_basis = rigid_bases[link]
                basis = torch.zeros((n_dofs, len(dofs) + rigid_basis.shape[1]), device=device, dtype=dtype)
                basis[dofs, dof_columns] = 1.0
                basis[self._n_fem_dofs :, len(dofs) :] = rigid_basis
                block = basis.T @ self._product(basis)
                factor = torch.linalg.cholesky((block + block.T) * 0.5)
                self._blocks.append(
                    SchwarzBlock(
                        dofs,
                        multiplicity[dofs].to(dtype=dtype).rsqrt()[:, None],
                        rigid_basis * link_multiplicity[link].to(dtype=dtype).rsqrt(),
                        factor,
                    )
                )

    def _product(self, vectors: torch.Tensor) -> torch.Tensor:
        n_fem = self._n_fem_dofs
        unconstrained = torch.cat(
            (torch.sparse.mm(self._fem_tangent, vectors[:n_fem]), self._rigid_mass @ vectors[n_fem:])
        )
        if self._jacobian.shape[0] == 0:
            return unconstrained
        in_contact_coordinates = torch.sparse.mm(self._jacobian, vectors)
        return unconstrained + torch.sparse.mm(
            self._jacobian_t, torch.sparse.mm(self._contact_hessian, in_contact_coordinates)
        )

    def _solve_diagonal(self, vectors: torch.Tensor) -> torch.Tensor:
        n_fem = self._n_fem_dofs
        rhs_fem = vectors[:n_fem].reshape(n_fem // 3, 3, vectors.shape[1])
        fem = (self._fem_diagonal_inverse @ rhs_fem).reshape(n_fem, vectors.shape[1])
        rigid = torch.cholesky_solve(vectors[n_fem:], self._rigid_factor)
        return torch.cat((fem, rigid))

    def _solve_local(self, residual: torch.Tensor) -> torch.Tensor:
        n_fem = self._n_fem_dofs
        initial = self._solve_diagonal(residual)
        if not self._blocks:
            return initial

        remainder = residual - self._product(initial)
        correction = torch.zeros_like(residual)
        for block in self._blocks:
            rhs = torch.cat(
                (block.fem_weights * remainder[block.fem_dofs], block.rigid_basis.T @ remainder[n_fem:])
            )
            solution = torch.cholesky_solve(rhs, block.factor)
            n_local_fem = len(block.fem_dofs)
            correction[block.fem_dofs] += block.fem_weights * solution[:n_local_fem]
            correction[n_fem:] += block.rigid_basis @ solution[n_local_fem:]
        return initial + correction - self._solve_diagonal(self._product(correction))

    def _precondition(self, residual: torch.Tensor) -> torch.Tensor:
        if self._basis.shape[1] == 0:
            return self._solve_local(residual)

        coarse = torch.cholesky_solve(self._basis.T @ residual, self._coarse_factor)
        local = self._solve_local(residual - self._product_basis @ coarse)
        return local + self._basis @ (
            coarse - torch.cholesky_solve(self._product_basis.T @ local, self._coarse_factor)
        )

    def solve(
        self, rhs: torch.Tensor, max_iterations: int, rtol: float, *, report_health: bool = False
    ) -> torch.Tensor:
        """Return the PCG solution, stopping on the true Newton residual."""
        rhs = rhs[:, None]
        solution = torch.zeros_like(rhs)
        initial_norm = torch.linalg.vector_norm(rhs)
        if initial_norm <= torch.finfo(rhs.dtype).tiny:
            if report_health:
                self.health = ContactPatchHealth(0.0, 0.0, True, False)
            return solution[:, 0]

        residual = rhs
        direction = self._precondition(residual)
        rho = (residual * direction).sum()
        converged = False
        for _ in range(max_iterations):
            product = self._product(direction)
            alpha = rho / (direction * product).sum()
            solution = solution + alpha * direction
            residual = rhs - self._product(solution)
            if torch.linalg.vector_norm(residual) <= rtol * initial_norm:
                converged = True
                break
            preconditioned = self._precondition(residual)
            next_rho = (residual * preconditioned).sum()
            direction = preconditioned + next_rho / rho * direction
            rho = next_rho
        if report_health:
            self.health = ContactPatchHealth(
                float(residual.square().sum()), float((residual * self._precondition(residual)).sum()),
                converged, not converged,
            )
        return solution[:, 0]
