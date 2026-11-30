"""Material-motion and contact-response enrichment for SAP Newton steps."""

import torch


def weighted_rigid_modes(
    positions: torch.Tensor, weights: torch.Tensor, masses: torch.Tensor, n_rigid_dofs: int
) -> torch.Tensor:
    """Build rigid translations and rotations weighted by FEM material partitions."""
    n_partitions, n_vertices = weights.shape
    weights = weights.to(dtype=positions.dtype)
    masses = masses.to(dtype=positions.dtype)
    weighted_mass = weights * masses
    centers = (weighted_mass @ positions) / weighted_mass.sum(dim=1, keepdim=True)
    offsets = positions[None] - centers[:, None]
    axes = torch.eye(3, device=positions.device, dtype=positions.dtype)
    axes = axes.expand(n_partitions, n_vertices, 3, 3)
    rotations = torch.linalg.cross(axes, offsets[:, :, None, :].expand_as(axes), dim=-1)
    modes = weights[:, :, None, None] * torch.cat((axes, rotations), dim=2)
    fem_modes = modes.permute(1, 3, 0, 2).reshape(3 * n_vertices, 6 * n_partitions)
    return torch.nn.functional.pad(fem_modes, (0, 0, 0, n_rigid_dofs))


class EnrichedSAPLinearSolver:
    """Apply balanced coarse and unconstrained corrections to conjugate gradients."""

    def __init__(
        self,
        jacobian: torch.Tensor,
        contact_hessian: torch.Tensor,
        fem_tangent: torch.Tensor,
        rigid_mass: torch.Tensor,
        fem_factor,
        geometry: torch.Tensor,
        rank_rtol: float,
    ) -> None:
        self.jacobian = jacobian
        self.jacobian_t = jacobian.transpose(0, 1).coalesce()
        self.contact_hessian = contact_hessian
        self.fem_tangent = fem_tangent
        self.rigid_mass = rigid_mass
        self.rigid_factor = torch.linalg.cholesky(rigid_mass)
        self.fem_factor = fem_factor
        self.n_fem = fem_tangent.shape[0]

        # The unconstrained response of the geometry modes brings the motion of the contacting rigid links into
        # the coarse space, along with FEM components that a rigid motion of one material region excites.
        responses = self._solve_free(self._contact_product(geometry))
        U, singular, _ = torch.linalg.svd(torch.cat((geometry, responses), dim=1), full_matrices=False)
        self.basis = U[:, singular > rank_rtol * singular[0]]
        self.product_basis = self._product(self.basis)
        coarse = self.basis.T @ self.product_basis
        self.coarse_factor = torch.linalg.cholesky((coarse + coarse.T) * 0.5)

    def _solve_free(self, rhs: torch.Tensor) -> torch.Tensor:
        if self.n_fem:
            fem = self.fem_factor.solve(rhs[:self.n_fem])
        else:
            fem = rhs[:self.n_fem]
        rigid = torch.cholesky_solve(rhs[self.n_fem:], self.rigid_factor)
        return torch.cat((fem, rigid))

    def _contact_product(self, value: torch.Tensor) -> torch.Tensor:
        Jx = torch.sparse.mm(self.jacobian, value)
        return torch.sparse.mm(self.jacobian_t, torch.sparse.mm(self.contact_hessian, Jx))

    def _product(self, value: torch.Tensor) -> torch.Tensor:
        free = torch.cat(
            (torch.sparse.mm(self.fem_tangent, value[:self.n_fem]), self.rigid_mass @ value[self.n_fem:])
        )
        return free + self._contact_product(value)

    def _precondition(self, residual: torch.Tensor) -> torch.Tensor:
        coarse = torch.cholesky_solve(self.basis.T @ residual, self.coarse_factor)
        local = self._solve_free(residual - self.product_basis @ coarse)
        return local + self.basis @ (
            coarse - torch.cholesky_solve(self.product_basis.T @ local, self.coarse_factor)
        )

    def solve(self, rhs: torch.Tensor, max_iterations: int, rtol: float) -> torch.Tensor:
        """Solve the original linearized Newton equations."""
        residual = rhs[:, None]
        solution = torch.zeros_like(residual)
        tolerance = torch.linalg.vector_norm(residual) * rtol
        direction = preconditioned = self._precondition(residual)
        rho = (residual * preconditioned).sum()
        for _ in range(max_iterations):
            product = self._product(direction)
            scale = rho / (direction * product).sum()
            solution = solution + scale * direction
            residual = residual - scale * product
            if torch.linalg.vector_norm(residual) <= tolerance:
                break
            preconditioned = self._precondition(residual)
            next_rho = (residual * preconditioned).sum()
            direction = preconditioned + next_rho / rho * direction
            rho = next_rho
        return solution[:, 0]
