"""Sparse velocity tangent of the implicit FEM solver."""

import os

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import splu

import genesis as gs
from genesis.utils.cudss_sparse import CudssDeviceSpdFactor, is_cudss_available
from genesis.utils.misc import tensor_to_array


class FEMVelocitySystem:
    """Factor and lower-triangular velocity tangent of one environment."""

    def __init__(
        self,
        row_ptr: np.ndarray,
        col_idx: np.ndarray,
        rows_device: torch.Tensor,
        cols_device: torch.Tensor,
        values: torch.Tensor,
        backend: str,
    ):
        self._backend = backend
        self._row_ptr = row_ptr
        self._col_idx = col_idx
        self._shape = (len(row_ptr) - 1,) * 2
        self._values = values
        self._rows_device = rows_device
        self._cols_device = cols_device
        self._factor = None

    def lower_csr(self) -> torch.Tensor:
        """Return the lower triangle of the current velocity tangent on the simulation device."""
        return torch.sparse_csr_tensor(self._rows_device, self._cols_device, self._values, size=self._shape)

    def refactor(self) -> None:
        """Factor the current tangent, using FP64 for the external solver."""
        if self._backend == "cudss":
            lower = self.lower_csr()
            if self._factor is None:
                self._factor = CudssDeviceSpdFactor.from_torch(lower)
            else:
                self._factor.refactor_torch_if_pattern_matches(lower, check_pattern=False)
        else:
            lower = sp.csr_matrix(
                (tensor_to_array(self._values, dtype=np.float64), self._col_idx, self._row_ptr),
                shape=self._shape,
            )
            self._factor = splu((lower + lower.T - sp.diags(lower.diagonal())).tocsc())

    def solve(self, rhs: torch.Tensor) -> torch.Tensor:
        """Apply the current factor to a vector or columns with three entries per FEM vertex."""
        assert self._factor is not None
        if self._backend == "cudss":
            result = self._factor.solve_gpu(rhs.to(dtype=torch.float64))
        else:
            result = torch.from_numpy(self._factor.solve(tensor_to_array(rhs, dtype=np.float64)))
        return result.to(device=rhs.device, dtype=rhs.dtype)

    def close(self) -> None:
        """Release the factor when its scene is destroyed."""
        if isinstance(self._factor, CudssDeviceSpdFactor):
            self._factor.close()
        self._factor = None


class FEMSparseMatrices:
    """Fixed sparse topology and reusable numerical factors of the environments."""

    def __init__(self, elements_idx, el2v, n_vertices: int, n_envs: int):
        backend = os.environ.get("GENESIS_FEM_SPARSE_DIRECT_BACKEND")
        if backend is None:
            backend = "cudss" if is_cudss_available() else "scipy"
        if backend not in ("scipy", "cudss"):
            gs.raise_exception("GENESIS_FEM_SPARSE_DIRECT_BACKEND must be 'scipy' or 'cudss'.")
        if backend == "cudss" and gs.backend != gs.cuda:
            gs.raise_exception("FEM sparse direct cuDSS requires the CUDA backend.")
        gs.logger.info(f"FEM sparse direct backend: {backend}.")

        n_dofs = 3 * n_vertices
        element_dofs = (3 * el2v[..., None] + np.arange(3)).reshape((len(el2v), 12))
        local_rows, local_cols = np.tril_indices(12)
        el_rows, el_cols = element_dofs[:, local_rows], element_dofs[:, local_cols]
        # Each local lower-triangular entry contributes once, whichever way its global indices are ordered.
        el_keys = n_dofs * np.maximum(el_rows, el_cols) + np.minimum(el_rows, el_cols)
        diagonal = np.arange(n_dofs)
        keys = np.concatenate((el_keys.reshape(-1), (n_dofs + 1) * diagonal))
        entries_idx = np.argsort(keys, kind="stable")
        lower_keys, starts = np.unique(keys[entries_idx], return_index=True)
        row_idx, col_idx = np.divmod(lower_keys, n_dofs)
        row_ptr = np.searchsorted(row_idx, np.arange(n_dofs + 1)).astype(np.int32)
        col_idx = col_idx.astype(np.int32, copy=False)

        self.elements_idx = torch.as_tensor(elements_idx, dtype=gs.tc_int, device=gs.device)
        self.entries_idx = torch.as_tensor(entries_idx, dtype=gs.tc_int, device=gs.device)
        self.entries_start = torch.as_tensor(
            np.append(starts, len(entries_idx)), dtype=gs.tc_int, device=gs.device
        )
        self.contributions = torch.empty((n_envs, len(keys)), dtype=gs.tc_float, device=gs.device)
        self.lower_values = torch.empty((n_envs, len(lower_keys)), dtype=gs.tc_float, device=gs.device)
        rows_device = torch.as_tensor(row_ptr, device=gs.device)
        cols_device = torch.as_tensor(col_idx, device=gs.device)
        self.systems = tuple(
            FEMVelocitySystem(row_ptr, col_idx, rows_device, cols_device, values, backend)
            for values in self.lower_values
        )
