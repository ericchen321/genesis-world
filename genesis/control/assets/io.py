"""Strict, simulator-neutral readers for immutable asset inputs."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np


def load_json(path: Path) -> Any:
    """Load JSON while rejecting non-finite numeric constants."""

    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant {value!r}")

    value = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)

    def reject_nonfinite(item: Any) -> None:
        if isinstance(item, float) and not np.isfinite(item):
            raise ValueError("non-finite JSON number")
        if isinstance(item, dict):
            for child in item.values():
                reject_nonfinite(child)
        elif isinstance(item, list):
            for child in item:
                reject_nonfinite(child)

    reject_nonfinite(value)
    return value


def readonly_array(value: Any, *, dtype: np.dtype[Any] | str | None = None, ndim: int | None = None, shape: tuple[int, ...] | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=dtype)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"array must have {ndim} dimensions")
    if shape is not None and array.shape != shape:
        raise ValueError(f"array shape {array.shape} does not match {shape}")
    if array.dtype.hasobject or array.dtype.fields is not None:
        raise ValueError("object and structured arrays are not supported")
    if array.dtype.kind in "fc" and not np.isfinite(array).all():
        raise ValueError("array must contain only finite values")
    result = np.ascontiguousarray(array)
    result.setflags(write=False)
    return result


def load_npz(path: Path, expected: dict[str, tuple[np.dtype[Any] | str, tuple[int, ...]]]) -> dict[str, np.ndarray]:
    """Read exactly the declared NPZ fields with pickle disabled."""

    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(expected):
            raise ValueError(f"NPZ keys must be exactly {sorted(expected)}")
        result = {}
        for name, (dtype, shape) in expected.items():
            value = archive[name]
            if value.dtype != np.dtype(dtype) or value.shape != shape:
                raise ValueError(f"NPZ field {name!r} has unexpected dtype or shape")
            result[name] = readonly_array(value)
    return result


def contained_child_path(root: Path, relative_path: str) -> Path:
    """Resolve a direct input path without allowing traversal or symlink components."""

    if not relative_path or "\\" in relative_path:
        raise ValueError("relative path must use POSIX components")
    relative = PurePosixPath(relative_path)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise ValueError("relative path escapes its root")
    root = root.resolve(strict=True)
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("symlink component is not allowed")
    resolved = current.resolve(strict=True)
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise ValueError("path escapes its root") from error
    if not resolved.is_file():
        raise ValueError("contained path must be a regular file")
    return resolved
