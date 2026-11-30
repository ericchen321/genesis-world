"""Checked-in immutable heterogeneous Clawhauser asset package."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .io import load_json, load_npz
from .medit import MeditMesh, parse_medit_v1


VERTEX_COUNT = 1840
TET_COUNT = 6850
CANONICAL_FILE_COUNT = 16


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _regular_under(root: Path, relative: str) -> Path:
    path = root / relative
    if root not in path.parents and path != root:
        raise ValueError(f"Clawhauser path escapes asset root: {relative}")
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"required regular Clawhauser asset is absent: {path}")
    return path


@dataclass(frozen=True)
class ClawhauserAssetV1:
    root: Path
    mesh_path: Path
    params_path: Path
    source_manifest: Path
    mesh: MeditMesh
    material_arrays: dict[str, np.ndarray]
    source_manifest_sha256: str
    scale_identity: dict[str, Any]

    @classmethod
    def load(cls, root: Path) -> "ClawhauserAssetV1":
        source_manifest = root / "source-manifest.json"
        _, mesh, arrays = validate_clawhauser_asset(root)
        scale = load_json(_regular_under(root, "metric_mesh_scaling.json"))
        return cls(
            root=root,
            mesh_path=root / "final_mesh.mesh",
            params_path=root / "heterogeneous_params.npz",
            source_manifest=source_manifest,
            mesh=mesh,
            material_arrays=arrays,
            source_manifest_sha256=sha256(source_manifest),
            scale_identity={
                "schema_version": scale.get("schema_version"),
                "scale_factor": scale.get("scale_factor"),
                "target_max_dimension_m": scale.get("target_max_dimension_m"),
            },
        )


def validate_clawhauser_asset(root: Path) -> tuple[dict[str, Any], MeditMesh, dict[str, np.ndarray]]:
    """Validate hashes, material records and topology of the supplied Clawhauser asset."""
    source_manifest = root / "source-manifest.json"
    if not source_manifest.is_file() or source_manifest.is_symlink():
        raise ValueError("checked-in Clawhauser source manifest is absent")
    manifest = load_json(source_manifest)
    if manifest.get("schema_version") != "hag4r-clawhauser-source-manifest-v1":
        raise ValueError("unsupported Clawhauser source manifest schema")
    if manifest.get("vertex_count") != VERTEX_COUNT or manifest.get("tetrahedron_count") != TET_COUNT:
        raise ValueError("Clawhauser source manifest topology facts differ")
    files = manifest.get("canonical_files")
    if not isinstance(files, list) or len(files) != CANONICAL_FILE_COUNT:
        raise ValueError("Clawhauser source manifest must declare exactly sixteen canonical files")
    paths: set[str] = set()
    for record in files:
        if not isinstance(record, dict):
            raise ValueError("malformed Clawhauser canonical file record")
        relative = record.get("path")
        expected_hash = record.get("sha256")
        expected_size = record.get("size_bytes")
        if not isinstance(relative, str) or not isinstance(expected_hash, str) or not isinstance(expected_size, int) or relative in paths:
            raise ValueError("malformed Clawhauser canonical file record")
        paths.add(relative)
        path = _regular_under(root, relative)
        if path.stat().st_size != expected_size or sha256(path) != expected_hash:
            raise ValueError(f"checked-in Clawhauser asset hash/size mismatch: {relative}")
    required = {"final_mesh.mesh", "heterogeneous_params.npz", "inferred_params.json", "volume_topology.json", "metric_mesh_scaling.json", "final_export_manifest.json"}
    if not required.issubset(paths):
        raise ValueError("Clawhauser source manifest misses required physics/material/scale artifacts")
    mesh = parse_medit_v1(_regular_under(root, "final_mesh.mesh"))
    if mesh.vertices.shape != (VERTEX_COUNT, 3) or mesh.tetrahedra.shape != (TET_COUNT, 4):
        raise ValueError("Clawhauser mesh topology differs from 1840-vertex/6850-tetrahedron contract")
    arrays = load_npz(
        _regular_under(root, "heterogeneous_params.npz"),
        {
            "part_E_nu": ("float64", (3, 2)),
            "part_colors": ("float64", (3, 3)),
            "part_density": ("float64", (3,)),
            "part_indices": ("int64", (3,)),
            "part_volume_fill_mode_codes": ("int64", (3,)),
            "tet_E_nu": ("float64", (TET_COUNT, 2)),
            "tet_density": ("float64", (TET_COUNT,)),
            "tet_part_labels": ("int64", (TET_COUNT,)),
        },
    )
    labels = np.unique(arrays["tet_part_labels"])
    if not np.array_equal(labels, np.asarray([0, 1, 2], dtype=np.int64)):
        raise ValueError("Clawhauser material labels are not heterogeneous")
    topology = load_json(_regular_under(root, "volume_topology.json"))
    if topology.get("schema_version") != "hag4r-volume-topology-v2" or topology.get("tet_count") != TET_COUNT:
        raise ValueError("Clawhauser topology identity differs")
    scale = load_json(_regular_under(root, "metric_mesh_scaling.json"))
    if scale.get("schema_version") != "hag4r-metric-max-dimension-scaling-v1" or scale.get("target_max_dimension_m") != 0.22:
        raise ValueError("Clawhauser metric scale identity differs")
    return manifest, mesh, arrays
