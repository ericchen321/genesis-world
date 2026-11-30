"""Fixed, object-neutral loaders for checked-in deformable assets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .clawhauser import ClawhauserAssetV1
from .io import readonly_array
from .medit import MeditMesh, parse_medit_v1


@dataclass(frozen=True)
class DeformableObjectAsset:
    name: str
    root: Path
    mesh_path: Path
    params_path: Path
    mesh: MeditMesh
    material_arrays: Mapping[str, np.ndarray]
    visual_mesh: object
    physics_vertex_indices: np.ndarray


def _load_material_arrays(params_path: Path, tetrahedron_count: int) -> dict[str, np.ndarray]:
    with np.load(params_path, allow_pickle=False) as archive:
        arrays = {name: readonly_array(archive[name]) for name in archive.files}
    required_shapes = {
        "tet_E_nu": (tetrahedron_count, 2),
        "tet_density": (tetrahedron_count,),
        "tet_part_labels": (tetrahedron_count,),
    }
    for name, shape in required_shapes.items():
        if arrays[name].shape != shape:
            raise ValueError(f"material array {name!r} has unexpected shape {arrays[name].shape}")
    if "part_indices" not in arrays:
        arrays["part_indices"] = readonly_array(np.unique(arrays["tet_part_labels"]))
    return arrays


def _freeze_material_arrays(values: Mapping[str, np.ndarray]) -> Mapping[str, np.ndarray]:
    frozen = {name: readonly_array(value) for name, value in values.items()}
    return MappingProxyType(frozen)


def _load_visual_binding(root: Path, mesh: MeditMesh) -> tuple[object, np.ndarray]:
    import trimesh

    visual_mesh = trimesh.load(str(root / "appearance" / "visual_mesh.glb"), force="mesh", process=False)
    if not isinstance(visual_mesh, trimesh.Trimesh):
        raise ValueError("deformable visual mesh did not load as one Trimesh")
    vertices = np.asarray(visual_mesh.vertices)
    faces = np.asarray(visual_mesh.faces)
    vertex_count = vertices.shape[0]
    face_count = faces.shape[0]
    if vertices.shape != (vertex_count, 3):
        raise ValueError("deformable visual GLB vertices are malformed")
    if faces.shape != (face_count, 3) or np.any(faces < 0) or np.any(faces >= vertex_count):
        raise ValueError("deformable visual GLB faces are malformed")

    binding_path = root / "appearance" / "visual_to_physics.npz"
    with np.load(binding_path, allow_pickle=False) as arrays:
        has_uv = "visual_uv" in arrays.files
        has_rgba = "visual_rgba" in arrays.files
        if has_uv == has_rgba:
            raise ValueError("deformable visual binding must declare exactly one visual representation")
        rest_vertices = readonly_array(arrays["visual_rest_vertices_m"], shape=(vertex_count, 3))
        bound_faces = readonly_array(arrays["visual_faces"], shape=(face_count, 3))
        physics_vertex_indices = readonly_array(
            arrays["physics_vertex_indices"],
            ndim=1,
            shape=(vertex_count,),
        )
        if has_uv:
            if getattr(getattr(visual_mesh, "visual", None), "kind", None) != "texture":
                raise ValueError("deformable visual GLB is not textured")
            uv = np.asarray(getattr(getattr(visual_mesh, "visual", None), "uv", None))
            if uv.shape != (vertex_count, 2):
                raise ValueError("deformable visual GLB UVs are malformed")
            bound_uv = readonly_array(arrays["visual_uv"], shape=(vertex_count, 2))
        else:
            if getattr(getattr(visual_mesh, "visual", None), "kind", None) != "vertex":
                raise ValueError("deformable visual GLB is not vertex-colored")
            rgba = np.asarray(getattr(getattr(visual_mesh, "visual", None), "vertex_colors", None))
            if rgba.shape != (vertex_count, 4) or rgba.dtype != np.dtype("uint8"):
                raise ValueError("deformable visual GLB vertex colors are malformed")
            bound_rgba = readonly_array(arrays["visual_rgba"], shape=(vertex_count, 4))
            if bound_rgba.dtype != np.dtype("uint8"):
                raise ValueError("deformable visual binding colors must be uint8")
    if not np.issubdtype(physics_vertex_indices.dtype, np.integer):
        raise ValueError("deformable visual binding indices must be integer")
    if not np.array_equal(faces, bound_faces):
        raise ValueError("deformable visual GLB and binding faces differ")
    if not np.allclose(vertices, rest_vertices, atol=1.0e-6, rtol=0.0):
        raise ValueError("deformable visual GLB and binding rest geometry differ")
    if has_uv:
        if not np.allclose(uv, bound_uv, atol=1.0e-6, rtol=0.0):
            raise ValueError("deformable visual GLB and binding UVs differ")
    elif not np.array_equal(rgba, bound_rgba):
        raise ValueError("deformable visual GLB and binding vertex colors differ")
    vertex_count_fem = mesh.vertices.shape[0]
    if np.any(physics_vertex_indices < 0) or np.any(physics_vertex_indices >= vertex_count_fem):
        raise ValueError("deformable visual binding indices are out of FEM range")
    return visual_mesh, physics_vertex_indices


def load_deformable_object_asset(name: str, assets_dir: Path) -> DeformableObjectAsset:
    """Load a deformable mesh, material parameters and a textured surface from the task assets."""
    root = assets_dir / "objects" / name
    if name == "clawhauser":
        clawhauser = ClawhauserAssetV1.load(root)
        root = clawhauser.root
        mesh_path = clawhauser.mesh_path
        params_path = clawhauser.params_path
        mesh = clawhauser.mesh
        material_arrays = clawhauser.material_arrays
    else:
        mesh_path = root / "final_mesh.mesh"
        params_path = root / "heterogeneous_params.npz"
        mesh = parse_medit_v1(mesh_path)
        material_arrays = _load_material_arrays(params_path, mesh.tetrahedra.shape[0])

    visual_mesh, physics_vertex_indices = _load_visual_binding(root, mesh)
    return DeformableObjectAsset(
        name=name,
        root=root,
        mesh_path=mesh_path,
        params_path=params_path,
        mesh=mesh,
        material_arrays=_freeze_material_arrays(material_arrays),
        visual_mesh=visual_mesh,
        physics_vertex_indices=physics_vertex_indices,
    )
