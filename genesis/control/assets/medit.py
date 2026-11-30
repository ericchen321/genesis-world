"""Small, deliberately strict reader for Medit v1/v2 tetrahedral meshes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MeditMesh:
    vertices: np.ndarray
    vertex_references: np.ndarray
    tetrahedra: np.ndarray
    mesh_version: int
    tetrahedron_references: np.ndarray


def _content_tokens(path: Path) -> list[str]:
    values: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if line:
            values.extend(line.split())
    return values


def _int(token: str, label: str) -> int:
    if token.strip() != str(int(token)):
        raise ValueError(f"{label} must be an exact integer")
    return int(token)


def _parse_medit(path: Path, required_version: int) -> MeditMesh:
    tokens = _content_tokens(path)
    cursor = 0

    def take(expected: str | None = None) -> str:
        nonlocal cursor
        if cursor >= len(tokens):
            raise ValueError("unexpected end of Medit mesh")
        token = tokens[cursor]
        cursor += 1
        if expected is not None and token != expected:
            raise ValueError(f"expected {expected!r}, got {token!r}")
        return token

    take("MeshVersionFormatted")
    mesh_version = _int(take(), "mesh version")
    if mesh_version != required_version:
        raise ValueError(f"only MeshVersionFormatted {required_version} is supported")
    take("Dimension")
    if _int(take(), "dimension") != 3:
        raise ValueError("only Dimension 3 is supported")
    take("Vertices")
    vertex_count = _int(take(), "vertex count")
    if vertex_count <= 0:
        raise ValueError("vertex count must be positive")
    vertices = np.empty((vertex_count, 3), dtype=np.float64)
    references = np.empty(vertex_count, dtype=np.int64)
    for index in range(vertex_count):
        try:
            vertices[index] = [float(take()), float(take()), float(take())]
        except ValueError as error:
            raise ValueError("vertex coordinates must be finite floats") from error
        references[index] = _int(take(), "vertex reference")
    if not np.isfinite(vertices).all():
        raise ValueError("vertex coordinates must be finite")
    take("Tetrahedra")
    tet_count = _int(take(), "tetrahedron count")
    if tet_count <= 0:
        raise ValueError("tetrahedron count must be positive")
    tetrahedra = np.empty((tet_count, 4), dtype=np.int64)
    tetrahedron_references = np.empty(tet_count, dtype=np.int64)
    for index in range(tet_count):
        tet = [_int(take(), "tetrahedron index") - 1 for _ in range(4)]
        tetrahedron_references[index] = _int(take(), "tetrahedron reference")
        if min(tet) < 0 or max(tet) >= vertex_count:
            raise ValueError("tetrahedron index is out of range")
        if len(set(tet)) != 4:
            raise ValueError("tetrahedron may not repeat a vertex")
        tetrahedra[index] = tet
    if cursor < len(tokens) and tokens[cursor] == "End":
        cursor += 1
    if cursor != len(tokens):
        raise ValueError("unsupported or trailing Medit topology payload")
    vertices.setflags(write=False)
    references.setflags(write=False)
    tetrahedra.setflags(write=False)
    tetrahedron_references.setflags(write=False)
    return MeditMesh(
        vertices=vertices,
        vertex_references=references,
        tetrahedra=tetrahedra,
        mesh_version=mesh_version,
        tetrahedron_references=tetrahedron_references,
    )


def parse_medit_v1(path: Path) -> MeditMesh:
    """Parse a strict Medit v1 tetrahedral mesh."""

    return _parse_medit(path, 1)


def parse_medit_v2(path: Path) -> MeditMesh:
    """Parse a strict Medit v2 tetrahedral mesh."""

    return _parse_medit(path, 2)


def reconstruct_boundary_faces(tetrahedra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted boundary faces and their owning tet indices."""

    owners: dict[tuple[int, int, int], list[int]] = {}
    for tet_index, tet in enumerate(np.asarray(tetrahedra, dtype=np.int64)):
        for face in ((tet[0], tet[1], tet[2]), (tet[0], tet[1], tet[3]), (tet[0], tet[2], tet[3]), (tet[1], tet[2], tet[3])):
            owners.setdefault(tuple(sorted(map(int, face))), []).append(tet_index)
    if any(len(face_owners) not in {1, 2} for face_owners in owners.values()):
        raise ValueError("tetrahedral face incidence must be one or two")
    boundary = [(face, face_owners[0]) for face, face_owners in owners.items() if len(face_owners) == 1]
    boundary.sort(key=lambda item: item[0])
    faces = np.asarray([item[0] for item in boundary], dtype=np.int64)
    tet_indices = np.asarray([item[1] for item in boundary], dtype=np.int64)
    faces.setflags(write=False)
    tet_indices.setflags(write=False)
    return faces, tet_indices


def require_positive_tet_orientation(vertices: np.ndarray, tetrahedra: np.ndarray, *, minimum: float = 0.0) -> np.ndarray:
    determinants = np.linalg.det(vertices[tetrahedra[:, 1:]] - vertices[tetrahedra[:, :1]])
    if not np.all(determinants > minimum):
        raise ValueError("tetrahedron orientation/determinant contract failed")
    return determinants


def connected_components(nodes: np.ndarray, edges: list[tuple[int, int]]) -> int:
    node_set = set(map(int, nodes))
    if not node_set:
        return 0
    adjacency = {node: set() for node in node_set}
    for first, second in edges:
        if first in adjacency and second in adjacency:
            adjacency[first].add(second)
            adjacency[second].add(first)
    count = 0
    unseen = set(node_set)
    while unseen:
        count += 1
        stack = [unseen.pop()]
        while stack:
            node = stack.pop()
            for neighbor in adjacency[node]:
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
    return count
