from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Self
from weakref import ReferenceType, ref

import numpy as np
import torch

import trimesh

import genesis as gs
import genesis.utils.element as eu
import genesis.utils.geom as gu
import genesis.utils.heterogeneous_materials as hmu
import genesis.utils.mesh as mu
from genesis.engine.entities.rigid_entity import RigidLink
from genesis.engine.render_context import DynamicTextureMixin, MeshKey, SegmentationKeys
from genesis.options.patches import resolve_patch_parts
from genesis.options.surfaces import Surface
from genesis.repr_base import RBC
from genesis.utils.misc import broadcast_tensor, unique_rows
from genesis.utils.volumetric_mesh import load_tet_mesh

from .base_entity import Entity, EntityDescription

if TYPE_CHECKING:
    from genesis.engine.couplers import IPCCoupler
    from genesis.engine.scene import Scene
    from genesis.engine.solvers.fem_solver import FEMSolver


class FEMVisGeom(DynamicTextureMixin, RBC):
    """A visual geom of a FEM entity, the deformable counterpart of `RigidVisGeom`.

    It carries the render mesh drawn by the visualizer, decoupled from the simulation mesh, and 'sim_verts_idx',
    the map from each render-mesh vertex to the simulated vertex standing for it (vertices co-located across visual
    geoms or duplicated by texture seams share a single simulated vertex).
    """

    def __init__(self, entity, vmesh, sim_verts_idx):
        self._uid = gs.UID()
        self._entity = entity
        self._vmesh = vmesh
        self._sim_verts_idx = sim_verts_idx

    def get_trimesh(self):
        """The underlying `trimesh.Trimesh` of the render mesh."""
        return self._vmesh.trimesh

    # A visual geom is built with its entity, whose built state guards the texture accessors
    @property
    def _is_built(self) -> bool:
        return self._entity._is_built

    @property
    def solver(self) -> "FEMSolver":
        """The solver of the entity of the visual geom."""
        return self._entity.solver

    @property
    def uid(self):
        """Unique ID of the vgeom."""
        return self._uid

    @property
    def entity(self):
        """The FEM entity the vgeom belongs to."""
        return self._entity

    @property
    def seg_keys(self) -> SegmentationKeys:
        """The keys identifying the visual geom in segmentation maps."""
        entity_idx = self._entity.idx
        return SegmentationKeys(entity_idx, entity_idx, MeshKey(entity_idx, self._entity.vgeoms.index(self)))

    @property
    def vmesh(self):
        """The render mesh."""
        return self._vmesh

    @property
    def sim_verts_idx(self):
        """Map from render-mesh vertex index to the entity's simulated vertex index."""
        return self._sim_verts_idx

    @property
    def surface(self):
        """Surface object of the vgeom."""
        return self._vmesh.surface

    @property
    def uvs(self):
        """UV coordinates of the vgeom."""
        return self._vmesh.uvs

    @property
    def metadata(self):
        """Metadata of the render mesh."""
        return self._vmesh.metadata

    @property
    def n_vverts(self):
        """Number of render vertices of the vgeom."""
        return len(self._vmesh.verts)

    @property
    def n_vfaces(self):
        """Number of render faces of the vgeom."""
        return len(self._vmesh.faces)


@dataclass
class FEMVisGeomDescription:
    """Describe one visual geom of a FEM entity: its render mesh, and the simulated vertex of each render vertex."""

    vmesh: "gs.Mesh"
    sim_verts_idx: np.ndarray


@dataclass
class FEMVolumetricSurface:
    """Hold the authored boundary triangles and their tetrahedron indices."""

    triangles: np.ndarray
    triangle_tet_indices: np.ndarray
    metadata: dict[str, object]


@dataclass
class FEMEntityDescription(EntityDescription):
    """Describe one FEM entity as its resolution left it: its simulation mesh and the visual geoms drawn over it.

    The simulation mesh comes from a TetMesh asset, the tetrahedralization of the welded morph sub-meshes, or the
    welded triangles of a cloth. The resolved mesh and material coefficients are embedded in exported scenes.
    'init_positions_COM' is the point that the initial offset of each vertex is taken from (see
    'FEMEntity.set_position'), and 'fixed_verts_idx' lists the vertices the patches of the spec fix.
    """

    vgeoms: list[FEMVisGeomDescription]
    init_positions: np.ndarray
    init_positions_COM: np.ndarray
    elems: np.ndarray
    fixed_verts_idx: np.ndarray
    volumetric_surface: FEMVolumetricSurface | None = None
    heterogeneous_material: hmu.HeterogeneousMaterialData | None = None
    surface_heterogeneous_material: hmu.SurfaceHeterogeneousMaterialData | None = None
    surface_heterogeneous_backend_arrays: dict[str, np.ndarray | dict[str, object] | None] | None = None

    @classmethod
    def resolve(cls, spec: "gs.entities.FEM", surface: Surface) -> Self:
        """Build the simulation mesh and the visual geoms of an entity spec.

        'surface' is the one resolved from the spec. Each morph sub-mesh becomes a visual geom with its own surface and
        UVs. 'FEMVisGeomDescription.sim_verts_idx' maps its vertices into the shared simulation mesh. A TetMesh uses the
        authored surface triangles for its visual geom and preserves the vertex and tetrahedron indices of the asset.
        """
        morph = spec.morphs[0]
        volumetric_surface = None
        surface_verts = None
        if isinstance(morph, gs.morphs.TetMesh):
            if isinstance(spec.material, gs.materials.FEM.Cloth):
                gs.raise_exception("A TetMesh morph requires a volumetric FEM material.")
            tet_mesh = load_tet_mesh(morph.file)
            scale = np.array(morph.scale, dtype=gs.np_float)
            pos = np.array(morph.pos, dtype=gs.np_float)
            verts_scaled = tet_mesh.verts * scale
            verts = verts_scaled + pos
            elems = tet_mesh.tets
            visual_verts_idx, visual_faces = np.unique(tet_mesh.surface_triangles, return_inverse=True)
            meshes = [
                gs.Mesh.from_attrs(
                    verts_scaled[visual_verts_idx], visual_faces.reshape(tet_mesh.surface_triangles.shape),
                    surface=surface,
                )
            ]
            verts_maps = [visual_verts_idx]
            metadata = {
                **tet_mesh.metadata,
                "bbox_scaled_min": tet_mesh.bbox_min * scale + pos,
                "bbox_scaled_max": tet_mesh.bbox_max * scale + pos,
                "applied_transform": {
                    "scale": tuple(np.broadcast_to(scale, (3,))),
                    "pos": morph.pos,
                    "quat": morph.quat,
                    "offset_pos": morph.offset_pos,
                    "offset_quat": morph.offset_quat,
                },
            }
            volumetric_surface = FEMVolumetricSurface(
                tet_mesh.surface_triangles, tet_mesh.surface_triangle_tet_indices, metadata
            )
        else:
            meshes = gs.Mesh.from_morph_surface(morph, surface)
        # The visual geoms form a single level, so that the later of two selections holding a visual geom applies, and
        # a surface given as None keeps that of the entity.
        vgeoms_name = [mesh.metadata.get("name", "") for mesh in meshes]
        vgeoms_surface: list[Surface | None] = [None] * len(meshes)
        for patch in spec.patches:
            if not isinstance(patch.options, gs.options.VGeom):
                continue
            vgeoms_idx = np.flatnonzero(resolve_patch_parts(patch, vgeoms_name))
            if vgeoms_idx.size == 0:
                gs.raise_exception(
                    f"The selection {patch.selection_repr} holds no visual geom of the FEM entity {morph}."
                )
            for i_vg in vgeoms_idx:
                vgeoms_surface[i_vg] = patch.options.surface
        for mesh, vgeom_surface in zip(meshes, vgeoms_surface):
            if vgeom_surface is not None:
                mesh.set_surface(vgeom_surface)
        if volumetric_surface is None:
            surface_verts, surface_faces, verts_maps = mu.merge_submeshes(
                [mesh.verts for mesh in meshes], [mesh.faces for mesh in meshes]
            )
            if isinstance(spec.material, gs.materials.FEM.Cloth):
                # Cloth needs no tetrahedralization: the welded surface triangles are the simulation elements.
                verts = surface_verts + morph.pos
                elems = surface_faces
            else:
                # Tetgen refinement depends on the absolute coordinates of its input. File meshes are tetrahedralized
                # untranslated so the result, and its on-disk cache, are shared across all placements of the same asset;
                # primitives keep the position baked in, as the simulated rest state is sensitive to the exact refinement.
                is_mesh_morph = isinstance(morph, gs.options.morphs.Mesh)
                if not is_mesh_morph:
                    surface_verts = surface_verts + morph.pos
                surface_trimesh = trimesh.Trimesh(vertices=surface_verts, faces=surface_faces, process=False)
                verts, elems = eu.mesh_to_elements(surface_trimesh, tet_cfg=mu.generate_tetgen_config_from_morph(morph))
                if is_mesh_morph:
                    verts = verts + morph.pos
                verts, elems = eu.split_all_surface_tets(verts, elems)
        vgeoms = [
            FEMVisGeomDescription(vmesh=mesh, sim_verts_idx=verts_idx) for mesh, verts_idx in zip(meshes, verts_maps)
        ]
        verts = verts.astype(gs.np_float, copy=False)
        elems = elems.astype(gs.np_int, copy=False)
        if not len(verts) > 0:
            gs.raise_exception("Entity has zero vertices.")

        # Compose the morph pose offset (e.g. an up-axis conversion) onto the morph orientation, rotating the verts
        # about their COM (the pre-existing morph.quat convention), then translate by the body-frame offset position
        # R(morph.quat) @ offset_pos. NB: pivoting the orientation about the vertex COM differs from the rigid
        # parent-child composition when the mesh COM is not at the morph origin.
        morph_quat = np.array(morph.quat, dtype=gs.np_float)
        init_quat = gu.transform_quat_by_quat(np.array(morph.offset_quat, dtype=gs.np_float), morph_quat)
        R = gu.quat_to_R(init_quat)
        verts_COM = verts.mean(axis=0)
        offset_shift = gu.transform_by_quat(np.array(morph.offset_pos, dtype=gs.np_float), morph_quat)
        init_positions = (verts - verts_COM) @ R.T + verts_COM + offset_shift

        # The patches select vertices as the morph states them, relative to its position before its rotation. The later
        # of two patches setting one vertex applies.
        verts_pos_morph = verts - morph.pos
        verts_is_fixed = np.zeros(len(verts), dtype=np.bool_)
        for patch in spec.patches:
            if not isinstance(patch.options, gs.options.Vertex):
                continue
            # Each selector resolves among the vertices the selectors before it hold, an ordinal counting those alone
            verts_idx = np.arange(len(verts))
            for vertex_index in patch.selectors:
                if verts_idx.size == 0:
                    break
                verts_idx = verts_idx[vertex_index._resolve(verts_pos_morph[verts_idx])]
            if verts_idx.size == 0:
                gs.raise_exception(f"The selection {patch.selection_repr} holds no vertex of the FEM entity {morph}.")
            if "is_fixed" in patch.options.model_fields_set:
                verts_is_fixed[verts_idx] = patch.options.is_fixed

        material = spec.material
        heterogeneous_material = (
            hmu.load_heterogeneous_material(material.heterogeneous, len(elems))
            if isinstance(material, gs.materials.FEM.Elastic) and material.heterogeneous is not None
            else None
        )
        surface_material = surface_arrays = None
        if isinstance(material, gs.materials.FEM.Cloth) and material.heterogeneous is not None:
            if not isinstance(morph, gs.morphs.Mesh) or not morph.is_format(".obj"):
                gs.raise_exception("FEM cloth surface heterogeneity requires an OBJ Mesh morph.")
            surface_material = hmu.load_surface_heterogeneous_material(material.heterogeneous, len(elems))
            surface_arrays = cls._resolve_surface_material(morph, surface_material, surface_verts, init_positions, elems)
        return cls(
            spec,
            surface,
            vgeoms,
            init_positions,
            verts_COM + offset_shift,
            elems,
            np.flatnonzero(verts_is_fixed).astype(gs.np_int, copy=False),
            volumetric_surface=volumetric_surface,
            heterogeneous_material=heterogeneous_material,
            surface_heterogeneous_material=surface_material,
            surface_heterogeneous_backend_arrays=surface_arrays,
        )

    @staticmethod
    def _resolve_surface_material(morph, material, welded_positions, init_positions, faces):
        source_positions, source_faces = hmu.load_obj_triangle_mesh(morph.file)
        if len(source_faces) != len(faces):
            gs.raise_exception("The OBJ source, welded shell, and material sidecar must have the same triangle count.")
        if not morph.file_meshes_are_zup:
            source_positions = source_positions @ mu.Y_UP_TRANSFORM[:3, :3]
        source_positions *= morph.scale

        # Trimesh may split seams or material groups before Genesis welds them. Match each IPC triangle
        # to its authored OBJ row by welded position, independently of vertex order and triangle winding.
        positions = np.concatenate((source_positions, welded_positions))
        quantized_positions = np.round(positions / mu.VERT_WELD_QUANTIZE_FACTOR).astype(np.int64)
        _, vertex_ids = np.unique(quantized_positions, axis=0, return_inverse=True)
        source_triangles = np.sort(vertex_ids[source_faces], axis=1)
        backend_triangles = np.sort(vertex_ids[len(source_positions) :][faces], axis=1)
        order_matches = np.array_equal(source_triangles, backend_triangles)
        if order_matches:
            rows = np.arange(len(faces))
        else:
            source_rows = {tuple(triangle): row for row, triangle in enumerate(source_triangles)}
            if len(source_rows) != len(source_triangles) or any(tuple(t) not in source_rows for t in backend_triangles):
                gs.raise_exception("FEM cloth shell triangles cannot be matched uniquely to source OBJ material rows.")
            rows = hmu.validate_surface_face_remap(
                np.array([source_rows[tuple(triangle)] for triangle in backend_triangles]),
                source_triangle_count=len(source_triangles),
                backend_triangle_count=len(backend_triangles),
                path=morph.file,
            )

        youngs_modulus = material.youngs_modulus.astype(np.float64, copy=False)[rows]
        poisson_ratio = material.poisson_ratio.astype(np.float64, copy=False)[rows]
        shear_modulus, lame = hmu._surface_lame2d_from_e_nu(youngs_modulus, poisson_ratio)
        triangle_thickness = material.thickness.astype(np.float64, copy=False)[rows]
        triangle_area_density = material.area_density.astype(np.float64, copy=False)[rows]
        triangle_labels = None if material.labels is None else material.labels[rows]

        p0, p1, p2 = init_positions.astype(np.float64, copy=False)[faces].transpose(1, 0, 2)
        triangle_area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
        if not np.all(np.isfinite(triangle_area)) or np.any(triangle_area <= 0.0):
            gs.raise_exception("Surface heterogeneous material encountered non-positive or non-finite triangle area.")
        triangle_mass = triangle_area * triangle_area_density
        vertex_mass = np.zeros(len(init_positions))
        vertex_area = np.zeros(len(init_positions))
        vertex_area_thickness = np.zeros(len(init_positions))
        np.add.at(vertex_mass, faces.ravel(), np.repeat(triangle_mass / 3.0, 3))
        np.add.at(vertex_area, faces.ravel(), np.repeat(triangle_area, 3))
        np.add.at(vertex_area_thickness, faces.ravel(), np.repeat(triangle_area * triangle_thickness, 3))
        if np.any(vertex_area <= 0.0):
            unused = np.flatnonzero(vertex_area <= 0.0)
            gs.raise_exception(
                f"Surface heterogeneous material cannot assign mass/thickness to unused vertices: {unused.tolist()}."
            )
        vertex_thickness = vertex_area_thickness / vertex_area
        if not np.all(np.isfinite(vertex_mass)) or not np.all(np.isfinite(vertex_thickness)):
            gs.raise_exception("Surface heterogeneous material produced non-finite vertex mass or thickness.")
        total_area = float(triangle_area.sum())
        total_mass = float(triangle_mass.sum())
        metadata = {
            **material.metadata,
            "heterogeneous_kind": "surface_triangles",
            "face_order": "obj_source_order",
            "backend_order": "source_order" if order_matches else "surface_face_remap",
            "total_area": total_area,
            "total_mass": total_mass,
            "surface_total_area": total_area,
            "surface_total_mass": total_mass,
            "triangle_area": hmu._stats(triangle_area),
            "triangle_mass": hmu._stats(triangle_mass),
            "vertex_mass": hmu._stats(vertex_mass),
            "vertex_thickness": hmu._stats(vertex_thickness),
            "ipc_mass_density": 1.0,
        }
        return {
            "lambda_by_triangle": lame,
            "mu_by_triangle": shear_modulus,
            "thickness_by_triangle": triangle_thickness,
            "labels": triangle_labels,
            "area_density_by_triangle": triangle_area_density,
            "area_by_triangle": triangle_area,
            "mass_by_triangle": triangle_mass,
            "volume_by_vertex": vertex_mass,
            "thickness_by_vertex": vertex_thickness,
            "metadata": metadata,
        }


def assert_muscle(method):
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        if not isinstance(self.material, gs.materials.FEM.Muscle):
            gs.raise_exception("This method is only supported by entities with 'FEM.Muscle' material.")
        return method(self, *args, **kwargs)

    return wrapper


class FEMEntity(DynamicTextureMixin, Entity):
    """
    A finite element method (FEM)-based entity for deformable simulation.

    This class represents a deformable object using tetrahedral elements. It interfaces with
    the physics solver to handle state updates, checkpointing, gradients, and actuation
    for physics-based simulation in batched environments.

    Parameters
    ----------
    scene : Scene
        The simulation scene that this entity belongs to.
    solver : Solver
        The physics solver instance used for simulation.
    desc : FEMEntityDescription
        The description the entity is created from, holding its spec, its surface and its simulation mesh.
    idx : int
        Unique identifier of the entity within the scene.
    v_start : int, optional
        Starting index of this entity's vertices in the global vertex array (default is 0).
    el_start : int, optional
        Starting index of this entity's elements in the global element array (default is 0).
    s_start : int, optional
        Starting index of this entity's surface triangles in the global surface array (default is 0).
    """

    _description_cls = FEMEntityDescription

    def __init__(
        self,
        scene: "Scene",
        solver: "FEMSolver",
        desc: FEMEntityDescription,
        idx: int,
        v_start: int = 0,
        el_start: int = 0,
        s_start: int = 0,
    ) -> None:
        super().__init__(idx, scene, solver, desc)

        self._v_start = v_start  # offset for vertex index of elements
        self._el_start = el_start  # offset for element index
        self._s_start = s_start  # offset for surface triangles
        self._step_global_added = None
        self._ipc_coupler_ref: ReferenceType["IPCCoupler"] | None = None

        self._vgeoms = gs.List()
        for vgeom_desc in desc.vgeoms:
            self._vgeoms.append(FEMVisGeom(entity=self, vmesh=vgeom_desc.vmesh, sim_verts_idx=vgeom_desc.sim_verts_idx))
        self._fixed_verts_idx_local = desc.fixed_verts_idx
        self.init_positions = torch.tensor(desc.init_positions, dtype=gs.tc_float, device=gs.device)
        self.init_positions_COM_offset = torch.tensor(
            desc.init_positions - desc.init_positions_COM, dtype=gs.tc_float, device=gs.device
        )
        self.elems = desc.elems

        if desc.volumetric_surface is not None:
            self._surface_tri_np = desc.volumetric_surface.triangles
            self._surface_el_np = desc.volumetric_surface.triangle_tet_indices
        elif isinstance(self.material, gs.materials.FEM.Cloth):
            # For cloth, each triangle is its own element
            self._surface_tri_np = self.elems
            self._surface_el_np = np.arange(self.elems.shape[0], dtype=gs.np_int)
        else:
            # For volumetric FEM, extract surface triangles from tetrahedral elements
            el2tri = np.array(
                [  # follow the order with correct normal
                    [[v[0], v[2], v[1]], [v[1], v[2], v[3]], [v[0], v[1], v[3]], [v[0], v[3], v[2]]] for v in self.elems
                ],
                dtype=gs.np_int,
            )
            all_tri = el2tri.reshape((-1, 3))
            all_tri_sorted = np.sort(all_tri, axis=1)
            _, unique_idcs, _, cnt = unique_rows(all_tri_sorted)
            unique_tri = all_tri[unique_idcs]
            self._surface_tri_np = unique_tri[cnt == 1]

            tri2el = np.repeat(np.arange(self.elems.shape[0], dtype=gs.np_int)[:, np.newaxis], 4, axis=1)
            unique_el = tri2el.flat[unique_idcs]
            self._surface_el_np = unique_el[cnt == 1]

        self._n_surfaces = len(self._surface_tri_np)
        self._boundary_vertex_indices = np.unique(self._surface_tri_np)

    # ------------------------------------------------------------------------------------
    # ----------------------------------- basic entity ops -------------------------------
    # ------------------------------------------------------------------------------------

    def set_position(self, pos):
        """
        Set the target position(s) for the FEM entity.

        Parameters
        ----------
        pos : torch.Tensor or array-like
            The desired position(s). Can be:
            - (3,): a single COM offset vector.
            - (n_vertices, 3): per-vertex positions for all vertices.
            - (n_envs, 3): per-environment COM offsets.
            - (n_envs, n_vertices, 3): full batched per-vertex positions.

        Raises
        ------
        Exception
            If the tensor shape is not supported.
        """
        # A value without one entry per vertex places the center of mass, each vertex keeping its initial offset
        shape = np.shape(pos)
        if len(shape) == 1 or (len(shape) == 2 and shape[0] != self.n_vertices):
            pos = self.init_positions_COM_offset + broadcast_tensor(pos, gs.tc_float, (*shape[:-1], 1, 3))
        self.set_verts_pos(pos)

    def set_velocity(self, vel):
        """
        Set the target velocity(ies) for the FEM entity.

        Parameters
        ----------
        vel : torch.Tensor or array-like
            The desired velocity(ies). Can be:
            - (3,): a global velocity vector for all vertices.
            - (n_vertices, 3): per-vertex velocities.
            - (n_envs, 3): per-environment velocities broadcast to all vertices.
            - (n_envs, n_vertices, 3): full batched per-vertex velocities.

        Raises
        ------
        Exception
            If the tensor shape is not supported.
        """
        self.set_verts_vel(vel)

    @assert_muscle
    def set_actuation(self, actu):
        """
        Set the actuation signal for the FEM entity.

        Parameters
        ----------
        actu : torch.Tensor or array-like
            The actuation tensor. Can be:
            - (): a single scalar for all groups.
            - (n_groups,): group-level actuation.
            - (n_envs, n_groups): batch of group-level actuation signals.

        Raises
        ------
        Exception
            If the tensor shape is not supported or per-element actuation is attempted.
        """
        elements_idx = self._get_global_idx(None, self.n_elements, self._el_start, unsafe=True)
        actu = broadcast_tensor(
            actu, gs.tc_float, (self._solver.n_envs_, self.material.n_groups), ("envs_idx", "groups")
        )
        # Every element of the entity takes the actuation of its muscle group
        actu = actu[:, None] if self._solver.n_envs > 0 else actu[0]
        self._solver.set_elements_actu(actu, elements_idx, n_groups=self.material.n_groups)

    def set_muscle(self, muscle_group=None, muscle_direction=None):
        """
        Set the muscle group and/or muscle direction for the FEM entity.

        Parameters
        ----------
        muscle_group : torch.Tensor or array-like, optional
            Tensor of shape (n_elements,) specifying the muscle group ID for each element.

        muscle_direction : torch.Tensor or array-like, optional
            Tensor of shape (n_elements, 3) specifying unit direction vectors for muscle forces.

        Raises
        ------
        AssertionError
            If tensor shapes are incorrect or normalization fails.
        """
        n_groups = self.material.n_groups
        max_group_id = muscle_group.max().item()

        muscle_group = broadcast_tensor(muscle_group, gs.tc_int, (self.n_elements,), ("elements_idx",))
        assert isinstance(max_group_id, int) and max_group_id < n_groups

        self.set_muscle_group(muscle_group)

        if muscle_direction is not None:
            muscle_direction = broadcast_tensor(
                muscle_direction, gs.tc_float, (self.n_elements, 3), ("elements_idx", "")
            )
            assert ((1.0 - muscle_direction.norm(dim=-1)).abs() < gs.EPS).all()

            self.set_muscle_direction(muscle_direction)

    def _add_to_solver(self):
        self._step_global_added = self._solver.sim.cur_step_global
        gs.logger.info(
            f"Entity {self.uid} added. class: {self.__class__.__name__}, morph: {self.morph.__class__.__name__}, "
            f"size: ({self.n_elements}, {self.n_vertices}), material: {self.material}."
        )

        if isinstance(self.material, gs.materials.FEM.Cloth):
            self._solver.add_cloth(
                v_start=self._v_start,
                s_start=self._s_start,
                verts=self._desc.init_positions,
                tri2v=self._surface_tri_np,
                tri2el=self._surface_el_np,
            )
        else:
            self._solver.add_elements(
                material=self.material,
                heterogeneous_material=self._desc.heterogeneous_material,
                v_start=self._v_start,
                el_start=self._el_start,
                s_start=self._s_start,
                verts=self._desc.init_positions,
                elems=self.elems,
                tri2v=self._surface_tri_np,
                tri2el=self._surface_el_np,
            )

        self._is_built = True

    # ------------------------------------------------------------------------------------
    # ---------------------------- interfacing with solver -------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    def set_verts_pos(self, poss, verts_idx_local=None, envs_idx=None):
        """
        Set the position of some vertices.

        Parameters
        ----------
        poss : array_like, shape ([M,] [N,] 3)
            Target position of each vertex.
        verts_idx_local : None | int | array_like, shape ([M,] N)
            Index of the vertices relative to this entity, once for every environment or one row per environment. If
            None, all vertices will be considered. Defaults to None.
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to set. If None, all environments will be considered. Defaults to None.
        """
        verts_idx = self._get_global_idx(verts_idx_local, self.n_vertices, self._v_start, unsafe=True, batched_idx=True)
        self._solver.set_verts_pos(poss, verts_idx, envs_idx)

    @gs.assert_built
    def set_verts_vel(self, vels, verts_idx_local=None, envs_idx=None):
        """
        Set the velocity of some vertices.

        Parameters
        ----------
        vels : array_like, shape ([M,] [N,] 3)
            Target velocity of each vertex.
        verts_idx_local : None | int | array_like, shape ([M,] N)
            Index of the vertices relative to this entity (see 'set_verts_pos').
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to set. If None, all environments will be considered. Defaults to None.
        """
        verts_idx = self._get_global_idx(verts_idx_local, self.n_vertices, self._v_start, unsafe=True, batched_idx=True)
        self._solver.set_verts_vel(vels, verts_idx, envs_idx)

    @gs.assert_built
    def get_verts_pos(self, verts_idx_local=None, envs_idx=None):
        """
        Get the position of some vertices.

        Parameters
        ----------
        verts_idx_local : None | int | array_like, shape (N,)
            Index of the vertices relative to this entity, the same in every environment. If None, all vertices will be
            considered. Defaults to None.
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to get. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        poss : torch.Tensor, shape ([M,] N, 3)
            The position of each vertex.
        """
        verts_idx = self._get_global_idx(verts_idx_local, self.n_vertices, self._v_start, unsafe=True)
        return self._solver.get_verts_pos(verts_idx, envs_idx)

    @gs.assert_built
    def get_verts_vel(self, verts_idx_local=None, envs_idx=None):
        """
        Get the velocity of some vertices (see 'get_verts_pos').

        Returns
        -------
        vels : torch.Tensor, shape ([M,] N, 3)
            The velocity of each vertex.
        """
        verts_idx = self._get_global_idx(verts_idx_local, self.n_vertices, self._v_start, unsafe=True)
        return self._solver.get_verts_vel(verts_idx, envs_idx)

    @assert_muscle
    def set_muscle_group(self, muscle_group):
        """
        Set muscle group index for each element.

        Parameters
        ----------
        muscle_group : torch.Tensor
            Tensor of shape (n_elements,) specifying muscle group IDs.
        """
        elements_idx = self._get_global_idx(None, self.n_elements, self._el_start, unsafe=True)
        self._solver.set_elements_muscle_group(muscle_group, elements_idx)

    @assert_muscle
    def set_muscle_direction(self, muscle_direction):
        """
        Set muscle force direction for each element.

        Parameters
        ----------
        muscle_direction : torch.Tensor
            Tensor of shape (n_elements, 3) with unit direction vectors.
        """
        elements_idx = self._get_global_idx(None, self.n_elements, self._el_start, unsafe=True)
        self._solver.set_elements_muscle_direction(muscle_direction, elements_idx)

    def _bind_ipc_coupler(self, coupler: "IPCCoupler | None") -> None:
        self._ipc_coupler_ref = None if coupler is None else ref(coupler)

    @property
    def _ipc_coupler(self) -> "IPCCoupler | None":
        return None if self._ipc_coupler_ref is None else self._ipc_coupler_ref()

    @property
    def uses_ipc_surface_constraints(self) -> bool:
        """Whether vertex constraints are owned by the IPC shell geometry."""
        return self._ipc_coupler is not None and isinstance(self.material, gs.materials.FEM.Cloth)

    def _ipc_surface_verts_idx(self, verts_idx_local):
        if not self.uses_ipc_surface_constraints:
            gs.raise_exception("IPC vertex constraints require an FEM.Cloth entity.")
        return self._get_global_idx(verts_idx_local, self.n_vertices, unsafe=True, batched_idx=True)

    def set_vertex_constraints(
        self, verts_idx_local, target_poss=None, link=None, is_soft_constraint=False, stiffness=0.0, envs_idx=None
    ):
        """
        Set vertex constraints for specified vertices.

        Parameters
        ----------
            verts_idx_local : array_like
                List of local vertex indices to constrain.
            target_poss : array_like, shape (len(verts_idx), 3), optional
                List of target positions [x, y, z] for each vertex. If omitted, use the current positions.
            link : RigidLink
                Optional rigid link for the vertices to follow, maintaining relative position.
            is_soft_constraint: bool
                By default, use a hard constraint directly sets position and zero velocity.
                A soft constraint pulls the vertices toward their targets with critically damped springs under the
                explicit solver, while the implicit solver holds them at their targets (see
                'FEMSolver.set_vertex_constraints').
            stiffness : float
                Stiffness of the springs of a soft native FEM constraint, in N/m. For IPC cloth, this is
                the SoftPositionConstraint strength rate. Zero uses the IPC translation strength setting.
            envs_idx : array_like, optional
                List of environment indices to apply the constraints to. If None, applies to all environments.
        """
        coupler = self._ipc_coupler
        if coupler is not None:
            if link is not None:
                gs.raise_exception("IPC surface vertex constraints do not support link-following targets.")
            verts_idx = self._ipc_surface_verts_idx(verts_idx_local)
            coupler.set_surface_vertex_constraints(self, verts_idx, target_poss, envs_idx=envs_idx, strength=stiffness)
            return

        if link is not None and not isinstance(link, RigidLink):
            gs.raise_exception("Only RigidLink is supported for vertex constraints.")
        verts_idx = self._get_global_idx(verts_idx_local, self.n_vertices, self._v_start, unsafe=True, batched_idx=True)
        self._solver.set_vertex_constraints(
            verts_idx, target_poss, -1 if link is None else link.idx, is_soft_constraint, stiffness, envs_idx
        )

    def update_constraint_targets(self, verts_idx_local, target_poss, envs_idx=None):
        """Update target positions for existing constraints."""
        coupler = self._ipc_coupler
        if coupler is not None:
            verts_idx = self._ipc_surface_verts_idx(verts_idx_local)
            coupler.update_surface_vertex_constraint_targets(self, verts_idx, target_poss, envs_idx=envs_idx)
            return

        verts_idx = self._get_global_idx(verts_idx_local, self.n_vertices, self._v_start, unsafe=True, batched_idx=True)
        self._solver.update_constraint_targets(target_poss, verts_idx, envs_idx)

    def remove_vertex_constraints(self, verts_idx_local=None, envs_idx=None):
        """Remove constraints from the specified vertices and environments, or from all of them if None."""
        coupler = self._ipc_coupler
        if coupler is not None:
            verts_idx = self._ipc_surface_verts_idx(verts_idx_local)
            coupler.remove_surface_vertex_constraints(self, verts_idx, envs_idx=envs_idx)
            return

        verts_idx = self._get_global_idx(verts_idx_local, self.n_vertices, self._v_start, unsafe=True, batched_idx=True)
        self._solver.remove_vertex_constraints(verts_idx, envs_idx)

    def query_surface_vertex_constraints(self, verts_idx_local=None, envs_idx=None):
        """Return the IPC shell constraint masks, targets and strength rates for selected vertices."""
        verts_idx = self._ipc_surface_verts_idx(verts_idx_local)
        return self._ipc_coupler.query_surface_vertex_constraints(self, verts_idx, envs_idx=envs_idx)

    def get_el2v(self):
        """
        Retrieve the element-to-vertex mapping.

        Returns
        -------
        el2v : torch.Tensor
            Tensor of shape (n_elements, 4) mapping each element to its local vertex indices.
        """
        elements_idx = self._get_global_idx(None, self.n_elements, self._el_start, unsafe=True)
        return self._solver.get_elements_el2v(elements_idx) - self._v_start

    # ------------------------------------------------------------------------------------
    # --------------------------------- naming methods -----------------------------------
    # ------------------------------------------------------------------------------------

    def _get_morph_identifier(self) -> str:
        morph = self._morph

        if isinstance(morph, gs.morphs.Box):
            return "fem_box"
        if isinstance(morph, gs.morphs.Sphere):
            return "fem_sphere"
        if isinstance(morph, gs.morphs.Cylinder):
            return "fem_cylinder"
        if isinstance(morph, gs.morphs.Mesh):
            return f"fem_{Path(morph.file).stem}"
        return "fem_entity"

    # ------------------------------------------------------------------------------------
    # ----------------------------------- properties -------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def n_vertices(self):
        """Number of vertices in the FEM entity."""
        return len(self.init_positions)

    @property
    def vgeoms(self):
        """The list of visual geoms (`FEMVisGeom`) in the entity, one per morph sub-mesh."""
        return self._vgeoms

    @property
    def n_elements(self):
        """Number of simulation elements: surface triangles for Cloth material, tetrahedra otherwise."""
        return len(self.elems)

    @property
    def n_surfaces(self):
        """Number of surface triangles extracted from the FEM mesh."""
        return self._n_surfaces

    @property
    def v_start(self):
        """Global vertex index offset for this entity."""
        return self._v_start

    @property
    def el_start(self):
        """Global element index offset for this entity."""
        return self._el_start

    @property
    def s_start(self):
        """Global surface triangle index offset for this entity."""
        return self._s_start

    @property
    def n_vverts(self):
        """Number of render vertices in the FEM entity, summed over its visual geoms."""
        return sum(vgeom.n_vverts for vgeom in self._vgeoms)

    @property
    def n_vfaces(self):
        """Number of render faces in the FEM entity, summed over its visual geoms."""
        return sum(vgeom.n_vfaces for vgeom in self._vgeoms)

    @property
    def n_surface_vertices(self):
        """Number of unique vertices involved in surface triangles."""
        return len(self._boundary_vertex_indices)

    @property
    def surface_triangles(self):
        """Surface triangles of the FEM mesh."""
        return self._surface_tri_np


    @property
    def boundary_vertex_indices(self):
        """Local vertex indices of the FEM boundary."""
        return self._boundary_vertex_indices

    @property
    def surface_triangle_tet_indices(self):
        """Local element index owning each boundary triangle."""
        return self._surface_el_np

    @property
    def surface_primitive_part_labels(self):
        """Material sidecar part label of each boundary triangle."""
        surface_arrays = self.surface_heterogeneous_backend_arrays
        if surface_arrays is not None:
            labels = surface_arrays["labels"]
            if labels is None:
                gs.raise_exception("Surface heterogeneous material is missing tri_part_labels.")
            return labels
        heterogeneous_material = self._desc.heterogeneous_material
        if heterogeneous_material is None or heterogeneous_material.labels is None:
            gs.raise_exception("Volumetric heterogeneous material is missing tet_part_labels.")
        return heterogeneous_material.labels[self._surface_el_np]

    @property
    def volumetric_mesh_metadata(self):
        """Source metadata of a TetMesh morph, if present."""
        volumetric_surface = self._desc.volumetric_surface
        return None if volumetric_surface is None else volumetric_surface.metadata

    @property
    def heterogeneous_material_metadata(self):
        """Source metadata of the heterogeneous material, if present."""
        surface_metadata = self.surface_heterogeneous_material_metadata
        if surface_metadata is not None:
            return surface_metadata
        material = self._desc.heterogeneous_material
        return None if material is None else material.metadata

    @property
    def surface_heterogeneous_material(self):
        """Authored per-triangle shell material data."""
        return self._desc.surface_heterogeneous_material

    @property
    def surface_heterogeneous_material_metadata(self):
        """Material and rest-mesh statistics for the resolved shell."""
        arrays = self.surface_heterogeneous_backend_arrays
        return None if arrays is None else arrays["metadata"]

    @property
    def surface_heterogeneous_backend_arrays(self):
        """Resolved per-triangle elastic coefficients and per-vertex mass and thickness."""
        return self._desc.surface_heterogeneous_backend_arrays

    def compute_surface_heterogeneous_backend_arrays(self):
        """Return the shell arrays computed from the resolved rest mesh."""
        return self.surface_heterogeneous_backend_arrays
