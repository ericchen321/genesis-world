"""A cable hanging between two held ends supercoils into a plectoneme as its ends are twisted in opposite directions.

The cable is a discrete Cosserat rod (see 'gs.morphs.Rod') of 80 segments laid out on a hanging arc, which is also its
rest shape, so it starts without any sag transient. Its joints resist twisting far more than bending, so the cable would
rather coil on itself than store twist. Each end segment is welded to a hinge turning about its own axis through its
middle. After 2 s of settling, the two hinges counter-rotate until the ends are 6 turns apart, over 8 s, then hold for
3 s. A small twist is enough to buckle the cable out of its plane, and the twist it carries then turns into writhe: the
cable folds back on itself into a plectoneme, held open by self-contact, that hangs from the middle of the span and
grows as the turns come in, pulling the ends nearly straight.
"""

import argparse
import math
import os
import xml.etree.ElementTree as ET

import numpy as np

import genesis as gs
import genesis.utils.geom as gu
from genesis.utils.misc import tensor_to_array


FPS = 60
# Hanging arc of the cable, sampled uniformly in its parameter, so that the segments are shortest at the bottom
N_SEGMENTS = 80
END_SEPARATION = 1.2
TOP_HEIGHT = 1.8
SAG_DEPTH = 0.9
BEND_STIFFNESS = 6.0
TWIST_STIFFNESS = 400.0
BEND_DAMPING = 0.02
TWIST_DAMPING = 0.02
FRICTION = 1.0
# Twist schedule: total turns of the tip relative to the root, reached over the twist time after the settle time
TWIST_TURNS = 6.0
SETTLE_TIME = 2.0
TWIST_TIME = 8.0
HOLD_TIME = 3.0
# Out-of-plane offset of the middle segment, which breaks the symmetry of the arc about its plane
SEED_OFFSET = 1e-3
# Mass in kg and rotational inertia in kg*m^2 of each driven end, which dwarf those of the cable, so that the end
# follows its target under any load the cable puts on it, standing in for a body whose motion is prescribed
ENDS_MASS = 1.0
ENDS_INERTIA = 0.1


def anchor_mjcf(axis, radius):
    """MJCF model of the anchor of a cable end: a hinge fixed to the world, turning about the given axis through the
    origin and carrying a small sphere that hides inside the end segment of the cable."""
    mjcf = ET.Element("mujoco", model="anchor")
    body = ET.SubElement(ET.SubElement(mjcf, "worldbody"), "body", name="anchor")
    axis_str = " ".join(f"{x:.6g}" for x in axis)
    ET.SubElement(body, "joint", name="twist", type="hinge", axis=axis_str, armature=f"{ENDS_INERTIA}")
    ET.SubElement(body, "geom", type="sphere", size=f"{0.5 * radius}", contype="0", conaffinity="0")
    return ET.tostring(mjcf, encoding="unicode")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Show the interactive viewer")
    parser.add_argument("-g", "--gpu", action="store_true", help="Run on GPU instead of CPU")
    parser.add_argument("-r", "--record", action="store_true", help="Record the scene to 'out/cable_plectoneme.mp4'")
    args = parser.parse_args()
    horizon = 5 if "PYTEST_VERSION" in os.environ else round((SETTLE_TIME + TWIST_TIME + HOLD_TIME) * FPS)

    # Single-precision rounding, accumulated along the long chain of segments, drives a slow sideways drift of the
    # plectoneme, which double precision removes at little cost on CPU
    gs.init(backend=gs.gpu if args.gpu else gs.cpu, precision="64")

    camera_pos = (0.0, -4.0, 1.3)
    camera_lookat = (0.0, 0.0, 1.4)
    camera_fov = 35.0

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1.0 / FPS,
            substeps=8,
            gravity=(0.0, 0.0, -9.81),
        ),
        rigid_options=gs.options.RigidOptions(
            # A tight plectoneme presses every segment against several others along the coil
            max_collision_pairs=10 * N_SEGMENTS,
            # The strands of the plectoneme press on each other with the twist they carry, and only contacts as stiff
            # as the substep allows keep the light segments from sinking through each other
            constraint_timeconst=None,
        ),
        vis_options=gs.options.VisOptions(
            # The camera looks along +y, so the light shines the same way to lift the side of the cable it sees
            lights=[
                {"type": "directional", "dir": (0.3, 1.0, -0.6), "color": (1.0, 1.0, 1.0), "intensity": 5.0},
            ],
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=camera_pos,
            camera_lookat=camera_lookat,
            camera_fov=camera_fov,
        ),
        show_viewer=args.vis,
    )

    u = np.linspace(0.0, 1.0, N_SEGMENTS + 1)
    points = np.stack(((u - 0.5) * END_SEPARATION, np.zeros_like(u), TOP_HEIGHT - SAG_DEPTH * np.sin(math.pi * u)), -1)
    segments_vec = np.diff(points, axis=0)
    segments_length = np.linalg.norm(segments_vec, axis=-1)
    segments_tangent = segments_vec / segments_length[:, None]
    # The cable is as thick as the segments allow without neighbors overlapping at rest along most of it
    radius = 0.42 * segments_length.mean()
    cable = scene.add_entity(
        morph=gs.morphs.Rod(
            points=points,
            radius=radius,
        ),
        material=gs.materials.Rod(
            friction=FRICTION,
            bend_stiffness=BEND_STIFFNESS,
            twist_stiffness=TWIST_STIFFNESS,
            bend_damping=BEND_DAMPING,
            twist_damping=TWIST_DAMPING,
        ),
        surface=gs.surfaces.Rough(
            color=(0.3, 0.65, 0.9),
        ),
    )
    # Each anchor turns about the axis of an end segment, through its middle
    ends_link_idx_local = (0, N_SEGMENTS - 1)
    anchors = [
        scene.add_entity(
            morph=gs.morphs.MJCF(
                pos=0.5 * (points[i_l] + points[i_l + 1]),
                file=anchor_mjcf(segments_tangent[i_l], radius),
            ),
        )
        for i_l in ends_link_idx_local
    ]

    camera = None
    if args.record:
        camera = scene.add_camera(
            res=(1920, 1080),
            pos=camera_pos,
            lookat=camera_lookat,
            fov=camera_fov,
            GUI=False,
        )

    scene.build()

    # The weld holds each end segment at its current pose relative to its anchor, whose stiff position control stands in
    # for a prescribed rotation
    for anchor, i_l in zip(anchors, ends_link_idx_local):
        scene.rigid_solver.add_weld_constraint(anchor.links[-1].idx, cable.links[i_l].idx)
        anchor.set_dofs_kp(1e4)
        anchor.set_dofs_kv(60.0)
    # A weld gives way under a load in inverse proportion to the mass and inertia of the links it holds. The end
    # segments, driven by their anchors, are made heavy, so that they keep the pose they are given against the tension
    # and the moments of the cable instead of turning away from it until the weld slips.
    cable.set_links_mass(ENDS_MASS, links_idx_local=ends_link_idx_local)
    cable.set_links_inertia(np.tile(ENDS_INERTIA * np.eye(3), (2, 1, 1)), links_idx_local=ends_link_idx_local)
    # A contact gives way under a load in proportion to its compliance and to the inverse mass of the links it holds
    # apart. The segments are light, so the largest impedance 'dmax' of their contacts is raised toward one, for the
    # strands of the plectoneme not to sink into each other under the twist that presses them together.
    contact_sol_params = gu.default_solver_params()
    contact_sol_params[3] = 0.99
    for geom in cable.geoms:
        geom.set_sol_params(contact_sol_params)

    # The middle segment is moved out of the plane of the arc, the segments on either side tilting about their start
    # to follow it, so that the rest of the cable stays in place. Its joints take the relative rotations of the segments
    # from their rest pose.
    links_quat = tensor_to_array(cable.get_links_quat())
    links_quat_seed = links_quat.copy()
    for i_l, sign in ((N_SEGMENTS // 2 - 1, 1.0), (N_SEGMENTS // 2 + 1, -1.0)):
        angle = sign * math.asin(SEED_OFFSET / segments_length[i_l])
        rotvec = angle * np.cross(segments_tangent[i_l], (0.0, 1.0, 0.0))
        links_quat_seed[i_l] = gu.transform_quat_by_quat(links_quat[i_l], gu.rotvec_to_quat(rotvec))
    joints_quat_rest = gu.transform_quat_by_quat(links_quat[1:], gu.inv_quat(links_quat[:-1]))
    joints_quat_seed = gu.transform_quat_by_quat(links_quat_seed[1:], gu.inv_quat(links_quat_seed[:-1]))
    joints_qpos = gu.transform_quat_by_quat(joints_quat_seed, gu.inv_quat(joints_quat_rest))
    cable.set_qpos(joints_qpos.reshape(-1), qs_idx_local=np.arange(7, cable.n_qs))

    if camera is not None:
        camera.start_recording(save_to_filename="out/cable_plectoneme.mp4", fps=FPS)
    for i_step in range(horizon):
        # The twist ramps up along a smoothstep, held over each frame, the two ends splitting it evenly
        ramp = min(max((i_step / FPS - SETTLE_TIME) / TWIST_TIME, 0.0), 1.0)
        twist = 2.0 * math.pi * TWIST_TURNS * ramp**2 * (3.0 - 2.0 * ramp)
        anchors[0].control_dofs_position(-0.5 * twist)
        anchors[1].control_dofs_position(0.5 * twist)
        scene.step()
    if camera is not None:
        camera.stop_recording()


if __name__ == "__main__":
    main()
