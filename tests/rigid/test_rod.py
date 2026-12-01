import math

import numpy as np
import pytest

import genesis as gs
import genesis.utils.geom as gu
from genesis.utils.misc import tensor_to_array

from ..utils.assertions import assert_allclose


def test_bend_twist_stiffness(show_viewer):
    n_segments, length, radius = 8, 0.1, 0.01
    youngs_modulus, poissons_ratio = 1e9, 0.3
    bend_stiffness, twist_stiffness = 2.0, 1.5
    force, torque = 0.5, 0.02

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.05,
            gravity=(0.0, 0.0, 0.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.4, -2.0, 0.8),
            camera_lookat=(0.4, 0.5, 0.0),
        ),
        show_viewer=show_viewer,
    )
    straight_points = np.stack(
        [np.arange(n_segments + 1) * length, np.zeros(n_segments + 1), np.zeros(n_segments + 1)], axis=-1
    )
    # Bent by a small tip force, its stiffness following from the elastic moduli
    cantilever = scene.add_entity(
        morph=gs.morphs.Rod(
            points=straight_points,
            radius=radius,
            fixed=True,
        ),
        material=gs.materials.Rod(
            youngs_modulus=youngs_modulus,
            poissons_ratio=poissons_ratio,
            bend_damping=0.1,
            twist_damping=0.1,
        ),
    )
    # Twisted by a torque about its axis at the tip
    twisted = scene.add_entity(
        morph=gs.morphs.Rod(
            pos=(0.0, 0.5, 0.0),
            points=straight_points,
            radius=radius,
            fixed=True,
        ),
        material=gs.materials.Rod(
            bend_stiffness=bend_stiffness,
            twist_stiffness=twist_stiffness,
            bend_damping=0.1,
            twist_damping=0.1,
        ),
    )
    # Bent by a tip moment to a large angle, where the curvature 2 * tan(theta / 2) departs from the angle
    folded = scene.add_entity(
        morph=gs.morphs.Rod(
            pos=(0.0, 1.0, 0.0),
            points=straight_points[:3],
            radius=radius,
            fixed=True,
        ),
        material=gs.materials.Rod(
            bend_stiffness=bend_stiffness,
            twist_stiffness=twist_stiffness,
            bend_damping=0.1,
            twist_damping=0.1,
        ),
    )
    # Left alone in a curved rest shape, an arc of a quarter turn
    arc_angles = np.linspace(0.0, 0.5 * np.pi, n_segments + 1)
    arc = scene.add_entity(
        morph=gs.morphs.Rod(
            pos=(0.0, 1.5, 0.0),
            points=np.stack([0.5 * np.sin(arc_angles), np.zeros_like(arc_angles), 0.5 * np.cos(arc_angles)], axis=-1),
            radius=radius,
        ),
        material=gs.materials.Rod(
            bend_stiffness=bend_stiffness,
            twist_stiffness=twist_stiffness,
        ),
    )
    scene.build(n_envs=2)

    # The tip moment bending the two segments of the folded rod by 60 degrees
    angle_folded = math.pi / 3.0
    moment = bend_stiffness * 2.0 * math.tan(0.5 * angle_folded) / math.cos(0.5 * angle_folded) ** 2
    for _ in range(40):
        cantilever.apply_links_external_wrench(force=(0.0, 0.0, -force), links_idx_local=n_segments - 1)
        twisted.apply_links_external_wrench(torque=(torque, 0.0, 0.0), links_idx_local=n_segments - 1)
        folded.apply_links_external_wrench(torque=(0.0, -moment, 0.0), links_idx_local=1)
        scene.step()

    # A joint at x_j rotates by F * (x_tip - x_j) / k_b for small angles, the tip force acting at the origin of the
    # last link, so the tip drops by the sum of their moments over the stiffness
    joints_bend_stiffness = youngs_modulus * 0.25 * math.pi * radius**4 / length
    joints_x = np.arange(1, n_segments) * length
    tip_x = (n_segments - 0.5) * length
    deflection = force / joints_bend_stiffness * np.sum((tip_x - joints_x) ** 2)
    assert_allclose(cantilever.get_links_pos(links_idx_local=n_segments - 1)[..., 2], -deflection, rtol=2e-4)

    # Pure twist is uniform: each joint turns by T / k_t about the axis, which carries the x-axis of the tip frame
    # around the rod
    tip_normal = gu.quat_to_R(tensor_to_array(twisted.get_links_quat(links_idx_local=n_segments - 1)))[..., :, 0]
    rest_normal = gu.quat_to_R(gu.z_to_quat(np.array([1.0, 0.0, 0.0])))[:, 0]
    tip_twist = np.arctan2(np.cross(rest_normal, tip_normal)[..., 0], tip_normal @ rest_normal)
    assert_allclose(tip_twist, (n_segments - 1) * torque / twist_stiffness, tol=2e-8)

    # The bend angle between the two segments of the folded rod, and the elastic energy it stores
    tangent = gu.quat_to_R(tensor_to_array(folded.get_links_quat(links_idx_local=1)))[..., :, 2]
    assert_allclose(np.arccos(tangent[..., 0]), angle_folded, tol=1e-7)
    energy_folded = 0.5 * bend_stiffness * (2.0 * math.tan(0.5 * angle_folded)) ** 2
    assert_allclose(folded.get_potential_energy(), energy_folded, tol=5e-7)

    # The rest shape stores no energy, so it stays still
    assert_allclose(arc.get_links_vel(), 0.0, tol=1e-9)


def test_contact_with_ground_and_rod(show_viewer):
    radius = 0.02
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, -1.5, 1.0),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane())
    points = np.stack([np.linspace(-0.55, 0.55, 12), np.zeros(12), np.zeros(12)], axis=-1)
    rods = [
        scene.add_entity(
            morph=gs.morphs.Rod(
                pos=(0.0, 0.0, height),
                euler=(0.0, 0.0, yaw),
                points=points,
                radius=radius,
            ),
            material=gs.materials.Rod(
                bend_stiffness=0.5,
                twist_stiffness=0.5,
            ),
        )
        for height, yaw in ((0.05, 0.0), (0.2, 90.0))
    ]
    scene.build(n_envs=2)

    for _ in range(70):
        scene.step()

    # The upper rod rests across the lower one, both on the ground, their segments neither sinking nor interpenetrating
    lower_pos, upper_pos = (tensor_to_array(rod.get_links_pos()) for rod in rods)
    assert (lower_pos[..., 2] > radius - 5e-4).all()
    assert_allclose(upper_pos[..., 5, 2] - lower_pos[..., 5, 2], 2.0 * radius, atol=2e-3)
    assert_allclose(rods[1].get_links_vel(), 0.0, atol=1e-3)


@pytest.mark.precision("32")
def test_twist_stiffness_at_fold(show_viewer):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, 0.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.6, -0.6, 0.4),
            camera_lookat=(0.0, 0.0, 0.1),
        ),
        show_viewer=show_viewer,
    )
    rod = scene.add_entity(
        morph=gs.morphs.Rod(
            points=((0.0, 0.0, 0.0), (0.0, 0.0, 0.1), (0.0, 0.0, 0.2)),
            radius=0.01,
            fixed=True,
        ),
        material=gs.materials.Rod(
            bend_stiffness=1.0,
            twist_stiffness=1.0,
            twist_damping=0.1,
        ),
    )
    scene.build(n_envs=2)

    # Folded back within single precision of a half turn, past the bend where the curvature saturates, the joint still
    # resists the twist about the axis of the second segment, which relaxes to rest
    fold_quat = gu.axis_angle_to_quat(np.array(math.pi - 1e-5), np.array([0.0, 1.0, 0.0]))
    twist_quat = gu.axis_angle_to_quat(np.array(0.5), np.array([0.0, 0.0, 1.0]))
    rod.set_qpos(gu.transform_quat_by_quat(twist_quat, fold_quat))
    for _ in range(100):
        scene.step()
    twist_R = gu.quat_to_R(fold_quat).T @ gu.quat_to_R(tensor_to_array(rod.get_qpos()))
    assert_allclose(np.arctan2(twist_R[..., 1, 0], twist_R[..., 0, 0]), 0.0, atol=1e-3)


def test_refuse_invalid_rod_inputs():
    with pytest.raises(gs.GenesisException):
        gs.materials.Rod(youngs_modulus=1e7, poissons_ratio=0.3, bend_stiffness=1.0, twist_stiffness=1.0)
    with pytest.raises(gs.GenesisException):
        gs.materials.Rod(youngs_modulus=1e7)
    with pytest.raises(gs.GenesisException):
        gs.materials.Rod(youngs_modulus=1e7, poissons_ratio=0.3, shear_modulus=4e6)
    with pytest.raises(gs.GenesisException):
        gs.materials.Rod(bend_stiffness=1.0)
    # Two consecutive segments folding back by more than the curvature cap allows
    with pytest.raises(gs.GenesisException):
        gs.morphs.Rod(points=((0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.05, 0.0, 0.0)), radius=0.01)
    scene = gs.Scene()
    with pytest.raises(gs.GenesisException):
        scene.add_entity(
            morph=gs.morphs.Box(size=(0.1, 0.1, 0.1)),
            material=gs.materials.Rod(bend_stiffness=1.0, twist_stiffness=1.0),
        )
