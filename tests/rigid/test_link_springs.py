import numpy as np
import pytest

import genesis as gs
from genesis.utils.misc import tensor_to_array

from ..utils.assertions import assert_allclose

GRAVITY = 9.81


def _hanging_scene(n_envs, max_link_springs=4, gravity=(0.0, 0.0, -GRAVITY)):
    """A fixed box with a free 1 kg box 0.1 m below it, no ground."""
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=0.01, gravity=gravity),
        rigid_options=gs.options.RigidOptions(max_link_springs=max_link_springs),
        show_viewer=False,
    )
    anchor = scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 1.0), fixed=True))
    box = scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.8)))
    scene.build(n_envs=n_envs)
    return scene, anchor, box


@pytest.mark.required
def test_link_spring_holds_then_releases(tol):
    scene, anchor, box = _hanging_scene(n_envs=2)
    solver = scene.rigid_solver
    mass = float(tensor_to_array(box.get_mass()))
    weight = mass * GRAVITY
    stiffness = 500.0
    # Env 0 holds the box, env 1 caps the force below its weight, so the box sags until the spring lets go
    slot = solver.add_link_spring(
        anchor.base_link_idx,
        box.base_link_idx,
        pos_a=(0.0, 0.0, 0.8),
        stiffness=stiffness,
        damping=20.0,
        force_cap=np.array([2.0 * weight, 0.5 * weight]),
        failure_separation=0.05,
    )
    assert slot == 0
    for _ in range(200):
        scene.step()

    springs = solver.get_link_springs()
    assert springs["active"].shape == (2, 4)
    assert tensor_to_array(springs["active"][:, 0]).tolist() == [True, True]
    assert tensor_to_array(springs["released"][:, 0]).tolist() == [False, True]
    assert_allclose(springs["separation"][0, 0], weight / stiffness, tol=1e-3)
    assert_allclose(springs["force"][0, 0], (0.0, 0.0, -weight), tol=0.05)
    assert_allclose(springs["force"][1, 0], 0.0, tol=tol)

    # The released box falls freely, and stays released
    vel_before = tensor_to_array(box.get_dofs_velocity())[1, 2]
    for _ in range(10):
        scene.step()
    vel_after = tensor_to_array(box.get_dofs_velocity())[1, 2]
    assert_allclose(vel_after - vel_before, -GRAVITY * 0.1, tol=1e-2)
    assert bool(solver.get_link_springs()["released"][1, 0])


@pytest.mark.required
def test_link_spring_zero_capacity_and_idle_match():
    trajectories = []
    for capacity in (0, 4):
        scene, _, box = _hanging_scene(n_envs=0, max_link_springs=capacity)
        if capacity == 0:
            with pytest.raises(gs.GenesisException, match="max_link_springs"):
                scene.rigid_solver.get_link_springs()
        for _ in range(30):
            scene.step()
        trajectories.append(tensor_to_array(box.get_qpos()))
    assert_allclose(trajectories[0], trajectories[1], tol=0.0)


@pytest.mark.required
def test_link_spring_equal_and_opposite():
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=0.01, gravity=(0.0, 0.0, 0.0)),
        rigid_options=gs.options.RigidOptions(max_link_springs=2, enable_collision=False),
        show_viewer=False,
    )
    light = scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.5)))
    heavy = scene.add_entity(
        gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.3, 0.05, 0.5)), material=gs.materials.Rigid(rho=3000.0)
    )
    scene.build()
    solver = scene.rigid_solver
    # Off-centre points, so the spring also spins both boxes
    solver.add_link_spring(
        light.base_link_idx,
        heavy.base_link_idx,
        pos_a=(0.03, 0.04, 0.52),
        pos_b=(0.27, 0.0, 0.48),
        stiffness=100.0,
        damping=1.0,
    )
    masses = [float(tensor_to_array(entity.get_mass())) for entity in (light, heavy)]
    start = tensor_to_array(light.get_pos())
    for _ in range(100):
        scene.step()
    momentum = sum(m * tensor_to_array(e.get_dofs_velocity())[:3] for m, e in zip(masses, (light, heavy)))
    assert np.linalg.norm(tensor_to_array(light.get_pos()) - start) > 0.01
    assert_allclose(momentum, 0.0, tol=1e-4)


@pytest.mark.required
def test_link_spring_reset_and_capacity():
    scene, anchor, box = _hanging_scene(n_envs=2, max_link_springs=2)
    solver = scene.rigid_solver
    args = (anchor.base_link_idx, box.base_link_idx)
    assert solver.add_link_spring(*args, pos_a=(0.0, 0.0, 0.8), stiffness=100.0) == 0
    scene.step()

    # Resetting env 0 clears its spring and keeps env 1's, whose slot then stays taken
    scene.reset(envs_idx=[0])
    assert tensor_to_array(solver.get_link_springs()["active"][:, 0]).tolist() == [False, True]
    assert solver.add_link_spring(*args, pos_a=(0.0, 0.0, 0.8), stiffness=100.0) == 1
    with pytest.raises(gs.GenesisException, match="max_link_springs"):
        solver.add_link_spring(*args, pos_a=(0.0, 0.0, 0.8), stiffness=100.0)

    # A full reset empties every slot, and deleting a spring frees its slot
    scene.reset()
    assert not solver.get_link_springs()["active"].any()
    assert solver.add_link_spring(*args, pos_a=(0.0, 0.0, 0.8), stiffness=100.0) == 0
    solver.delete_link_spring(0)
    assert not solver.get_link_springs()["active"].any()
    assert solver.add_link_spring(*args, pos_a=(0.0, 0.0, 0.8), stiffness=100.0) == 0


@pytest.mark.required
def test_link_spring_rod_segment(tol):
    # The spring is explicit: on a 4 g segment, 50 N/m needs substeps of about 1 ms to stay well below the stability
    # limit h^2 k / m + 2 h c / m < 4, which a single 10 ms substep exceeds.
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=0.01, substeps=10),
        rigid_options=gs.options.RigidOptions(max_link_springs=1),
        show_viewer=False,
    )
    points = np.stack([np.linspace(0.0, 0.2, 5), np.zeros(5), np.full(5, 0.5)], axis=-1)
    rod = scene.add_entity(
        gs.morphs.Rod(points=points, radius=0.005, fixed=True),
        material=gs.materials.Rod(youngs_modulus=1e8, poissons_ratio=0.3),
    )
    holder = scene.add_entity(gs.morphs.Box(size=(0.02, 0.02, 0.02), pos=(0.2, 0.0, 0.6), fixed=True))
    scene.build(n_envs=2)
    solver = scene.rigid_solver
    tip = rod.links[-1]
    tip_end = (0.2, 0.0, 0.5)
    # The tip hangs on the holder in env 0, while env 1's spring starts beyond its failure separation
    solver.add_link_spring(
        holder.base_link_idx,
        tip.idx,
        pos_a=(0.2, 0.0, 0.53),
        pos_b=tip_end,
        stiffness=50.0,
        damping=0.5,
        failure_separation=np.array([0.1, 0.02]),
    )
    for _ in range(50):
        scene.step()
    springs = solver.get_link_springs()
    assert tensor_to_array(springs["released"][:, 0]).tolist() == [False, True]
    assert float(springs["separation"][0, 0]) < 0.03
    tip_z = tensor_to_array(tip.get_pos())[:, 2]
    # The spring pulls the tip up toward the holder, where the other env's tip only sags
    assert tip_z[0] > tip_z[1] + 1e-3
