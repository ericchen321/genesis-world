"""Three zigzag cables of increasing stiffness, each spun at one end, carry their twist through 90-degree corners.

Each cable is a discrete Cosserat rod (see 'gs.morphs.Rod') of 64 segments resting on the ground, routed along four
1.6 m legs that turn by a right angle, a zigzag that is also its rest shape. The bend and twist stiffness of its joints
grows tenfold from one cable to the next. The first segment of each cable spins about its own axis at a constant rate
while its middle stays in place, the rest of the cable being free. The twist travels through the corners, further along
the stiffer cables. The softest cable buckles and coils on itself, while the stiffer ones wind up until they flip over
almost as a whole, once per turn of their first segment.
"""

import argparse
import os

import numpy as np

import genesis as gs


DT = 1.0 / 60.0
N_SEGMENTS = 64
SEGMENT_LENGTH = 0.1
RADIUS = 0.02
# Bend and twist stiffness of the joints of each cable, in N*m/rad, damped at a hundredth of it in N*m*s/rad
CABLES_STIFFNESS = (1e2, 1e3, 1e4)
CABLE_SPACING = 3.0
FRICTION = 0.5
# Spin rate of the first segment of each cable about its own axis, in rad/s
SPIN_RATE = 0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seconds", type=float, default=60.0, help="Simulated duration in seconds")
    parser.add_argument("-v", "--vis", action="store_true", help="Show the interactive viewer")
    parser.add_argument("-g", "--gpu", action="store_true", help="Run on GPU instead of CPU")
    parser.add_argument("-r", "--record", action="store_true", help="Record the scene to 'out/cable_twist.mp4'")
    args = parser.parse_args()
    horizon = 5 if "PYTEST_VERSION" in os.environ else round(args.seconds / DT)

    gs.init(backend=gs.gpu if args.gpu else gs.cpu)

    camera_pos = (10.0, 0.0, 2.0)
    camera_lookat = (0.0, 0.0, 2.0)
    camera_fov = 45.0

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            # The stiffest cable whips its far end against the ground. With fewer substeps, a segment travels more
            # than its radius between two collision checks, and the contact is only detected deep into the ground.
            substeps=20,
        ),
        rigid_options=gs.options.RigidOptions(
            # The mass matrix of a long bent cable spans the inertia of the whole cable down to the spin of a single
            # segment, a condition number past what a single-precision Cholesky factor resolves, so the Newton solver
            # breaks down where the conjugate gradient, which never factors it, converges
            constraint_solver=gs.constraint_solver.CG,
            # Every segment touches the ground, and a coiling cable touches itself all along the coil
            max_collision_pairs=4096,
            # As stiff as the substep allows, so that a fast impact rebounds before sinking into the ground
            constraint_timeconst=None,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=camera_pos,
            camera_lookat=camera_lookat,
            camera_fov=camera_fov,
        ),
        show_viewer=args.vis,
    )

    # The friction of a contact is the largest of both geoms, so the ground takes that of the cables
    scene.add_entity(
        morph=gs.morphs.Plane(),
        material=gs.materials.Rigid(
            friction=FRICTION,
        ),
    )

    # Four legs of equal length heading along +y, +x, -y and +x
    legs_dir = np.array(((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)))
    segments_vec = SEGMENT_LENGTH * np.repeat(legs_dir, N_SEGMENTS // 4, axis=0)
    points = np.concatenate((np.zeros((1, 3)), np.cumsum(segments_vec, axis=0)))
    cables = []
    for i_cable, stiffness in enumerate(CABLES_STIFFNESS):
        # The cables lie on the ground side by side, centered on the origin
        y_start = (i_cable - 0.5 * (len(CABLES_STIFFNESS) - 1)) * CABLE_SPACING
        cable = scene.add_entity(
            morph=gs.morphs.Rod(
                pos=(-0.25 * N_SEGMENTS * SEGMENT_LENGTH, y_start, RADIUS),
                points=points,
                radius=RADIUS,
            ),
            material=gs.materials.Rod(
                friction=FRICTION,
                bend_stiffness=stiffness,
                twist_stiffness=stiffness,
                bend_damping=1e-2 * stiffness,
                twist_damping=1e-2 * stiffness,
            ),
            surface=gs.surfaces.Rough(
                color=(0.3, 0.65, 0.9),
            ),
        )
        cables.append(cable)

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

    # The free joint of the first segment holds its middle still and spins it about its own axis, its local z-axis,
    # whatever the load of the cable: the gain dwarfs the inertia of the whole cable, and acts implicitly. A weld to a
    # driven hinge would let the segment slip under the load, the softness of the weld scaling with its light inertia.
    for cable in cables:
        cable.set_dofs_kv(1e7, dofs_idx_local=range(6))
        cable.control_dofs_velocity((0.0, 0.0, 0.0, 0.0, 0.0, SPIN_RATE), dofs_idx_local=range(6))

    if camera is not None:
        camera.start_recording(save_to_filename="out/cable_twist.mp4", fps=60)
    for _ in range(horizon):
        scene.step()
    if camera is not None:
        camera.stop_recording()


if __name__ == "__main__":
    main()
