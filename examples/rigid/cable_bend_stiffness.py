"""Three cantilever cables of increasing bend stiffness deflect under the same tip force.

The cables lie side by side along +x, each a rod of capsule segments whose first segment is welded to the world. Gravity
is off and a force along -z pulls on the last segment of each cable, ramped up linearly and then held until the cables
settle. At small angles the joints of a rod bend as linear springs, so the deflection of the tip times the bend
stiffness comes out the same for the three cables. Their twist stiffness differs from the bend one, and the pure bending
load leaves it idle. The tip also keeps its lateral position, and its shortening along the cable stays geometric.
"""

import argparse
import os

import numpy as np

import genesis as gs
import genesis.utils.geom as gu
from genesis.utils.misc import tensor_to_array


FPS = 60
N_SEGMENTS = 16
SEGMENT_LENGTH = 0.1
CABLE_RADIUS = 0.01
CABLES_BEND_STIFFNESS = (100.0, 300.0, 900.0)
CABLES_SPACING = 0.4
TIP_FORCE = 0.5
# The force ramps up slowly and is then held long enough for the heavily damped cables to settle
RAMP_TIME = 2.0
HOLD_TIME = 6.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Show the interactive viewer")
    parser.add_argument("-g", "--gpu", action="store_true", help="Run on GPU instead of CPU")
    parser.add_argument(
        "-r", "--record", action="store_true", help="Record the scene to 'out/cable_bend_stiffness.mp4'"
    )
    args = parser.parse_args()

    gs.init(backend=gs.gpu if args.gpu else gs.cpu)

    cable_length = N_SEGMENTS * SEGMENT_LENGTH
    camera_pos = (0.5 * cable_length, -3.1, 0.85)
    camera_lookat = (0.5 * cable_length, 0.0, -0.02)
    camera_fov = 32.0

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1.0 / FPS,
            substeps=10,
            gravity=(0.0, 0.0, 0.0),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=camera_pos,
            camera_lookat=camera_lookat,
            camera_fov=camera_fov,
        ),
        show_viewer=args.vis,
    )

    points = np.zeros((N_SEGMENTS + 1, 3))
    points[:, 0] = np.arange(N_SEGMENTS + 1) * SEGMENT_LENGTH
    cables_pos = np.zeros((len(CABLES_BEND_STIFFNESS), 3))
    cables_pos[:, 1] = (np.arange(len(CABLES_BEND_STIFFNESS)) - 0.5 * (len(CABLES_BEND_STIFFNESS) - 1)) * CABLES_SPACING
    cables = []
    for cable_pos, bend_stiffness in zip(cables_pos, CABLES_BEND_STIFFNESS):
        cable = scene.add_entity(
            morph=gs.morphs.Rod(
                pos=cable_pos,
                points=points,
                radius=CABLE_RADIUS,
                fixed=True,
            ),
            material=gs.materials.Rod(
                bend_stiffness=bend_stiffness,
                twist_stiffness=0.77 * bend_stiffness,
                bend_damping=bend_stiffness,
                twist_damping=0.77 * bend_stiffness,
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

    if camera is not None:
        camera.start_recording(save_to_filename="out/cable_bend_stiffness.mp4", fps=FPS)
    n_steps = round((RAMP_TIME + HOLD_TIME) * FPS) + 30 if "PYTEST_VERSION" not in os.environ else 5
    for i_step in range(n_steps):
        force = TIP_FORCE * min(i_step / (RAMP_TIME * FPS), 1.0)
        # The wrench lasts one step, so it is applied again before each one
        for cable in cables:
            cable.apply_links_external_wrench(force=(0.0, 0.0, -force), links_idx_local=N_SEGMENTS - 1)
        scene.step()
    if camera is not None:
        camera.stop_recording()

    for cable, cable_pos, bend_stiffness in zip(cables, cables_pos, CABLES_BEND_STIFFNESS):
        # The tip is read at the joint the last segment hangs from, half a segment behind the origin of its link
        tip_R = gu.quat_to_R(cable.get_links_quat(links_idx_local=N_SEGMENTS - 1))
        tip_pos = cable.get_links_pos(links_idx_local=N_SEGMENTS - 1) - 0.5 * SEGMENT_LENGTH * tip_R[..., 2]
        tip_disp = tensor_to_array(tip_pos[..., 0, :]) - (cable_pos + points[-2])
        gs.logger.info(
            f"Bend stiffness {bend_stiffness:.0f} N*m/rad: deflection {1e3 * -tip_disp[2]:.3f} mm, "
            f"deflection * stiffness {-tip_disp[2] * bend_stiffness:.4f} N*m^2/rad, "
            f"tip shift {1e3 * tip_disp[0]:+.3f} mm along the cable and {1e3 * tip_disp[1]:+.4f} mm across it."
        )


if __name__ == "__main__":
    main()
