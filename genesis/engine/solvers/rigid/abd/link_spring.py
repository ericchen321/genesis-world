"""
Link springs of the rigid solver: capped spring-dampers between a point of one link and a point of another.

A spring is evaluated at every substep, from the poses and velocities of that substep, and its force enters the forward
dynamics of the same substep through the external wrench of its two links, which the end of the substep clears. A
force applied once per step and held over its substeps acts on poses up to a step old, which limits how stiff a
coupling can be before it oscillates; evaluated per substep, the limit rises with the square of the substep count.

The force on the first link is k * d + c * (v_b - v_a), d going from its point to the point of the second link and v
being the velocities of the two points, its norm capped at the force cap, and the second link takes its opposite. Once
the points are further apart than the failure separation, the spring lets go for good, as an adhesive patch that
peels: it applies no force from that substep on, until it is deleted (see LinkSpringsState in rigid/data.py).
"""

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.constraint.data import ConstraintState
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo
from genesis.utils.data import eoa

from .misc import func_wakeup_island


@qd.func
def func_link_springs(
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Evaluate the link springs of the substep, and add their forces to the external wrench of their dyn_state.links.

    The first pass computes the force of each spring in each env, releasing those past their failure separation. The
    second pass adds the forces on each link in slot order, so that a link holding many springs sums them in the same
    order on every run, which atomics would not. The wrench is expressed about the root COM of the link and negated, as
    func_add_external_wrench stores it.
    """

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_s, i_b in qd.ndrange(
        *dyn_state.link_springs.active.shape, axes=qd.static(eoa(dyn_state.link_springs.active))
    ):
        force = qd.Vector.zero(gs.qd_float, 3)
        if dyn_state.link_springs.active[i_s, i_b] == 1 and dyn_state.link_springs.released[i_s, i_b] == 0:
            i_la = dyn_state.link_springs.link_a[i_s, i_b]
            i_lb = dyn_state.link_springs.link_b[i_s, i_b]
            is_evaluated = True
            if qd.static(rigid_config.use_hibernation):
                is_asleep_a = dyn_state.links.is_hibernated[i_la, i_b] != 0
                is_asleep_b = dyn_state.links.is_hibernated[i_lb, i_b] != 0
                if is_asleep_a and is_asleep_b:
                    # Neither side moves, so neither side needs the force
                    is_evaluated = False
                elif is_asleep_a or is_asleep_b:
                    i_l = i_la if is_asleep_a else i_lb
                    func_wakeup_island(
                        constraint_state.island.links_island_idx[i_l, i_b],
                        i_b,
                        dyn_state,
                        constraint_state,
                        dyn_info,
                        rigid_info,
                        rigid_config,
                    )
            if is_evaluated:
                pos_a = gu.qd_transform_by_trans_quat(
                    dyn_state.link_springs.anchor_a[i_s, i_b],
                    dyn_state.links.pos[i_la, i_b],
                    dyn_state.links.quat[i_la, i_b],
                )
                pos_b = gu.qd_transform_by_trans_quat(
                    dyn_state.link_springs.anchor_b[i_s, i_b],
                    dyn_state.links.pos[i_lb, i_b],
                    dyn_state.links.quat[i_lb, i_b],
                )
                delta = pos_b - pos_a
                separation = delta.norm()
                dyn_state.link_springs.pos_a[i_s, i_b] = pos_a
                dyn_state.link_springs.pos_b[i_s, i_b] = pos_b
                dyn_state.link_springs.separation[i_s, i_b] = separation
                if separation > dyn_state.link_springs.failure_separation[i_s, i_b]:
                    dyn_state.link_springs.released[i_s, i_b] = 1
                else:
                    vel_a = dyn_state.links.cd_vel[i_la, i_b] + dyn_state.links.cd_ang[i_la, i_b].cross(
                        pos_a - dyn_state.links.root_COM[i_la, i_b]
                    )
                    vel_b = dyn_state.links.cd_vel[i_lb, i_b] + dyn_state.links.cd_ang[i_lb, i_b].cross(
                        pos_b - dyn_state.links.root_COM[i_lb, i_b]
                    )
                    force = dyn_state.link_springs.stiffness[i_s, i_b] * delta + dyn_state.link_springs.damping[
                        i_s, i_b
                    ] * (vel_b - vel_a)
                    force_norm = force.norm()
                    force_cap = dyn_state.link_springs.force_cap[i_s, i_b]
                    if force_norm > force_cap:
                        force = force * (force_cap / force_norm)
        dyn_state.link_springs.force[i_s, i_b] = force

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_b in qd.ndrange(
        *dyn_state.links.cfrc_external_vel.shape, axes=qd.static(eoa(dyn_state.links.cfrc_external_vel))
    ):
        frc = qd.Vector.zero(gs.qd_float, 3)
        mom = qd.Vector.zero(gs.qd_float, 3)
        is_loaded = False
        for i_s in range(dyn_state.link_springs.active.shape[0]):
            if dyn_state.link_springs.active[i_s, i_b] == 1 and dyn_state.link_springs.released[i_s, i_b] == 0:
                force = dyn_state.link_springs.force[i_s, i_b]
                if dyn_state.link_springs.link_a[i_s, i_b] == i_l:
                    frc = frc + force
                    mom = mom + (dyn_state.link_springs.pos_a[i_s, i_b] - dyn_state.links.root_COM[i_l, i_b]).cross(
                        force
                    )
                    is_loaded = True
                if dyn_state.link_springs.link_b[i_s, i_b] == i_l:
                    frc = frc - force
                    mom = mom - (dyn_state.link_springs.pos_b[i_s, i_b] - dyn_state.links.root_COM[i_l, i_b]).cross(
                        force
                    )
                    is_loaded = True
        if is_loaded:
            dyn_state.links.cfrc_external_vel[i_l, i_b] = dyn_state.links.cfrc_external_vel[i_l, i_b] - frc
            dyn_state.links.cfrc_external_ang[i_l, i_b] = dyn_state.links.cfrc_external_ang[i_l, i_b] - mom


@qd.kernel(fastcache=True)
def kernel_add_link_spring(
    i_s: int,
    link_a: int,
    link_b: int,
    envs_idx: qd.types.ndarray(),
    pos_a: qd.types.ndarray(),
    pos_b: qd.types.ndarray(),
    params: qd.types.ndarray(),
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Put a spring in slot i_s of the selected envs, from link_a to link_b.

    Row i_b_ of pos_a and pos_b holds its world attachment points in env envs_idx[i_b_], stored in the frames of their
    links as they stand, and row i_b_ of params its stiffness, damping, force cap and failure separation.
    """
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        world_a = gs.qd_vec3([pos_a[i_b_, 0], pos_a[i_b_, 1], pos_a[i_b_, 2]])
        world_b = gs.qd_vec3([pos_b[i_b_, 0], pos_b[i_b_, 1], pos_b[i_b_, 2]])
        dyn_state.link_springs.anchor_a[i_s, i_b] = gu.qd_inv_transform_by_trans_quat(
            world_a, dyn_state.links.pos[link_a, i_b], dyn_state.links.quat[link_a, i_b]
        )
        dyn_state.link_springs.anchor_b[i_s, i_b] = gu.qd_inv_transform_by_trans_quat(
            world_b, dyn_state.links.pos[link_b, i_b], dyn_state.links.quat[link_b, i_b]
        )
        dyn_state.link_springs.link_a[i_s, i_b] = link_a
        dyn_state.link_springs.link_b[i_s, i_b] = link_b
        dyn_state.link_springs.stiffness[i_s, i_b] = params[i_b_, 0]
        dyn_state.link_springs.damping[i_s, i_b] = params[i_b_, 1]
        dyn_state.link_springs.force_cap[i_s, i_b] = params[i_b_, 2]
        dyn_state.link_springs.failure_separation[i_s, i_b] = params[i_b_, 3]
        dyn_state.link_springs.force[i_s, i_b] = qd.Vector.zero(gs.qd_float, 3)
        dyn_state.link_springs.separation[i_s, i_b] = (world_b - world_a).norm()
        dyn_state.link_springs.pos_a[i_s, i_b] = world_a
        dyn_state.link_springs.pos_b[i_s, i_b] = world_b
        dyn_state.link_springs.released[i_s, i_b] = 0
        dyn_state.link_springs.active[i_s, i_b] = 1
        if qd.static(rigid_config.use_hibernation):
            for i_l in qd.static(range(2)):
                i_link = link_a if i_l == 0 else link_b
                func_wakeup_island(
                    constraint_state.island.links_island_idx[i_link, i_b],
                    i_b,
                    dyn_state,
                    constraint_state,
                    dyn_info,
                    rigid_info,
                    rigid_config,
                )


@qd.kernel(fastcache=True)
def kernel_delete_link_spring(
    i_s: int,
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    constraint_state: ConstraintState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Empty slot i_s of the selected envs."""
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        if qd.static(rigid_config.use_hibernation):
            if dyn_state.link_springs.active[i_s, i_b] == 1:
                for i_l in qd.static(range(2)):
                    i_link = (
                        dyn_state.link_springs.link_a[i_s, i_b] if i_l == 0 else dyn_state.link_springs.link_b[i_s, i_b]
                    )
                    func_wakeup_island(
                        constraint_state.island.links_island_idx[i_link, i_b],
                        i_b,
                        dyn_state,
                        constraint_state,
                        dyn_info,
                        rigid_info,
                        rigid_config,
                    )
        dyn_state.link_springs.active[i_s, i_b] = 0
        dyn_state.link_springs.released[i_s, i_b] = 0
        dyn_state.link_springs.force[i_s, i_b] = qd.Vector.zero(gs.qd_float, 3)
