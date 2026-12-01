"""
Elastic rod joints of the rigid solver, the joints between consecutive links of a discrete Cosserat rod.

Their bend and twist strains derive a passive force, and a term added to the mass matrix integrates that force
implicitly (see RodJointsInfo in rigid/data.py).
"""

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo
from genesis.utils.data import eoa

from .misc import func_add_safe_backward, func_is_mass_mat_assembled


@qd.func
def func_rod_strain(quat_rel: qd.types.vector(4), curvature_max: float, EPS: float):
    """Compute the bend and twist strains of a rod joint, and their derivative with respect to its dof velocities.

    The links of a rod run along their local z-axis. Both strains are measured in the frame of the parent link, of
    tangent t0 and normal m0, as in the discrete Cosserat rod of Newton. The bend is the x and y coordinates of the
    curvature binormal 2 * (t0 x t1) / (1 + t0 . t1) of the parent and child tangents, whose norm 2 * tan(theta / 2) for
    a bend angle theta saturates at 'curvature_max'. The twist is the angle about the child tangent t1 from the parent
    normal, carried onto t1 by the rotation of least angle, to the child normal m1.

    Parameters
    ----------
    quat_rel : qd.types.vector(4)
        The orientation of the child link in the frame of the parent link.
    curvature_max : float
        The norm the curvature binormal saturates at.
    EPS : float
        The tolerance under which the joint counts as folded back onto itself, 1 + t0 . t1 vanishing.

    Returns
    -------
    strain : qd.types.vector(3)
        The bend along the parent x and y axes, and the twist.
    strain_jac : qd.types.matrix(3, 3)
        The derivative of the strains with respect to the angular velocity of the child link relative to the parent,
        expressed in the child frame, which are the velocities of the dofs of a spherical joint.
    """
    R = gu.qd_quat_to_R(quat_rel, EPS)
    identity = qd.Matrix.identity(gs.qd_float, 3)
    t0 = qd.Vector([0.0, 0.0, 1.0], dt=gs.qd_float)
    m0 = qd.Vector([1.0, 0.0, 0.0], dt=gs.qd_float)
    t1 = qd.Vector([R[0, 2], R[1, 2], R[2, 2]], dt=gs.qd_float)
    m1 = qd.Vector([R[0, 0], R[1, 0], R[2, 0]], dt=gs.qd_float)
    cos_bend = t1[2]
    denom = 1.0 + qd.math.clamp(cos_bend, -1.0, 1.0)
    tangents_cross = t0.cross(t1)

    # The curvature binormal and its derivative with respect to a rotation of the child, in the parent frame. A fold
    # leaves the cross product of the tangents to rounding, so the binormal takes the cap along the parent normal, a
    # direction it has no derivative along.
    kb = curvature_max * m0
    dkb = qd.Matrix.zero(gs.qd_float, 3, 3)
    if denom > EPS or tangents_cross.dot(tangents_cross) > EPS:
        denom_safe = qd.max(denom, EPS)
        kb = (2.0 / denom_safe) * tangents_cross
        dkb = (2.0 / denom_safe) * (cos_bend * identity - t1.outer_product(t0))
        if denom > EPS:
            dkb = dkb + (2.0 / (denom * denom)) * tangents_cross.outer_product(tangents_cross)
        kb_norm = kb.norm()
        if kb_norm > curvature_max:
            kb_dir = kb / kb_norm
            dkb = (curvature_max / kb_norm) * (identity - kb_dir.outer_product(kb_dir)) @ dkb
            kb = curvature_max * kb_dir

    # The parent normal carried onto the child tangent, in closed form away from a fold and by the explicit rotation of
    # least angle at one, about the parent normal when the tangents are exactly opposite
    tangents_sum = t0 + t1
    normal_scale = m0.dot(t1) / qd.max(denom, EPS)
    m0_transported = m0 - normal_scale * tangents_sum
    if denom <= EPS:
        sin_bend = tangents_cross.norm()
        m0_transported = m0
        if sin_bend > EPS:
            axis = tangents_cross / sin_bend
            angle = qd.atan2(sin_bend, cos_bend)
            m0_transported = (
                qd.cos(angle) * m0 + qd.sin(angle) * axis.cross(m0) + (1.0 - qd.cos(angle)) * axis.dot(m0) * axis
            )
    m0_transported_norm = m0_transported.norm()
    m0_carried = m0
    if m0_transported_norm > EPS:
        m0_carried = m0_transported / m0_transported_norm
    twist_sin = t1.dot(m0_carried.cross(m1))
    twist_cos = m0_carried.dot(m1)
    twist = qd.atan2(twist_sin, twist_cos)

    # The derivative of the twist, exact up to a fold, where a spin about the child tangent alone remains defined. Every
    # term is linear in the rotation w of the child: d(t1) = w x t1 and d(m1) = w x m1.
    dtwist = t1
    if denom > EPS:
        dscale = (t1.cross(m0) * denom - m0.dot(t1) * t1.cross(t0)) / (denom * denom)
        dm0_transported = -tangents_sum.outer_product(dscale) + normal_scale * gu.qd_vec_to_skew(t1)
        dm0_carried = qd.Matrix.zero(gs.qd_float, 3, 3)
        if m0_transported_norm > EPS:
            dm0_carried = (identity - m0_carried.outer_product(m0_carried)) @ dm0_transported / m0_transported_norm
        dtwist_sin = (
            t1.cross(m0_carried.cross(m1)) + dm0_carried.transpose() @ m1.cross(t1) + m1.cross(t1.cross(m0_carried))
        )
        dtwist_cos = dm0_carried.transpose() @ m1 + m1.cross(m0_carried)
        twist_norm_sq = qd.max(twist_sin * twist_sin + twist_cos * twist_cos, EPS)
        dtwist = (twist_cos * dtwist_sin - twist_sin * dtwist_cos) / twist_norm_sq

    strain = qd.Vector([kb[0], kb[1], twist], dt=gs.qd_float)
    strain_jac_parent = qd.Matrix.zero(gs.qd_float, 3, 3)
    for k in qd.static(range(3)):
        strain_jac_parent[0, k] = dkb[0, k]
        strain_jac_parent[1, k] = dkb[1, k]
        strain_jac_parent[2, k] = dtwist[k]
    # The relative angular velocity in the parent frame is R times the dof velocities, expressed in the child frame
    return strain, strain_jac_parent @ R


@qd.func
def func_rod_quat_rel(i_r: int, i_b: int, dyn_state: DynState, dyn_info: DynInfo, rigid_config: qd.template()):
    """Compute the orientation of the child link of a rod joint in the frame of its parent link."""
    i_l = dyn_info.rod_joints.link_idx[i_r]
    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    i_p = dyn_info.links.parent_idx[I_l]
    return gu.qd_transform_quat_by_quat(dyn_state.links.quat[i_l, i_b], gu.qd_inv_quat(dyn_state.links.quat[i_p, i_b]))


@qd.func
def func_update_rod_strains(dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()):
    """Store the deviation of the strains of every rod joint from their rest values, and their Jacobian.

    The poses of the links must hold the configuration. The twist deviation is wrapped into [-pi, pi], one turn per
    joint being the most a rest and a current twist angle differ by.
    """
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_r, i_b in qd.ndrange(*dyn_state.rod_joints.strain.shape, axes=qd.static(eoa(dyn_state.rod_joints.strain))):
        quat_rel = func_rod_quat_rel(i_r, i_b, dyn_state, dyn_info, rigid_config)
        strain, strain_jac = func_rod_strain(quat_rel, dyn_info.rod_joints.curvature_max[None], rigid_info.EPS[None])
        strain = strain - dyn_info.rod_joints.rest_strain[i_r]
        if strain[2] > qd.math.pi:
            strain[2] = strain[2] - 2.0 * qd.math.pi
        elif strain[2] < -qd.math.pi:
            strain[2] = strain[2] + 2.0 * qd.math.pi
        dyn_state.rod_joints.strain[i_r, i_b] = strain
        dyn_state.rod_joints.strain_jac[i_r, i_b] = strain_jac


@qd.func
def func_rod_passive_force(
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    is_backward: qd.template(),
):
    """Add the elastic and the damping force of every rod joint to the passive force of its dofs.

    The elastic energy is 1/2 * k * s^2 and the damping force -d * ds/dt for each strain deviation s (see
    func_update_rod_strains), mapped to the dofs through the Jacobian J of the strains. The spring force is taken at
    the end of the substep to first order, -J^T K (s + h J v), which together with the term func_rod_mass_mat_add adds
    to the mass matrix integrates the spring backward in time: an explicit spring diverges on the stiff twist of thin
    links.
    """
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_r, i_b in qd.ndrange(*dyn_state.rod_joints.strain.shape, axes=qd.static(eoa(dyn_state.rod_joints.strain))):
        i_l = dyn_info.rod_joints.link_idx[i_r]
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        dof_start = dyn_info.links.dof_start[I_l]
        is_awake = True
        if qd.static(rigid_config.use_hibernation):
            is_awake = not dyn_state.dofs.is_hibernated[dof_start, i_b]
        if is_awake:
            strain_jac = dyn_state.rod_joints.strain_jac[i_r, i_b]
            vel = qd.Vector([dyn_state.dofs.vel[dof_start + k, i_b] for k in qd.static(range(3))], dt=gs.qd_float)
            strain_rate = strain_jac @ vel
            strain_end = dyn_state.rod_joints.strain[i_r, i_b] + rigid_info.substep_dt[None] * strain_rate
            stress = dyn_info.rod_joints.stiffness[i_r] * strain_end + dyn_info.rod_joints.damping[i_r] * strain_rate
            force = -strain_jac.transpose() @ stress
            for k in qd.static(range(3)):
                func_add_safe_backward([dof_start + k, i_b], force[k], dyn_state.dofs.qf_passive, is_backward)


@qd.func
def func_rod_mass_mat_add(dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()):
    """Add J^T (h D + h^2 K) J of every rod joint to the mass block of its dofs.

    It is the implicit counterpart of the force func_rod_passive_force takes at the end of the substep, in the
    Gauss-Newton approximation that leaves out the derivative of J.
    """
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_r, i_b in qd.ndrange(*dyn_state.rod_joints.strain.shape, axes=qd.static(eoa(dyn_state.rod_joints.strain))):
        i_l = dyn_info.rod_joints.link_idx[i_r]
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        dof_start = dyn_info.links.dof_start[I_l]
        is_awake = True
        if qd.static(rigid_config.use_hibernation):
            is_awake = not dyn_state.dofs.is_hibernated[dof_start, i_b]
        if func_is_mass_mat_assembled(i_b, is_awake, rigid_info, rigid_config):
            h = rigid_info.substep_dt[None]
            strain_jac = dyn_state.rod_joints.strain_jac[i_r, i_b]
            weights = h * dyn_info.rod_joints.damping[i_r] + h * h * dyn_info.rod_joints.stiffness[i_r]
            for a in qd.static(range(3)):
                for b in qd.static(range(3)):
                    val = gs.qd_float(0.0)
                    for k in qd.static(range(3)):
                        val = val + strain_jac[k, a] * weights[k] * strain_jac[k, b]
                    rigid_info.mass_mat[dof_start + a, dof_start + b, i_b] = (
                        rigid_info.mass_mat[dof_start + a, dof_start + b, i_b] + val
                    )


@qd.kernel(fastcache=True)
def kernel_init_rod_rest_strains(
    dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Store the strains of every rod joint in the configuration the links stand at in env 0 as its rest strains."""
    for i_r in range(dyn_info.rod_joints.rest_strain.shape[0]):
        quat_rel = func_rod_quat_rel(i_r, 0, dyn_state, dyn_info, rigid_config)
        strain, _ = func_rod_strain(quat_rel, dyn_info.rod_joints.curvature_max[None], rigid_info.EPS[None])
        dyn_info.rod_joints.rest_strain[i_r] = strain


@qd.kernel(fastcache=True)
def kernel_update_rod_strains(
    dyn_state: DynState, dyn_info: DynInfo, rigid_info: RigidInfo, rigid_config: qd.template()
):
    """Update the strain deviations of every rod joint from the poses of the links (see func_update_rod_strains)."""
    func_update_rod_strains(dyn_state, dyn_info, rigid_info, rigid_config)
