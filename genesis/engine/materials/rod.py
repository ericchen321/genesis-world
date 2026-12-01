from typing import Any

import genesis as gs
from genesis.typing import NonNegativeFloat, PositiveFloat, ValidFloat

from .rigid import Rigid


class Rod(Rigid):
    """
    The material of a rod (see ``gs.morphs.Rod``): a rigid material whose segments resist bending and twisting.

    The rod is a discrete Cosserat rod that keeps its length. Each joint between two segments stores an elastic energy
    in its bend, the curvature 2 * tan(theta / 2) of a bend angle theta, and in its twist angle, measured from the rest
    shape. The stiffness either comes from the elastic moduli of the material, scaled by the length of the segments a
    joint joins so that the rod bends alike whatever its segmentation, or is given per joint, the direct choice to tune
    a given segmentation. The damping is given per joint either way. A segment weighs the cylinder its section sweeps
    along it, the rounded ends of its collision capsule overlapping those of its neighbors.

    Parameters
    ----------
    rho : float, optional
        The density of the material in kg/m^3, which gives the mass of the segments. Default is 1000.
    youngs_modulus : float, optional
        The Young's modulus E in Pa, giving the bending stiffness E * pi * r^4 / 4 of the section of radius r. It takes
        exactly one of 'poissons_ratio' and 'shear_modulus' for the twisting stiffness. Mutually exclusive with
        'bend_stiffness' and 'twist_stiffness'. Default is None.
    poissons_ratio : float, optional
        The Poisson's ratio nu, giving the shear modulus E / (2 * (1 + nu)). Default is None.
    shear_modulus : float, optional
        The shear modulus G in Pa, giving the twisting stiffness G * pi * r^4 / 2 of the section. Default is None.
    bend_stiffness : float, optional
        The bending stiffness of each joint in N*m/rad, given along with 'twist_stiffness'. Default is None.
    twist_stiffness : float, optional
        The twisting stiffness of each joint in N*m/rad, given along with 'bend_stiffness'. Default is None.
    bend_damping : float, optional
        The damping of the bending rate of each joint in N*m*s/rad. It settles oscillations faster at the cost of a
        slower, more viscous motion. Default is 0.
    twist_damping : float, optional
        The damping of the twisting rate of each joint in N*m*s/rad, with the same tradeoff. Default is 0.

    The other parameters are those of ``gs.materials.Rigid``.
    """

    rho: PositiveFloat = 1000.0
    youngs_modulus: PositiveFloat | None = None
    poissons_ratio: ValidFloat | None = None
    shear_modulus: PositiveFloat | None = None
    bend_stiffness: NonNegativeFloat | None = None
    twist_stiffness: NonNegativeFloat | None = None
    bend_damping: NonNegativeFloat = 0.0
    twist_damping: NonNegativeFloat = 0.0

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        is_moduli_given = self.youngs_modulus is not None
        is_stiffness_given = self.bend_stiffness is not None or self.twist_stiffness is not None
        if is_moduli_given == is_stiffness_given:
            gs.raise_exception(
                "A rod material takes either 'youngs_modulus' or 'bend_stiffness' and 'twist_stiffness'."
            )
        n_shear_parameters = (self.poissons_ratio is not None) + (self.shear_modulus is not None)
        if n_shear_parameters != (1 if is_moduli_given else 0):
            gs.raise_exception("'youngs_modulus' goes with exactly one of 'poissons_ratio' and 'shear_modulus'.")
        if is_stiffness_given and (self.bend_stiffness is None or self.twist_stiffness is None):
            gs.raise_exception("'bend_stiffness' and 'twist_stiffness' are given together.")
        if self.poissons_ratio is not None and not -1.0 < self.poissons_ratio < 0.5:
            gs.raise_exception("'poissons_ratio' must lie in (-1, 0.5).")
