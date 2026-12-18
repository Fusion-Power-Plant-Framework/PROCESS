"""
Calculate plasma elongation and radial and vertical coordinates for the geometry
of the plasma
"""

from dataclasses import dataclass

import jax.numpy as jnp

from process.data_structure.physics_variables import DivertorNumberModels
from process.models.physics.plasma_geometry import PlasmaShapeModelType


@dataclass
class PlasmaGeometry:
    """Holds radial and vertical coordinates for the geometry of a plasma"""

    rs: jnp.ndarray
    """radial plasma coordinates"""
    zs: jnp.ndarray
    """vertical plasma coordinates"""
    kappa: float
    """plasma separatrix elongation"""


def _double_arc_parameters(
    rmajor: float, rminor: float, triang: float, kappa: float
) -> tuple[float, float, float, float, float, float, float, float]:
    """Compute the inner and outer circle parameters of the double-arc plasma shape.

    Parameters
    ----------
    rmajor :
        Plasma major radius [m].
    rminor :
        Plasma minor radius [m].
    triang :
        Plasma triangularity at separatrix [dimensionless].
    kappa :
        Plasma elongation at separatrix [dimensionless].

    Returns
    -------
    (x1, x2, r1, r2, theta1, theta2, inang, outang)
        Inner/outer circle centre offsets [m], circle radii [m], arcsine
        angle bounds [rad] and angle-range scaling factors [dimensionless].
    """
    x1 = (2.0 * rmajor * (1.0 + triang) - rminor * (triang**2 + kappa**2 - 1.0)) / (
        2.0 * (1.0 + triang)
    )
    x2 = (2.0 * rmajor * (triang - 1.0) - rminor * (triang**2 + kappa**2 - 1.0)) / (
        2.0 * (triang - 1.0)
    )
    r1 = 0.5 * jnp.sqrt(
        (rminor**2 * ((triang + 1.0) ** 2 + kappa**2) ** 2) / ((triang + 1.0) ** 2)
    )
    r2 = 0.5 * jnp.sqrt(
        (rminor**2 * ((triang - 1.0) ** 2 + kappa**2) ** 2) / ((triang - 1.0) ** 2)
    )
    theta1 = jnp.arcsin((kappa * rminor) / r1)
    theta2 = jnp.arcsin((kappa * rminor) / r2)
    inang = 1.0 / r1
    outang = 1.5 / r2
    return x1, x2, r1, r2, theta1, theta2, inang, outang


def _double_arc_outline(
    x1: float,
    x2: float,
    r1: float,
    r2: float,
    angs1: tuple[float, float],
    angs2: tuple[float, float],
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute the radial and vertical coordinates of the two plasma arcs.

    Parameters
    ----------
    x1, x2 :
        Inner and outer circle centre offsets [m].
    r1, r2 :
        Inner and outer circle radii [m].
    angs1 :
        (start, stop) inner arc angle range endpoints [rad], endpoint
        included.
    angs2 :
        (start, stop) outer arc angle range endpoints [rad], endpoint
        included.

    Returns
    -------
    (xs1, ys1, xs2, ys2)
        Radial and vertical coordinate arrays of the inner and outer arcs,
        each of shape (500,) and dtype float64 [m].
    """
    angs1_grid = jnp.linspace(angs1[0], angs1[1], 500, endpoint=True)
    angs2_grid = jnp.linspace(angs2[0], angs2[1], 500, endpoint=True)

    xs1 = -(r1 * jnp.cos(angs1_grid) - x1)
    ys1 = r1 * jnp.sin(angs1_grid)
    xs2 = -(r2 * jnp.cos(angs2_grid) - x2)
    ys2 = r2 * jnp.sin(angs2_grid)
    return xs1, ys1, xs2, ys2


def _sauter_outline(
    rmajor: float, rminor: float, triang: float, kappa: float, square: float
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute the Sauter plasma-shape radial and vertical coordinates.

    Parameters
    ----------
    rmajor :
        Plasma major radius [m].
    rminor :
        Plasma minor radius [m].
    triang :
        Plasma triangularity at separatrix [dimensionless].
    kappa :
        Plasma elongation at separatrix [dimensionless].
    square :
        Square term for Sauter plasma shape [dimensionless].

    Returns
    -------
    (rs, zs)
        Radial and vertical coordinate arrays of shape (256,) and dtype
        float64 [m].
    """
    x = jnp.linspace(-jnp.pi, jnp.pi, 256)

    # Sauter
    rs = rmajor + rminor * jnp.cos(x + triang * jnp.sin(x) - square * jnp.sin(2 * x))
    zs = kappa * rminor * jnp.sin(x + square * jnp.sin(2 * x))
    return rs, zs


def plasma_geometry(
    rmajor: float,
    rminor: float,
    triang: float,
    kappa: float,
    i_single_null: int,
    i_plasma_shape: int,
    square: float,
) -> PlasmaGeometry | None:
    """Calculates radial and vertical distances and plasma elongation for the geometry
    of the plasma.

    This function computes the radial and vertical coordinates of the plasma boundary,
    as well as the plasma elongation,
    based on the given major radius, minor radius, triangularity, and elongation at 95%
    of the plasma surface.
    It also considers whether the plasma configuration is single null or double null.

    Parameters
    ----------
    rmajor :
        Plasma major radius.
    rminor :
        Plasma minor radius.
    triang :
        Plasma triangularity at separatrix.
    kappa :
        Plasma elongation at separatrix.
    i_single_null :
        Switch for single null (1) or double null (0) plasma configuration.
    i_plasma_shape :
        Switch for plasma shape (0 for double arc, 1 for Sauter).
    square :
        Square term for Sauter plasma shape.

    Returns
    -------
    :
        A dataclass containing the plasma elongation and the radial and vertical
        coordinates of the plasma.
    """
    # Original PROCESS double arc plasma shape
    if i_plasma_shape == PlasmaShapeModelType.PROCESS_ORIGINAL:
        (x1, x2, r1, r2, theta1, theta2, inang, outang) = _double_arc_parameters(
            rmajor, rminor, triang, kappa
        )
        match DivertorNumberModels(i_single_null):
            case DivertorNumberModels.DOUBLE_NULL:
                angs1 = (-(inang + theta1) + jnp.pi, (inang + theta1) + jnp.pi)
                angs2 = (-(outang + theta2), (outang + theta2))
            case DivertorNumberModels.SINGLE_NULL:
                angs1 = (-theta1 + jnp.pi, (inang + theta1) + jnp.pi)
                angs2 = (-(outang + theta2), theta2)

        xs1, ys1, xs2, ys2 = _double_arc_outline(x1, x2, r1, r2, angs1, angs2)

        rs = [xs1, xs2]
        zs = [ys1, ys2]

        return PlasmaGeometry(rs=rs, zs=zs, kappa=kappa)

    # Sauter plasma shape
    if i_plasma_shape == PlasmaShapeModelType.SAUTER:
        rs, zs = _sauter_outline(rmajor, rminor, triang, kappa, square)
        return PlasmaGeometry(rs=rs, zs=zs, kappa=kappa)

    # Explicit return statement at the end of the function
    return None
