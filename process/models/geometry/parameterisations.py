"""
Module to hold geometry parameterisation dataclasses common to multiple reactor
components
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp


@jax.tree_util.register_dataclass
@dataclass
class RectangleGeometry:
    """Holds data for rectangular geometries"""

    anchor_x: float
    """rectangle x coordinate anchor point"""
    anchor_z: float
    """rectangle z coordinate anchor point"""
    width: float
    """rectangle width"""
    height: float
    """rectangle height"""


@jax.tree_util.register_dataclass
@dataclass
class ArbitraryGeometry:
    """Holds radial and vertical coordinates for arbitrary reactor component shapes

    Example: a triangular shaped component with vertices [(0,0), (1,0), (0,1)]
    would be represented by ArbitraryGeometry(rs=[0,1,0], zs=[0,0,1])
    """

    rs: jnp.ndarray
    """outboard and inboard radial coordinates"""
    zs: jnp.ndarray
    """outboard and inboard vertical coordinates"""
