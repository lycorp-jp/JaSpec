"""JaSpec-LID: local intrinsic dimension from the singular values of the
Jacobian of a generative ODE vector field.

Typical use with a diffusion model ``sde`` and points ``x`` of shape
``(N, D)``::

    import jaspec_lid as jl

    field = jl.probability_flow_field(sde)
    sv = jl.singular_values(field, x, t=0.01, batch_size=64)
    lid = jl.hard_count(sv, thresholds=[2.0])[:, 0]

See ``examples/minimal_example.py`` for the time and threshold selection.
"""

from .exact import hard_count, singular_values
from .fields import VectorField, probability_flow_field, velocity_field
from .jacobian import full_jacobian, jtj_matvec, jvp, math_attention, vjp
from .selection import (
    exact_curves,
    oracle_operating_point,
    select_operating_point,
    slq_curves,
    threshold_grid,
)
from .slq import (
    LanczosArtifact,
    hill_count,
    lanczos_jtj,
    lanczos_psd_audit,
    ritz_nodes_and_weights,
    step_count,
)

__version__ = "0.1.0"

__all__ = [
    "LanczosArtifact",
    "VectorField",
    "exact_curves",
    "full_jacobian",
    "hard_count",
    "hill_count",
    "jtj_matvec",
    "jvp",
    "lanczos_jtj",
    "lanczos_psd_audit",
    "math_attention",
    "oracle_operating_point",
    "probability_flow_field",
    "ritz_nodes_and_weights",
    "select_operating_point",
    "singular_values",
    "slq_curves",
    "step_count",
    "threshold_grid",
    "velocity_field",
    "vjp",
]
