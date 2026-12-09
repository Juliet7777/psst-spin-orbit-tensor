"""Parent-Symmetry Spin-Orbit Tensor (PSST) framework.

Reference:
    Z. Zhang, D. Liang, Z. Pan, R. Song, and R. Zhao,
    "From Atomic Distortions to Spin Textures: A Parent-Symmetry Spin-Orbit Tensor Framework"
    (2026).
"""

from .projectors import (
    verify_g32_projector,
    verify_oh_projector,
    verify_d3d_projectors,
)
from .perovskite_2d import (
    load_cs2pbx4_parameters,
    read_aims_geometry,
    predict_structure_2d_perovskite,
)
from .bilayer import (
    bilayer_hamiltonian,
    bilayer_eigenvalues,
    invert_gamma_hoppings,
    quenched_locking_analytical,
)
from .cross_symmetry import (
    evaluate_oh_field,
    evaluate_d3d_half_field,
    evaluate_d3d_three_halves_splitting,
    evaluate_d4h_five_param_field,
)

__version__ = "1.0.0"

__all__ = [
    "verify_g32_projector",
    "verify_oh_projector",
    "verify_d3d_projectors",
    "load_cs2pbx4_parameters",
    "read_aims_geometry",
    "predict_structure_2d_perovskite",
    "bilayer_hamiltonian",
    "bilayer_eigenvalues",
    "invert_gamma_hoppings",
    "quenched_locking_analytical",
    "evaluate_oh_field",
    "evaluate_d3d_half_field",
    "evaluate_d3d_three_halves_splitting",
    "evaluate_d4h_five_param_field",
]
