"""Cross-symmetry PSST tensor evaluators for O_h, D_3d, and D_4h prototypes.

Implements:
  - 3D cubic O_h CsPbBr3 [Main Text Eq. (10); Supplementary Eqs. (S10)-(S11)]
  - 2D trigonal D_3d 1T-PtSe2 [Supplementary Eqs. (S12)-(S13)]
  - 2D lead-free D_4h Cs2SnI4 five-parameter reduced form [Supplementary Note 8.2]
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

_DEFAULT_CROSS_PATH = (
    Path(__file__).resolve().parent.parent / "parameters" / "cross_symmetry_parameters.json"
)


def load_cross_symmetry_parameters(path: Path | str | None = None) -> dict:
    """Load calibrated cross-symmetry parameters (Supplementary Table 10)."""
    p = Path(path) if path is not None else _DEFAULT_CROSS_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def oh_modes_from_br_displacements(u_br: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose 3x3 octahedral Br displacements u_{n, beta} into (P_par, P_perp, Q) [Eq. S10]."""
    u = np.asarray(u_br, dtype=float)
    assert u.shape == (3, 3)
    p_par = np.array([u[0, 0], u[1, 1], u[2, 2]], dtype=float)
    p_perp = np.array(
        [u[1, 0] + u[2, 0], u[2, 1] + u[0, 1], u[0, 2] + u[1, 2]], dtype=float
    )
    q_oct = np.array(
        [u[1, 0] - u[2, 0], u[2, 1] - u[0, 1], u[0, 2] - u[1, 2]], dtype=float
    )
    return p_par, p_perp, q_oct


def evaluate_oh_field(
    u_br: np.ndarray,
    k_hat: np.ndarray,
    c_par: float,
    c_perp: float,
    c_Q: float,
) -> np.ndarray:
    """Evaluate 3D cubic O_h effective field b_{O_h}(k_hat) [Main Text Eq. (10)]."""
    p_par, p_perp, q_oct = oh_modes_from_br_displacements(u_br)
    k = np.asarray(k_hat, dtype=float)
    k = k / np.linalg.norm(k)
    d_q = np.array(
        [
            q_oct[1] * k[2] + q_oct[2] * k[1],
            q_oct[2] * k[0] + q_oct[0] * k[2],
            q_oct[0] * k[1] + q_oct[1] * k[0],
        ],
        dtype=float,
    )
    return c_par * np.cross(p_par, k) + c_perp * np.cross(p_perp, k) + c_Q * d_q


def evaluate_d3d_half_field(
    f_vec: np.ndarray,
    k_hat_2d: np.ndarray,
    c_z: float,
    c_perp: float,
    c_tri: float,
) -> np.ndarray:
    """Evaluate 2D trigonal D_3d j_z = +-1/2 effective field [Supplementary Eq. (S12)]."""
    fx, fy, fz = [float(x) for x in f_vec]
    kx, ky = [float(x) for x in k_hat_2d[:2]]
    nrm = float(np.hypot(kx, ky))
    kx, ky = kx / nrm, ky / nrm
    bx = c_z * fz * ky + c_tri * (fx * kx - fy * ky)
    by = -c_z * fz * kx - c_tri * (fx * ky + fy * kx)
    bz = c_perp * (fx * ky - fy * kx)
    return np.array([bx, by, bz], dtype=float)


def evaluate_d3d_three_halves_splitting(
    f_vec: np.ndarray,
    k_hat_2d: np.ndarray,
    c_A1: float,
    c_A2: float,
) -> float:
    """Evaluate 2D trigonal D_3d j_z = +-3/2 linear splitting slope [Supplementary Eq. (S13)].

    Strictly independent of out-of-plane polar shift f_z (c_z == 0 by double-group symmetry).
    """
    fx, fy = float(f_vec[0]), float(f_vec[1])
    kx, ky = float(k_hat_2d[0]), float(k_hat_2d[1])
    nrm = float(np.hypot(kx, ky))
    kx, ky = kx / nrm, ky / nrm
    f_dot_k = fx * kx + fy * ky
    f_cross_k_z = fx * ky - fy * kx
    return float(np.sqrt((c_A1 * f_dot_k) ** 2 + (c_A2 * f_cross_k_z) ** 2))


def evaluate_d4h_five_param_field(
    f1_perp: float,
    f2_perp: float,
    f1_par: float,
    f2_par: float,
    f1_z: float,
    f2_z: float,
    theta_rad: float,
    k_hat_2d: np.ndarray,
    c_perp: float,
    c_par: float,
    c_zd: float,
    c_zc: float,
    lambda_theta: float,
) -> np.ndarray:
    """Evaluate the reduced five-parameter D_4h tensor form [Supplementary Note 8.2]."""
    k1, k2 = float(k_hat_2d[0]), float(k_hat_2d[1])
    nrm = float(np.hypot(k1, k2))
    k1, k2 = k1 / nrm, k2 / nrm
    env = float(np.exp(-lambda_theta * theta_rad**2))
    bz = env * (c_perp * (f1_perp * k1 - f2_perp * k2) + c_par * (f2_par * k1 - f1_par * k2))
    b1 = env * (c_zd * f2_z + c_zc * f1_z) * k2
    b2 = -env * (c_zd * f1_z + c_zc * f2_z) * k1
    return np.array([b1, b2, bz], dtype=float)
