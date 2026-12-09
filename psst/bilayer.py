"""Four-band chiral-bilayer Hamiltonian, Gamma-point inversion, and hidden-spin locking.

Implements Main Text Eqs. (8)-(9) and Supplementary Note 7 [Eq. (S8) and
basis-invariant hidden-spin locking metric L].
"""

from __future__ import annotations

import numpy as np

_I2 = np.eye(2, dtype=complex)
_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
_SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)


def bilayer_hamiltonian(
    k: float,
    t0: float,
    t_soc: float,
    b_minus: float,
    b_plus: float = 0.0,
) -> np.ndarray:
    """Construct the 4x4 chiral-bilayer Hamiltonian H_{4x4}(k) along the active axis [Eq. (8)].

    Basis ordering: |layer 0, up>, |layer 0, down>, |layer 1, up>, |layer 1, down>.
    All energy inputs (t0, t_soc) are in meV; b_minus, b_plus in eV*A; k in A^-1.
    Returns H_{4x4}(k) in meV.
    """
    bk_minus_meV = 1000.0 * b_minus * k
    bk_plus_meV = 1000.0 * b_plus * k
    return (
        t0 * np.kron(_SX, _I2)
        + t_soc * np.kron(_SY, _SY)
        + bk_plus_meV * np.kron(_I2, _SZ)
        + bk_minus_meV * np.kron(_SZ, _SZ)
    )


def bilayer_eigenvalues(k: float, t0: float, t_soc: float, b_minus: float) -> np.ndarray:
    """Analytical eigenvalues E_{mu, nu}(k) of Eq. (9) in ascending order (meV).

    Inputs: k in A^-1, t0 and t_soc in meV, b_minus in eV*A.
    """
    bk = 1000.0 * b_minus * k
    e_minus = np.sqrt(t0**2 + (t_soc - bk) ** 2)
    e_plus = np.sqrt(t0**2 + (t_soc + bk) ** 2)
    return np.sort(np.array([-e_plus, -e_minus, e_minus, e_plus], dtype=float))


def invert_gamma_hoppings(delta_gamma_meV: float, tau_x_gamma: float) -> dict:
    """Invert Gamma-point gap Delta_Gamma and parity <tau_x>_Gamma [Supplementary Eq. (S8)].

    Returns |t0|, |t_SOC|, saturation plateau 2|t_SOC|, and hopping ratio r = |t_SOC / t0|.
    """
    abs_tx = float(np.clip(abs(tau_x_gamma), 0.0, 1.0))
    t0 = 0.5 * delta_gamma_meV * abs_tx
    t_soc = 0.5 * delta_gamma_meV * float(np.sqrt(max(0.0, 1.0 - abs_tx**2)))
    ratio = t_soc / t0 if t0 > 1e-12 else float("inf")
    return {
        "t0_meV": t0,
        "t_SOC_meV": t_soc,
        "plateau_2tSOC_meV": 2.0 * t_soc,
        "ratio_r": ratio,
    }


def low_k_bulk_slope(b_minus_eVA: float, t0_meV: float, t_soc_meV: float) -> float:
    """Analytical low-k bulk intradoublet slope alpha_bulk = (r / sqrt(1 + r^2)) |b_-|."""
    denom = float(np.hypot(t0_meV, t_soc_meV))
    if denom < 1e-15:
        return abs(b_minus_eVA)
    return abs(t_soc_meV) / denom * abs(b_minus_eVA)


def quenched_locking_analytical(k: float, b_minus_eVA: float, t0_meV: float) -> float:
    """Analytical quenched-limit layer-spin locking L = |b_- k| / sqrt(t0^2 + (b_- k)^2)."""
    bk = 1000.0 * abs(b_minus_eVA * k)
    return float(bk / np.hypot(t0_meV, bk))


def basis_invariant_doublet_observables(
    k: float,
    t0: float,
    t_soc: float,
    b_minus: float,
) -> dict:
    """Compute basis-invariant projected spin eigenvalues +-lambda and layer-spin locking L.

    Diagonalizes H_{4x4}(k), forms the lower-doublet projector P = |1><1| + |2><2|,
    and evaluates P sigma_z P and layer traces S_z^(l) = Tr(P Pi_l sigma_z).
    """
    H = bilayer_hamiltonian(k, t0, t_soc, b_minus)
    evals, evecs = np.linalg.eigh(H)
    V_lo = evecs[:, :2]
    P = V_lo @ V_lo.conj().T

    sigma_z = np.kron(_I2, _SZ)
    pi_0 = np.kron(np.diag([1.0, 0.0]), _I2)
    pi_1 = np.kron(np.diag([0.0, 1.0]), _I2)

    proj_sz = P @ sigma_z @ P
    sz_eigs = np.sort(np.linalg.eigvalsh(0.5 * (proj_sz + proj_sz.conj().T)))
    lam = float(np.max(np.abs(sz_eigs)))

    sz_l0 = float(np.trace(P @ pi_0 @ sigma_z).real)
    sz_l1 = float(np.trace(P @ pi_1 @ sigma_z).real)
    locking = abs(sz_l0 - sz_l1) / (2.0 * lam) if lam > 1e-12 else 0.0

    return {
        "dE_intra_lower_meV": float(evals[1] - evals[0]),
        "dE_inter_meV": float(0.5 * (evals[2] + evals[3]) - 0.5 * (evals[0] + evals[1])),
        "lambda": lam,
        "S_z_layer0": sz_l0,
        "S_z_layer1": sz_l1,
        "locking_L": float(locking),
    }
