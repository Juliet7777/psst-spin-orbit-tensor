"""Exact Reynolds symmetry projectors P_G [Eq. (3)] across parent groups.

Constructs the equivariant linear-in-k, linear-in-displacement spin-orbit tensor
subspaces directly from group operations for:
  1. G_32 = D_4h x {0, t_sub} on a 14-atom c(2x2) 2D A2MX4 perovskite layer (rank = 8)
  2. O_h (48 operations) on 3D cubic CsPbBr3 (rank = 3)
  3. D_3d (12 operations) on 2D trigonal 1T-PtSe2 for both:
       - j_z = +-1/2 (Gamma4+, rank = 3, allowing linear Rashba c_z)
       - j_z = +-3/2 (Gamma5+ + Gamma6+, rank = 2, enforcing c_z == 0)
"""

from __future__ import annotations

import itertools
import numpy as np

# Right-handed bond-axis frame for the c(2x2) perovskite cell
E1_BOND = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
E2_BOND = np.array([-1.0, 1.0, 0.0]) / np.sqrt(2.0)
EZ_BOND = np.array([0.0, 0.0, 1.0])
BOND_ROT = np.vstack([E1_BOND, E2_BOND, EZ_BOND])


def _subspace_distance(A_rows: np.ndarray, B_rows: np.ndarray) -> float:
    """Compute symmetric Frobenius projection distance between two row subspaces."""
    Qa, _ = np.linalg.qr(A_rows.T)
    Qb, _ = np.linalg.qr(B_rows.T)
    return float(
        max(
            np.linalg.norm(Qa - Qb @ (Qb.T @ Qa)),
            np.linalg.norm(Qb - Qa @ (Qa.T @ Qb)),
        )
    )


def d4h_point_operations() -> list[np.ndarray]:
    """Generate the 16 exact 3x3 orthogonal matrices of D_4h in the cell frame."""
    c4 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    mx = np.diag([-1.0, 1.0, 1.0])
    inv = -np.eye(3)
    ops: list[np.ndarray] = []
    for r in range(4):
        rot = np.linalg.matrix_power(c4, r)
        for mir in (np.eye(3), mx):
            for iv in (np.eye(3), inv):
                mat = iv @ mir @ rot
                if not any(np.allclose(mat, u) for u in ops):
                    ops.append(mat)
    assert len(ops) == 16
    return ops


def oh_point_operations() -> list[np.ndarray]:
    """Generate the 48 exact 3x3 signed-permutation matrices of cubic O_h."""
    ops: list[np.ndarray] = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            mat = np.zeros((3, 3))
            for row, (col, sgn) in enumerate(zip(perm, signs)):
                mat[row, col] = sgn
            ops.append(mat)
    assert len(ops) == 48
    return ops


def d3d_point_operations() -> list[np.ndarray]:
    """Generate the 12 exact 3x3 orthogonal matrices of trigonal D_3d.

    Convention matches Supplementary Note 8 for 1T-PtSe2:
      - C_3z about z
      - C_2' along x: (x, y, z) -> (x, -y, -z)
      - Inversion I = -I_3
    """
    theta = 2.0 * np.pi / 3.0
    c3 = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    c2x = np.diag([1.0, -1.0, -1.0])
    inv = -np.eye(3)
    ops: list[np.ndarray] = []
    for r in range(3):
        rot = np.linalg.matrix_power(c3, r)
        for c2 in (np.eye(3), c2x):
            for iv in (np.eye(3), inv):
                mat = iv @ c2 @ rot
                if not any(np.allclose(mat, u) for u in ops):
                    ops.append(mat)
    assert len(ops) == 12
    return ops


def verify_g32_projector(a: float = 8.4, d_ax: float = 3.0, h_a: float = 3.1) -> dict:
    """Verify Eq. (3) and Eq. (6) under G_32 = D_4h x {0, t_sub} on 14-atom c(2x2) A2MX4.

    Returns the exact linear-invariant rank (8 = 6 inorganic + 2 polar A-site modes)
    and the subspace distance against the analytic tensor basis of Eq. (6).
    """
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [a / 2, a / 2, 0.0],
            [a / 4, a / 4, 0.0],
            [a / 4, 3 * a / 4, 0.0],
            [3 * a / 4, a / 4, 0.0],
            [3 * a / 4, 3 * a / 4, 0.0],
            [0.0, 0.0, d_ax],
            [a / 2, a / 2, d_ax],
            [0.0, 0.0, -d_ax],
            [a / 2, a / 2, -d_ax],
            [a / 2, 0.0, h_a],
            [0.0, a / 2, h_a],
            [a / 2, 0.0, -h_a],
            [0.0, a / 2, -h_a],
        ],
        dtype=float,
    )
    species = ["M"] * 2 + ["Xeq"] * 4 + ["Xax"] * 4 + ["A"] * 4
    n_atoms = len(pos)
    dim_u = 3 * n_atoms

    projector = np.zeros((dim_u * 6, dim_u * 6))
    for rot in d4h_point_operations():
        for t_vec in (np.zeros(3), np.array([a / 2, a / 2, 0.0])):
            transformed = (rot @ pos.T).T + t_vec
            perm = []
            for i in range(n_atoms):
                diff = transformed[i] - pos
                diff[:, :2] -= a * np.round(diff[:, :2] / a)
                j = int(np.argmin(np.linalg.norm(diff, axis=1)))
                assert np.linalg.norm(diff[j]) < 1e-9 and species[j] == species[i]
                perm.append(j)
            d_disp = np.zeros((dim_u, dim_u))
            for i, j in enumerate(perm):
                d_disp[3 * j : 3 * j + 3, 3 * i : 3 * i + 3] = rot
            rot_bond = BOND_ROT @ rot @ BOND_ROT.T
            d_k = rot_bond[:2, :2]
            d_spin = np.linalg.det(rot) * rot_bond
            projector += np.kron(np.kron(d_disp, d_k), d_spin)
    projector /= 32.0

    # Remove uniform translations
    p_trans = np.eye(dim_u) - np.kron(np.ones((n_atoms, n_atoms)) / n_atoms, np.eye(3))
    evals, evecs = np.linalg.eigh(0.5 * (projector + projector.T))
    basis = evecs[:, evals > 0.5].T.reshape(-1, dim_u, 2, 3)
    proj_basis = np.einsum("mM,nMij->nmij", p_trans, basis).reshape(len(basis), -1)
    _, sv, vt = np.linalg.svd(proj_basis, full_matrices=False)
    reynolds_rows = vt[sv > 1e-8 * sv[0]]

    # Build the 8 analytic linear invariants of Eq. (6) + 2 polar A-site modes
    def mode_vec(fn):
        vec = np.zeros(dim_u)
        for idx in range(dim_u):
            e = np.zeros(dim_u)
            e[idx] = 1.0
            u_bond = (BOND_ROT @ e.reshape(n_atoms, 3).T).T
            vec[idx] = fn(u_bond)
        return vec

    p_m = lambda ub: 0.5 * (ub[0] + ub[1])
    f1 = lambda ub: 0.5 * (ub[2] + ub[5]) - p_m(ub)
    f2 = lambda ub: 0.5 * (ub[3] + ub[4]) - p_m(ub)
    f_ax = lambda ub: 0.25 * (ub[6] + ub[7] + ub[8] + ub[9]) - p_m(ub)
    p_a = lambda ub: 0.25 * (ub[10] + ub[11] + ub[12] + ub[13]) - p_m(ub)

    mv = {
        "f1_par": mode_vec(lambda u: f1(u)[0]),
        "f2_par": mode_vec(lambda u: f2(u)[1]),
        "f1_perp": mode_vec(lambda u: f1(u)[1]),
        "f2_perp": mode_vec(lambda u: f2(u)[0]),
        "f1_z": mode_vec(lambda u: f1(u)[2]),
        "f2_z": mode_vec(lambda u: f2(u)[2]),
        "F1": mode_vec(lambda u: f_ax(u)[0]),
        "F2": mode_vec(lambda u: f_ax(u)[1]),
        "Fz": mode_vec(lambda u: f_ax(u)[2]),
        "PA1": mode_vec(lambda u: p_a(u)[0]),
        "PA2": mode_vec(lambda u: p_a(u)[1]),
        "PAz": mode_vec(lambda u: p_a(u)[2]),
    }

    def mk(terms):
        t = np.zeros((dim_u, 2, 3))
        for key, ki, si, coeff in terms:
            t[:, ki, si] += coeff * mv[key]
        return t.reshape(-1)

    analytic_names = [
        "c_perp (in-plane transverse eq. bend -> b_z)",
        "c_par (in-plane bond alternation -> b_z)",
        "c_zd (out-of-plane diagonal buckling -> b_xy)",
        "c_zc (out-of-plane cross buckling -> b_xy)",
        "c_Fxy (in-plane common axial -> b_z)",
        "c_Fz (out-of-plane common axial -> b_xy)",
        "c_PAxy (in-plane polar A-site -> b_z)",
        "c_PAz (out-of-plane polar A-site -> b_xy)",
    ]
    analytic_rows = np.vstack(
        [
            mk([("f1_perp", 0, 2, 1), ("f2_perp", 1, 2, -1)]),
            mk([("f2_par", 0, 2, 1), ("f1_par", 1, 2, -1)]),
            mk([("f2_z", 1, 0, 1), ("f1_z", 0, 1, -1)]),
            mk([("f1_z", 1, 0, 1), ("f2_z", 0, 1, -1)]),
            mk([("F2", 0, 2, 1), ("F1", 1, 2, -1)]),
            mk([("Fz", 1, 0, 1), ("Fz", 0, 1, -1)]),
            mk([("PA2", 0, 2, 1), ("PA1", 1, 2, -1)]),
            mk([("PAz", 1, 0, 1), ("PAz", 0, 1, -1)]),
        ]
    )
    span_err = _subspace_distance(analytic_rows, reynolds_rows)
    return {
        "group": "G_32 = D_4h x {0, t_sub}",
        "group_order": 32,
        "displacement_dim": dim_u,
        "invariant_rank": int(len(reynolds_rows)),
        "inorganic_rank": 6,
        "asite_rank": 2,
        "analytic_span_error": span_err,
        "invariants": analytic_names,
    }


def verify_oh_projector() -> dict:
    """Verify Eq. (3) and Eq. (10) under cubic O_h (48 ops) on 3D CsPbBr3.

    The 3 Br atoms on the x, y, z octahedral axes contribute 9 inversion-odd
    displacement coordinates (T_1u + T_1u + T_2u), yielding exactly 3 invariants:
    P_par x k, P_perp x k, and the dipole-free octupolar Dresselhaus channel d_Q(k).
    """
    br_axes = np.eye(3)  # Br_x at (a/2,0,0), Br_y at (0,a/2,0), Br_z at (0,0,a/2)
    dim_u = 9
    projector = np.zeros((dim_u * 9, dim_u * 9))

    for rot in oh_point_operations():
        perm = []
        for i in range(3):
            v = np.abs(rot @ br_axes[i])
            perm.append(int(np.argmax(v)))
        d_disp = np.zeros((dim_u, dim_u))
        for i, j in enumerate(perm):
            d_disp[3 * j : 3 * j + 3, 3 * i : 3 * i + 3] = rot
        d_k = rot
        d_spin = np.linalg.det(rot) * rot
        projector += np.kron(np.kron(d_disp, d_k), d_spin)
    projector /= 48.0

    evals, evecs = np.linalg.eigh(0.5 * (projector + projector.T))
    reynolds_rows = evecs[:, evals > 0.5].T

    # Build the 3 analytic invariants of Eq. (10) from u_{n, beta}
    def eval_channel(mode_fn):
        t = np.zeros((dim_u, 3, 3))
        for idx in range(dim_u):
            u = np.zeros((3, 3))
            u[idx // 3, idx % 3] = 1.0
            for ki in range(3):
                k = np.zeros(3)
                k[ki] = 1.0
                t[idx, ki, :] = mode_fn(u, k)
        return t.reshape(-1)

    def p_par(u, k):
        v = np.array([u[0, 0], u[1, 1], u[2, 2]])
        return np.cross(v, k)

    def p_perp(u, k):
        v = np.array([u[1, 0] + u[2, 0], u[2, 1] + u[0, 1], u[0, 2] + u[1, 2]])
        return np.cross(v, k)

    def d_oct(u, k):
        q = np.array([u[1, 0] - u[2, 0], u[2, 1] - u[0, 1], u[0, 2] - u[1, 2]])
        return np.array(
            [
                q[1] * k[2] + q[2] * k[1],
                q[2] * k[0] + q[0] * k[2],
                q[0] * k[1] + q[1] * k[0],
            ]
        )

    analytic_rows = np.vstack([eval_channel(p_par), eval_channel(p_perp), eval_channel(d_oct)])
    span_err = _subspace_distance(analytic_rows, reynolds_rows)
    return {
        "group": "O_h",
        "group_order": 48,
        "displacement_dim": dim_u,
        "invariant_rank": int(len(reynolds_rows)),
        "analytic_span_error": span_err,
        "invariants": [
            "c_par (P_par x k, polar Rashba)",
            "c_perp (P_perp x k, polar Rashba)",
            "c_Q (d_Q(k), dipole-free octupolar Dresselhaus)",
        ],
    }


def verify_d3d_projectors() -> dict:
    """Verify Eq. (3) and Supplementary Eqs. (S12)-(S13) under D_3d on 1T-PtSe2.

    Compares the j_z = +-1/2 (Gamma4+) doublet against the j_z = +-3/2 (Gamma5+ + Gamma6+)
    doublet for the 3-component inversion-odd polar displacement f = (f_x, f_y, f_z):
      - For j_z = +-1/2, rank = 3 (c_z, c_perp, c_tri), allowing linear Rashba coupling to f_z.
      - For j_z = +-3/2, pseudospin components transform as 1D irreps (A_2g for rho_z,
        A_1g / A_2g for rho_x / rho_y under C_3z), yielding rank = 2 with strictly c_z == 0
        for out-of-plane polar shift f_z.
    """
    ops = d3d_point_operations()

    # 1. j_z = +-1/2 (standard axial-vector pseudospin D_spin = det(R) * R)
    proj_half = np.zeros((3 * 2 * 3, 3 * 2 * 3))
    for rot in ops:
        d_disp = rot
        d_k = rot[:2, :2]
        d_spin = np.linalg.det(rot) * rot
        proj_half += np.kron(np.kron(d_disp, d_k), d_spin)
    proj_half /= 12.0
    ew_h, ev_h = np.linalg.eigh(0.5 * (proj_half + proj_half.T))
    rey_half = ev_h[:, ew_h > 0.5].T

    # Analytic 3-parameter basis of Supplementary Eq. (S12)
    def mk_s12(fn):
        t = np.zeros((3, 2, 3))
        for fi in range(3):
            f = np.zeros(3)
            f[fi] = 1.0
            for ki in range(2):
                k = np.zeros(2)
                k[ki] = 1.0
                t[fi, ki, :] = fn(f, k)
        return t.reshape(-1)

    s12_rows = np.vstack(
        [
            mk_s12(lambda f, k: np.array([f[2] * k[1], -f[2] * k[0], 0.0])),
            mk_s12(lambda f, k: np.array([0.0, 0.0, f[0] * k[1] - f[1] * k[0]])),
            mk_s12(
                lambda f, k: np.array(
                    [f[0] * k[0] - f[1] * k[1], -(f[0] * k[1] + f[1] * k[0]), 0.0]
                )
            ),
        ]
    )
    span_err_half = _subspace_distance(s12_rows, rey_half)

    # 2. j_z = +-3/2 (Gamma5+ + Gamma6+):
    # Under C_3z, |+3/2> and |-3/2> acquire the SAME phase (-1), so all three Pauli
    # matrices (rho_x, rho_y, rho_z) are invariant under C_3z and I, while under C_2x:
    #   C_2x |+-3/2> = i |- +3/2>  =>  rho_z -> -rho_z (A_2g), rho_x -> +rho_x (A_1g), rho_y -> -rho_y (A_2g).
    # Hence D_spin(g) = diag(chi_{A1g}(g), chi_{A2g}(g), chi_{A2g}(g)) in (rho_x, rho_y, rho_z)!
    proj_32 = np.zeros((3 * 2 * 3, 3 * 2 * 3))
    for rot in ops:
        # Proper part R_p = det(R) * R has R_p[2,2] = +1 for {E, C3, C3^2} and -1 for {3 C2'}
        r_proper = np.linalg.det(rot) * rot
        chi_a2g = 1.0 if r_proper[2, 2] > 0.0 else -1.0
        d_spin_32 = np.diag([1.0, chi_a2g, chi_a2g])
        proj_32 += np.kron(np.kron(rot, rot[:2, :2]), d_spin_32)
    proj_32 /= 12.0
    ew_32, ev_32 = np.linalg.eigh(0.5 * (proj_32 + proj_32.T))
    rey_32 = ev_32[:, ew_32 > 0.5].T
    rey_32_tensors = rey_32.reshape(-1, 3, 2, 3)

    # Check exact vanishing of f_z (index 2 of f) in every allowed invariant for j_z = +-3/2
    max_fz_coupling_32 = float(np.max(np.abs(rey_32_tensors[:, 2, :, :])))
    # Note: both A_2g channels (rho_y and rho_z) couple to (f x k)_z, while A_1g (rho_x)
    # couples to (f . k), yielding the 2-parameter splitting magnitude of Eq. (S13)
    # alpha^2 = c_{A1}^2 (f . k)^2 + c_{A2}^2 [(f x k)_z]^2 with c_z == 0!
    return {
        "group": "D_3d",
        "group_order": 12,
        "jz_half": {
            "doublet": "Gamma4+ (VB2, VB3)",
            "invariant_rank": int(len(rey_half)),
            "analytic_span_error": span_err_half,
            "fz_linear_rashba_allowed": True,
            "invariants": [
                "c_z (out-of-plane Rashba)",
                "c_perp (in-plane Ising b_z)",
                "c_tri (trigonal in-plane coupling)",
            ],
        },
        "jz_three_halves": {
            "doublet": "Gamma5+ + Gamma6+ (VB1)",
            "invariant_rank_matrix_basis": int(len(rey_32)),
            "splitting_magnitude_params": 2,
            "max_fz_coupling_norm": max_fz_coupling_32,
            "fz_linear_rashba_allowed": bool(max_fz_coupling_32 > 1e-10),
            "invariants_eq_S13": [
                "c_A1 (f . k_hat, A_1g)",
                "c_A2 ((f x k_hat)_z, A_2g)",
                "c_z == 0 (strictly forbidden by double-group symmetry)",
            ],
        },
    }
