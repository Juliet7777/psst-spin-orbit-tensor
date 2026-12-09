#!/usr/bin/env python3
"""Verify cross-symmetry PSST physics across O_h, D_3d, and D_4h prototypes [Fig. 5].

Demonstrates:
  1. 3D cubic O_h CsPbBr3 [Eq. (10)]: a purely octupolar distortion with zero net
     dipole (P_par = P_perp = 0) generates a large Dresselhaus-like CB field, coupling
     14x more strongly to the Pb 6p CB than to the Pb 6s VB.
  2. 2D trigonal D_3d 1T-PtSe2 [Eqs. (S12)-(S13)]: under pure out-of-plane polar shift
     f_z = 0.12 A at |k| = 0.035 A^-1, linear splitting vanishes identically in VB1
     (j_z = +-3/2; DFT residual 0.14 meV) while reaching >70-100 meV in VB2 and VB3
     (j_z = +-1/2), a >500-fold contrast.
  3. 2D lead-free D_4h Cs2SnI4: preserves the orbital-driven CB/VB channel inversion
     (|c_perp| > |c_par| in CB vs. |c_par| > |c_perp| in VB) despite Pb -> Sn reversing
     the atomic SOC hierarchy.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from psst.cross_symmetry import (
    evaluate_d3d_half_field,
    evaluate_d3d_three_halves_splitting,
    evaluate_d4h_five_param_field,
    evaluate_oh_field,
    load_cross_symmetry_parameters,
    oh_modes_from_br_displacements,
)


def main() -> None:
    params = load_cross_symmetry_parameters()

    print("=" * 80)
    print("PSST Cross-Symmetry Benchmarks: O_h CsPbBr3, D_3d 1T-PtSe2, and D_4h Cs2SnI4")
    print("=" * 80)

    # 1. Cubic O_h CsPbBr3 — pure dipole-free octupolar Dresselhaus distortion
    oh_cb = params["CsPbBr3_Oh"]["CB"]
    oh_vb = params["CsPbBr3_Oh"]["VB"]
    # Pure Q_x distortion: u_{y,x} = +d, u_{z,x} = -d => P_par = P_perp = 0, Q = (2d, 0, 0)
    d_oct = 0.10
    u_pure_q = np.array([[0.0, 0.0, 0.0], [d_oct, 0.0, 0.0], [-d_oct, 0.0, 0.0]])
    p_par, p_perp, q_vec = oh_modes_from_br_displacements(u_pure_q)
    assert np.linalg.norm(p_par) < 1e-15 and np.linalg.norm(p_perp) < 1e-15

    k_diag = np.array([0.0, 1.0, 1.0]) / np.sqrt(2.0)
    b_cb = evaluate_oh_field(u_pure_q, k_diag, oh_cb["c_par"], oh_cb["c_perp"], oh_cb["c_Q"])
    b_vb = evaluate_oh_field(u_pure_q, k_diag, oh_vb["c_par"], oh_vb["c_perp"], oh_vb["c_Q"])
    ratio_q = abs(oh_cb["c_Q"] / oh_vb["c_Q"])

    print("\n[1] 3D Cubic O_h CsPbBr3 [Main Text Eq. (10)]")
    print(f"    CB constants (eV): c_par={oh_cb['c_par']:+.2f}, c_perp={oh_cb['c_perp']:+.2f}, c_Q={oh_cb['c_Q']:+.2f}")
    print(f"    VB constants (eV): c_par={oh_vb['c_par']:+.2f}, c_perp={oh_vb['c_perp']:+.2f}, c_Q={oh_vb['c_Q']:+.2f}")
    print(f"    Pure octupolar distortion (|P_par|=|P_perp|=0, Q={q_vec.tolist()}):")
    print(f"      CB |b(k_011)| = {np.linalg.norm(b_cb):.3f} eV*A vs. VB |b(k_011)| = {np.linalg.norm(b_vb):.3f} eV*A")
    print(f"      CB/VB octupolar coupling ratio |c_Q(CB)/c_Q(VB)| = {ratio_q:.1f}x (paper: 14x)")
    assert 13.5 < ratio_q < 15.0

    # 2. Trigonal D_3d 1T-PtSe2 — double-group j_z selection rule
    pt = params["1T_PtSe2_D3d"]
    f_pure_z = np.array([0.0, 0.0, 0.12])  # A
    k_mag = 0.035  # A^-1
    k_hat = np.array([1.0, 0.0])

    alpha_vb1 = evaluate_d3d_three_halves_splitting(f_pure_z, k_hat, pt["VB1"]["c_A1"], pt["VB1"]["c_A2"])
    b_vb2 = evaluate_d3d_half_field(f_pure_z, k_hat, pt["VB2"]["c_z"], pt["VB2"]["c_perp"], pt["VB2"]["c_tri"])
    b_vb3 = evaluate_d3d_half_field(f_pure_z, k_hat, pt["VB3"]["c_z"], pt["VB3"]["c_perp"], pt["VB3"]["c_tri"])

    dE_vb1_psst = 2.0 * alpha_vb1 * k_mag * 1000.0
    dE_vb2_psst = 2.0 * float(np.linalg.norm(b_vb2)) * k_mag * 1000.0
    dE_vb3_psst = 2.0 * float(np.linalg.norm(b_vb3)) * k_mag * 1000.0
    contrast_dft = pt["VB2"]["pure_fz_splitting_meV"] / pt["VB1"]["pure_fz_splitting_meV"]

    print("\n[2] 2D Trigonal D_3d 1T-PtSe2 [Main Text Fig. 5b; Supplementary Eqs. (S12)-(S13)]")
    print(f"    Pure out-of-plane polar shift f_z = 0.12 A at |k| = 0.035 A^-1:")
    print(f"      VB1 (j_z=+-3/2): PSST linear = {dE_vb1_psst:.2f} meV (forbidden), DFT residual = {pt['VB1']['pure_fz_splitting_meV']:.2f} meV")
    print(f"      VB2 (j_z=+-1/2): PSST linear = {dE_vb2_psst:.1f} meV, DFT = {pt['VB2']['pure_fz_splitting_meV']:.1f} meV")
    print(f"      VB3 (j_z=+-1/2): PSST linear = {dE_vb3_psst:.1f} meV, DFT = {pt['VB3']['pure_fz_splitting_meV']:.1f} meV")
    print(f"      DFT VB2/VB1 splitting contrast = {contrast_dft:.0f}-fold (>500-fold)")
    assert dE_vb1_psst == 0.0 and contrast_dft > 500.0

    # 3. Lead-free D_4h Cs2SnI4 — CB/VB channel inversion under SOC-hierarchy reversal
    sn_cb = params["Cs2SnI4_D4h"]["CB"]
    sn_vb = params["Cs2SnI4_D4h"]["VB"]
    b_sn_cb_perp = evaluate_d4h_five_param_field(
        0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, np.array([1.0, 0.0]),
        sn_cb["c_perp"], sn_cb["c_par"], sn_cb["c_zd"], sn_cb["c_zc"], sn_cb["lambda_theta"],
    )
    b_sn_vb_par = evaluate_d4h_five_param_field(
        0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, np.array([1.0, 0.0]),
        sn_vb["c_perp"], sn_vb["c_par"], sn_vb["c_zd"], sn_vb["c_zc"], sn_vb["lambda_theta"],
    )

    print("\n[3] 2D Lead-Free D_4h Cs2SnI4 [Five-Parameter Form; Supplementary Table 10]")
    print(f"    CB: |c_perp| = {abs(sn_cb['c_perp']):.2f} eV > |c_par| = {abs(sn_cb['c_par']):.2f} eV  (g_par/g_perp = {sn_cb['g_par_over_g_perp']:.2f})")
    print(f"    VB: |c_par|  = {abs(sn_vb['c_par']):.2f} eV > |c_perp| = {abs(sn_vb['c_perp']):.2f} eV  (g_par/g_perp = {sn_vb['g_par_over_g_perp']:.2f})")
    print(f"    Test shift 0.1 A: CB |b(f1_perp)| = {np.linalg.norm(b_sn_cb_perp):.3f} eV*A, VB |b(f2_par)| = {np.linalg.norm(b_sn_vb_par):.3f} eV*A")
    assert abs(sn_cb["c_perp"]) > abs(sn_cb["c_par"])
    assert abs(sn_vb["c_par"]) > abs(sn_vb["c_perp"])

    print("\n[PASS] All cross-symmetry tensor relations verified.")


if __name__ == "__main__":
    main()
