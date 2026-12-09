#!/usr/bin/env python3
"""Analyze five experimental chiral orthorhombic bilayers [Main Text Table 1, Figs. 3-4].

Reproduces:
  1. Gamma-point Hellmann-Feynman inversion of |t0| and |t_SOC| [Supplementary Eq. (S8)].
  2. Four-band spectrum E_{mu, nu}(k) [Eq. (9)] vs. exact 4x4 diagonalization [Eq. (8)].
  3. Interdoublet separation (~41 meV) vs. sub-0.1 meV intradoublet splitting in (S-MBA)2PbI4.
  4. Basis-invariant hidden layer-spin locking L in quenched (S-MBA)2PbI4 and (R-3IMP)2PbI4.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from psst.bilayer import (
    basis_invariant_doublet_observables,
    bilayer_eigenvalues,
    bilayer_hamiltonian,
    invert_gamma_hoppings,
    low_k_bulk_slope,
    quenched_locking_analytical,
)


def main() -> None:
    doc = json.loads((REPO_ROOT / "data" / "chiral_bilayers_reference.json").read_text(encoding="utf-8"))

    print("=" * 90)
    print("PSST Level 3: Chiral-Bilayer Four-Band Model & Hidden Spin Locking [Table 1, Figs. 3-4]")
    print("=" * 90)
    print(
        f"{'Crystal':<18} {'Regime':<9} {'|b-| err':>8}  {'|t0|':>6}  {'|tSOC|':>6}  "
        f"{'r=|tSOC/t0|':>11}  {'2|tSOC|':>8}  {'DFT max':>8}"
    )
    print("-" * 90)

    for c in doc["crystals"]:
        rel_err = 100.0 * (c["b_minus_pred_eVA"] - c["b_minus_dft_eVA"]) / c["b_minus_dft_eVA"]
        if c["tau_x_Gamma"] is not None:
            inv = invert_gamma_hoppings(c["Delta_Gamma_meV"], c["tau_x_Gamma"])
            t0, t_soc = inv["t0_meV"], inv["t_SOC_meV"]
            # Check consistency with Table 1 rounded values
            assert abs(t0 - c["t0_meV"]) < 0.02
            assert abs(t_soc - c["t_SOC_meV"]) < 0.02
        else:
            t0, t_soc = c["t0_meV"], c["t_SOC_meV"]

        r = t_soc / t0
        # Cross-check exact 4x4 diagonalization Eq. (8) vs analytical eigenvalues Eq. (9)
        k_test = c["k_max_invA"]
        e_num = np.linalg.eigvalsh(bilayer_hamiltonian(k_test, t0, t_soc, c["b_minus_dft_eVA"]))
        e_ana = bilayer_eigenvalues(k_test, t0, t_soc, c["b_minus_dft_eVA"])
        assert np.max(np.abs(e_num - e_ana)) < 1e-11

        print(
            f"{c['label']:<18} {c['regime']:<9} {rel_err:+7.1f}%  {t0:6.2f}  {t_soc:6.2f}  "
            f"{r:11.3f}  {2.0 * t_soc:8.2f}  {c['dE_intra_max_meV']:8.2f}"
        )

    # Check (S-MBA)2PbI4 interdoublet separation vs intradoublet splitting at k0 = 0.024 A^-1
    smba = next(c for c in doc["crystals"] if c["label"] == "(S-MBA)2PbI4")
    k0 = 0.024
    obs_k0 = basis_invariant_doublet_observables(k0, smba["t0_meV"], smba["t_SOC_meV"], smba["b_minus_dft_eVA"])
    slope_smba = low_k_bulk_slope(smba["b_minus_dft_eVA"], smba["t0_meV"], smba["t_SOC_meV"])
    print("\n(S-MBA)2PbI4 resolution at k0 = 0.024 A^-1 [Main Text Fig. 3c]:")
    print(f"  Four-band interdoublet separation:  {obs_k0['dE_inter_meV']:.2f} meV (DFT: 41.09 meV)")
    print(f"  Four-band intradoublet splitting:   {obs_k0['dE_intra_lower_meV']:.3f} meV (DFT: <= 0.06 meV)")
    print(f"  Quenched low-k bulk slope alpha:    {slope_smba:.4f} eV*A (vs. hidden |b_-| = {smba['b_minus_dft_eVA']:.3f} eV*A)")

    # Check basis-invariant layer-spin locking L in quenched bilayers [Main Text Fig. 4]
    print("\nBasis-invariant layer-spin locking L in quenched bilayers [Main Text Fig. 4]:")
    for label in ("(S-MBA)2PbI4", "(R-3IMP)2PbI4"):
        c = next(x for x in doc["crystals"] if x["label"] == label)
        for chk in c["hidden_spin_checks"]:
            k_val = chk["k_invA"]
            L_ana = quenched_locking_analytical(k_val, c["b_minus_dft_eVA"], c["t0_meV"])
            obs = basis_invariant_doublet_observables(k_val, c["t0_meV"], c["t_SOC_meV"], c["b_minus_dft_eVA"])
            print(
                f"  {label:<16} |k|={k_val:.2f} A^-1: "
                f"L_analytical = {L_ana:.3f}, L_4band = {obs['locking_L']:.3f}, "
                f"L_DFT = {chk['L_dft']:.3f}"
            )
            assert abs(L_ana - chk["L_model"]) < 0.01

    print("\n[PASS] All chiral-bilayer four-band diagnostics and hidden-spin checks verified.")


if __name__ == "__main__":
    main()
