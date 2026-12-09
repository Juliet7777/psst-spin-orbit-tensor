#!/usr/bin/env python3
"""Verify exact Reynolds symmetry projectors [Eq. (3)] across G_32, O_h, and D_3d.

Demonstrates from group generators alone (zero electronic-structure fitting):
  1. G_32 = D_4h x {0, t_sub} on 14-atom c(2x2) A2MX4 -> exactly 8 linear invariants
     (6 inorganic Eq. (6) modes + 2 polar A-site modes).
  2. O_h (48 ops) on 3D cubic CsPbBr3 -> exactly 3 linear invariants [Eq. (10)],
     including the dipole-free octupolar Dresselhaus channel d_Q(k).
  3. D_3d (12 ops) on 2D 1T-PtSe2 -> 3 invariants for j_z = +-1/2 [Eq. (S12)],
     whereas double-group symmetry strictly enforces c_z == 0 for j_z = +-3/2 [Eq. (S13)].
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from psst.projectors import (
    verify_d3d_projectors,
    verify_g32_projector,
    verify_oh_projector,
)


def main() -> None:
    print("=" * 78)
    print("PSST Level 1: Exact Reynolds Symmetry Projectors [Main Text Eq. (3)]")
    print("=" * 78)

    g32 = verify_g32_projector()
    print(f"\n[1] 2D Layered Perovskites — {g32['group']} (order {g32['group_order']})")
    print(f"    14-atom displacement space: R^{g32['displacement_dim']}")
    print(
        f"    Exact linear-invariant rank: {g32['invariant_rank']} "
        f"({g32['inorganic_rank']} inorganic Eq. (6) + {g32['asite_rank']} polar A-site)"
    )
    print(f"    Subspace distance vs. analytic basis: {g32['analytic_span_error']:.2e}")
    assert g32["invariant_rank"] == 8 and g32["analytic_span_error"] < 1e-13
    for name in g32["invariants"]:
        print(f"      - {name}")

    oh = verify_oh_projector()
    print(f"\n[2] 3D Cubic Perovskites — {oh['group']} (order {oh['group_order']})")
    print(f"    Octahedral Br displacement space: R^{oh['displacement_dim']} (T_1u + T_1u + T_2u)")
    print(f"    Exact linear-invariant rank: {oh['invariant_rank']} [Main Text Eq. (10)]")
    print(f"    Subspace distance vs. analytic basis: {oh['analytic_span_error']:.2e}")
    assert oh["invariant_rank"] == 3 and oh["analytic_span_error"] < 1e-13
    for name in oh["invariants"]:
        print(f"      - {name}")

    d3d = verify_d3d_projectors()
    h = d3d["jz_half"]
    th = d3d["jz_three_halves"]
    print(f"\n[3] 2D Trigonal 1T-PtSe2 — {d3d['group']} (order {d3d['group_order']})")
    print(f"    (a) {h['doublet']}: rank = {h['invariant_rank']} [Supplementary Eq. (S12)]")
    print(f"        Subspace distance vs. analytic basis: {h['analytic_span_error']:.2e}")
    print(f"        Out-of-plane Rashba coupling c_z allowed: {h['fz_linear_rashba_allowed']}")
    assert h["invariant_rank"] == 3 and h["analytic_span_error"] < 1e-13

    print(f"    (b) {th['doublet']}: {th['splitting_magnitude_params']} splitting invariants [Supplementary Eq. (S13)]")
    print(f"        Max projected coupling to out-of-plane f_z: {th['max_fz_coupling_norm']:.2e}")
    print(f"        Out-of-plane Rashba coupling c_z allowed: {th['fz_linear_rashba_allowed']}")
    assert not th["fz_linear_rashba_allowed"] and th["max_fz_coupling_norm"] < 1e-14

    print("\n[PASS] All parent-symmetry Reynolds projections verified to machine precision.")


if __name__ == "__main__":
    main()
