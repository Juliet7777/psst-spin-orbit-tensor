#!/usr/bin/env python3
"""Zero-refitting PSST predictions on 2D hybrid perovskites [Main Text Fig. 2].

Default mode (no arguments):
  1. Verifies exact 16-gauge invariance (sublattice swap x C4 rotation x z-flip)
     across all seven newly screened lead-iodide experimental crystal structures.
  2. Evaluates frozen 14-atom Cs2PbI4 PSST predictions directly from raw experimental
     FHI-aims geometry.in files and compares against DFT reference slopes and 3D spin axes
     (Supplementary Table 4), reproducing Main Text Fig. 2 metrics:
       - All 7 iodides CB max slope (|k| <= 0.05 A^-1): R^2 = 0.955
       - Remaining 6 iodides (excluding S4NH3MBA): R^2 = 0.964 (0.05 A^-1), R^2 = 0.998 (0.01 A^-1)
       - 28-path directional CB slopes: R^2 = 0.963
       - 22 active paths 3D spin-axis median error: 5.9 deg (bare) -> 1.7 deg (G_CB) -> 1.3 deg (excl. 3AMPY crossing)

Custom structure mode:
  python scripts/02_predict_2d_perovskites.py --structure path/to/geometry.in [--halide I]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from psst.perovskite_2d import (
    detect_inorganic_layers,
    evaluate_layer_fields,
    extract_layer_modes,
    load_cs2pbx4_parameters,
    predict_structure_2d_perovskite,
    read_aims_geometry,
)

# Standard four in-plane k-paths used in the experimental crystal benchmark
STANDARD_K_PATHS = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0],
        [-1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0],
    ],
    dtype=float,
)


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    return float(1.0 - np.sum((p - y) ** 2) / np.sum((y - np.mean(y)) ** 2))


def spin_axis_angle_deg(v_dft: np.ndarray, v_pred: np.ndarray) -> tuple[float, float]:
    """Return (acute axis error in [0, 90], signed angle in [0, 180]) in degrees."""
    n1 = float(np.linalg.norm(v_dft))
    n2 = float(np.linalg.norm(v_pred))
    cos_val = float(np.clip(np.dot(v_dft, v_pred) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(abs(cos_val)))), float(np.degrees(np.arccos(cos_val)))


def run_benchmark() -> None:
    params_db = load_cs2pbx4_parameters()
    ref_doc = json.loads((REPO_ROOT / "data" / "blind7_dft_reference.json").read_text(encoding="utf-8"))

    print("=" * 84)
    print("PSST Zero-Refitting Transferability Benchmark: Seven Newly Screened Lead Iodides")
    print("=" * 84)

    # 1. Automated 16-gauge invariance verification across all 7 structures
    max_gauge_err = 0.0
    for entry in ref_doc["crystals"]:
        geom_path = REPO_ROOT / entry["structure_file"]
        lat, pos, sp = read_aims_geometry(geom_path)
        layers, inorg_hal, hal, axis_order = detect_inorganic_layers(lat, pos, sp, halide="I")
        for m_idx in layers:
            m0, M0 = extract_layer_modes(lat, pos, m_idx, inorg_hal, axis_order=axis_order)
            e0 = evaluate_layer_fields(m0, STANDARD_K_PATHS, M0, hal, params_db=params_db)
            for swap_ab in (False, True):
                for c4 in (0, 1, 2, 3):
                    for flip_z in (False, True):
                        mg, Mg = extract_layer_modes(
                            lat, pos, m_idx, inorg_hal, axis_order=axis_order,
                            swap_ab=swap_ab, c4_rot=c4, flip_z=flip_z,
                        )
                        eg = evaluate_layer_fields(mg, STANDARD_K_PATHS, Mg, hal, params_db=params_db)
                        err = max(
                            float(np.max(np.abs(eg["CB_field_cart"] - e0["CB_field_cart"]))),
                            float(np.max(np.abs(eg["VB_field_cart"] - e0["VB_field_cart"]))),
                        )
                        max_gauge_err = max(max_gauge_err, err)
    print(f"[Gauge Check] 16-gauge invariance across all 7 crystals & layers: max err = {max_gauge_err:.2e} eV*A")
    assert max_gauge_err < 1e-12

    # 2. Zero-refitting predictions vs. DFT slopes & 3D spin axes
    pred_max_all, dft05_max_all, dft01_max_all = [], [], []
    pred_paths_all, dft05_paths_all = [], []
    pred_max_6, dft05_max_6, dft01_max_6 = [], [], []
    bare_angles_22, ising_angles_22, ising_angles_20, signed_20 = [], [], [], []

    print(
        f"\n{'Crystal':<10} {'SG':<10} {'L':>2}  {'Pred CB max':>11}  {'DFT 0.05':>9}  "
        f"{'DFT 0.01':>9}  {'Stag |b-|':>9}"
    )
    print("-" * 74)

    for entry in ref_doc["crystals"]:
        label = entry["label"]
        geom_path = REPO_ROOT / entry["structure_file"]
        res = predict_structure_2d_perovskite(
            geom_path, halide="I", k_directions_cart=STANDARD_K_PATHS, params_db=params_db
        )
        pred_cb = res["CB_bulk_alpha"]
        dft_05 = np.array(entry["dft_CB_alpha_005_eVA"], dtype=float)
        dft_01 = np.array(entry["dft_CB_alpha_001_eVA"], dtype=float)

        p_max = float(np.max(pred_cb))
        d05_max = float(np.max(dft_05))
        d01_max = float(np.max(dft_01))
        stag_str = f"{res['CB_staggered_alpha_max']:.4f}" if "CB_staggered_alpha_max" in res else "   ---"

        print(
            f"{label:<10} {entry['space_group']:<10} {res['n_layers']:>2}  "
            f"{p_max:11.4f}  {d05_max:9.4f}  {d01_max:9.4f}  {stag_str:>9}"
        )

        pred_max_all.append(p_max)
        dft05_max_all.append(d05_max)
        dft01_max_all.append(d01_max)
        pred_paths_all.extend(pred_cb.tolist())
        dft05_paths_all.extend(dft_05.tolist())

        if label != "S4NH3MBA":
            pred_max_6.append(p_max)
            dft05_max_6.append(d05_max)
            dft01_max_6.append(d01_max)

            for p_idx in range(4):
                if pred_cb[p_idx] < 0.01:
                    continue  # Symmetry-forbidden or vanishing path (Supplementary Table 4 footnote a)
                s_dft = np.array(entry["spin_3d_k003"][p_idx]["CB_S_eff"], dtype=float)
                b_bare = res["CB_bulk_field_cart"][p_idx]
                s_ising = res["CB_bulk_spin_pred_cart"][p_idx]
                ang_bare, _ = spin_axis_angle_deg(s_dft, b_bare)
                ang_ising, ang_signed = spin_axis_angle_deg(s_dft, s_ising)
                bare_angles_22.append(ang_bare)
                ising_angles_22.append(ang_ising)
                if not (label == "3AMPY" and p_idx in (0, 1)):
                    ising_angles_20.append(ang_ising)
                    signed_20.append(ang_signed)

    r2_all7 = r2_score(dft05_max_all, pred_max_all)
    r2_28 = r2_score(dft05_paths_all, pred_paths_all)
    r2_6_05 = r2_score(dft05_max_6, pred_max_6)
    r2_6_01 = r2_score(dft01_max_6, pred_max_6)
    med_err_6_05 = float(np.median(np.abs(np.array(pred_max_6) - np.array(dft05_max_6))))
    med_bare_22 = float(np.median(bare_angles_22))
    med_ising_22 = float(np.median(ising_angles_22))
    med_ising_20 = float(np.median(ising_angles_20))
    # All 20 isolated paths share one global helicity sign convention s0 = -1 (signed angle near 180 deg)
    sign_agree_20 = max(sum(a < 90.0 for a in signed_20), sum(a > 90.0 for a in signed_20))

    print("\nSummary Metrics (zero parameters refitted to hybrid crystals):")
    print(f"  All 7 iodides CB max slope (|k| <= 0.05 A^-1):       R^2 = {r2_all7:.4f} (paper: 0.955)")
    print(f"  All 28 directional CB paths (|k| <= 0.05 A^-1):      R^2 = {r2_28:.4f} (paper: 0.963)")
    print(
        f"  Remaining 6 iodides CB max (|k| <= 0.05 A^-1):       R^2 = {r2_6_05:.4f}, "
        f"median err = {med_err_6_05:.4f} eV*A (paper: 0.964, 0.024)"
    )
    print(f"  Remaining 6 iodides CB max (|k| <= 0.01 A^-1):       R^2 = {r2_6_01:.4f} (paper: 0.998)")
    print(
        f"  3D CB spin axis ({len(bare_angles_22)} active paths, |k|=0.03 A^-1): "
        f"bare = {med_bare_22:.2f} deg -> G_CB = {med_ising_22:.2f} deg (paper: 5.9 -> 1.7 deg)"
    )
    print(
        f"  Excl. 3AMPY avoided crossing ({len(ising_angles_20)} paths):            "
        f"G_CB = {med_ising_20:.2f} deg, helicity sign = {sign_agree_20}/{len(ising_angles_20)} (paper: 1.3 deg, 20/20)"
    )

    assert abs(r2_all7 - 0.955) < 0.001
    assert abs(r2_6_05 - 0.964) < 0.001
    assert abs(r2_6_01 - 0.998) < 0.001
    assert len(bare_angles_22) == 22 and sign_agree_20 == 20
    print("\n[PASS] Frozen 14-atom PSST reproduces all blind-test splitting and 3D spin metrics.")


def run_single_structure(structure_path: str, halide: str | None) -> None:
    res = predict_structure_2d_perovskite(structure_path, halide=halide)
    print(f"Structure: {res['structure']}")
    print(f"Detected halide: {res['halide']} | Inorganic layers: {res['n_layers']}")
    for lay in res["per_layer"]:
        m = lay["modes"]
        print(
            f"  Layer {lay['layer_index']}: d_eq={m['d_eq']:.4f} A, d_ax={m['d_ax']:.4f} A, "
            f"phi_z={m['phi_z_deg']:.2f} deg, w={m['tilt_w_deg']:.2f} deg"
        )
    print(f"Bulk CB alpha (4 paths, eV*A): {np.round(res['CB_bulk_alpha'], 4)}  (max = {res['CB_bulk_alpha_max']:.4f})")
    print(f"Bulk VB alpha (4 paths, eV*A): {np.round(res['VB_bulk_alpha'], 4)}  (max = {res['VB_bulk_alpha_max']:.4f})")
    if "CB_staggered_alpha_max" in res:
        print(f"Staggered bilayer CB |b_-| max (eV*A): {res['CB_staggered_alpha_max']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-refitting PSST predictor for 2D hybrid perovskites.")
    parser.add_argument("--structure", type=str, default=None, help="Path to an FHI-aims geometry.in file.")
    parser.add_argument("--halide", type=str, default=None, choices=["Cl", "Br", "I"], help="Override halide species.")
    args = parser.parse_args()
    if args.structure is None:
        run_benchmark()
    else:
        run_single_structure(args.structure, args.halide)


if __name__ == "__main__":
    main()
