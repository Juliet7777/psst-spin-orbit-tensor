# PSST: Parent-Symmetry Spin–Orbit Tensor Framework

Official symmetry-projection scripts, calibrated tensor parameters, and benchmark analysis routines for:

> **From Atomic Distortions to Spin Textures: A Parent-Symmetry Spin–Orbit Tensor Framework**  
> Zhaoyang Zhang, Deyang Liang, Zheng Pan, Ruyi Song\*, and Rundong Zhao\* (2026)

---

## Overview

The Parent-Symmetry Spin–Orbit Tensor (**PSST**) framework maps real-space atomic displacement vectors onto momentum-dependent effective spin–orbit fields $\mathbf{b}(\hat{\mathbf{k}})$ and physical spin textures $\mathbf{S}_{\mathrm{eff}}(\hat{\mathbf{k}}) = s_0 \mathbf{G} \hat{\mathbf{b}}(\hat{\mathbf{k}})$ through symmetry-constrained tensor expansions.

This repository provides lightweight, self-contained Python implementations of all core theoretical and numerical components described in the manuscript:

1. **Exact Reynolds symmetry projectors (`psst/projectors.py`)** — Constructs equivariant linear spin–orbit tensor subspaces directly from group operations for 2D layered perovskites ($G_{32} = D_{4h}\times\{\mathbf{0},\mathbf{t}_{\mathrm{sub}}\}$, 8 invariants), 3D cubic perovskites ($O_h$, 3 invariants including the dipole-free octupolar Dresselhaus channel), and trigonal $\mathrm{1T\text{-}PtSe_2}$ ($D_{3d}$, contrasting $j_z=\pm\tfrac{1}{2}$ against the symmetry-forbidden linear Rashba response $c_z\equiv 0$ of $j_z=\pm\tfrac{3}{2}$).
2. **2D perovskite mode extractor & zero-refitting predictor (`psst/perovskite_2d.py`)** — Automatically identifies corner-sharing $[\mathrm{PbX_4}]^{2-}$ inorganic layers from FHI-aims `geometry.in` crystal structures, builds the Löwdin-orthonormalized bond frame, extracts $G_{32}$ distortion modes, and predicts conduction- and valence-band splittings and 3D spin axes using frozen 14-atom $\mathrm{Cs_2PbX_4}$ ($\mathrm{X}=\mathrm{Cl,Br,I}$) parameters.
3. **Chiral-bilayer four-band diagnostics (`psst/bilayer.py`)** — Evaluates the four-band Hamiltonian, $\Gamma$-point Hellmann–Feynman inversion of scalar ($t_0$) and relativistic ($t_{\mathrm{SOC}}$) interlayer hopping, interdoublet vs. intradoublet splittings, and basis-invariant layer–spin locking $\mathcal{L}$.
4. **Cross-symmetry tensor evaluators (`psst/cross_symmetry.py`)** — Implements the compact equivariant models for 3D cubic $\mathrm{CsPbBr_3}$ ($O_h$), trigonal $\mathrm{1T\text{-}PtSe_2}$ ($D_{3d}$), and lead-free $\mathrm{Cs_2SnI_4}$ ($D_{4h}$).

---

## Repository Structure

```text
psst-spin-orbit-tensor/
├── README.md
├── LICENSE                              # MIT License
├── CITATION.cff                         # Machine-readable citation metadata
├── requirements.txt                     # Minimal dependency (numpy)
├── parameters/
│   ├── cs2pbx4_g32_parameters.json      # Frozen 14-atom Cs2PbX4 (Cl, Br, I) parameters (Supplementary Table 3)
│   └── cross_symmetry_parameters.json   # Calibrated Oh, D3d, and D4h prototype parameters (Supplementary Table 10)
├── data/
│   ├── structures_blind7/               # Experimental geometry.in files for the 7 newly screened lead iodides
│   ├── inventory_47_crystals.csv        # 47-crystal experimental inventory (Supplementary Table 1)
│   ├── blind7_dft_reference.json        # DFT slopes & 3D spin vectors for the 7 lead iodides (Supplementary Table 4)
│   └── chiral_bilayers_reference.json   # DFT diagnostics for the 5 chiral bilayers (Table 1; Supplementary Tables 7–8)
├── psst/
│   ├── __init__.py
│   ├── projectors.py
│   ├── perovskite_2d.py
│   ├── bilayer.py
│   └── cross_symmetry.py
└── scripts/
    ├── 01_verify_reynolds_projectors.py # Verify G32, Oh, and D3d Reynolds projections [Eqs. (3), (6), (10), (S12)–(S13)]
    ├── 02_predict_2d_perovskites.py     # Zero-refitting 7-crystal benchmark & CLI predictor for arbitrary geometry.in
    ├── 03_analyze_chiral_bilayers.py    # Chiral-bilayer four-band & hidden-spin analysis [Table 1, Figs. 3–4]
    ├── 04_verify_cross_symmetry.py      # Cross-symmetry physics verification [Fig. 5]
    └── run_all_demos.py                 # Single-command runner for all verification scripts
```

---

## System Requirements & Installation

- **Operating system:** Platform-independent (tested on Windows 11, Linux, and macOS).
- **Python:** Python 3.9 or later.
- **Dependencies:** `numpy >= 1.20` (no specialized hardware or GPU required).

Install dependencies in a standard Python environment (typically takes < 10 seconds):

```bash
pip install -r requirements.txt
```

---

## Quickstart & Expected Output

Run all four verification and benchmark scripts in a single command (runtime: ~2 seconds on a standard desktop CPU):

```bash
python scripts/run_all_demos.py
```

Expected key outputs verified automatically by assertions:

- **`01_verify_reynolds_projectors.py`**: Confirms exact invariant counts ($G_{32}$: 8, $O_h$: 3, $D_{3d}$ $j_z=\pm\tfrac{1}{2}$: 3) with subspace distances $<10^{-13}$ against the analytic expressions, and verifies $c_z \equiv 0$ (projection norm $<10^{-14}$) for $D_{3d}$ $j_z=\pm\tfrac{3}{2}$.
- **`02_predict_2d_perovskites.py`**: Verifies 16-gauge invariance ($<10^{-12}\ \mathrm{eV\,\text{\AA}}$) across all seven experimental crystal structures and reproduces the zero-refitting benchmark metrics:
  - All 7 iodides CB maximal slope ($|\mathbf{k}|\le 0.05\ \text{\AA}^{-1}$): $R^2 = 0.955$
  - Remaining 6 iodides (excluding S4NH3MBA): $R^2 = 0.964$ ($0.05\ \text{\AA}^{-1}$) and $R^2 = 0.998$ ($0.01\ \text{\AA}^{-1}$)
  - 28 directional CB paths: $R^2 = 0.963$
  - 3D CB spin-axis median error across 22 active paths: $5.9^\circ$ (bare field) $\to 1.7^\circ$ ($\mathbf{G}_{\mathrm{CB}}$), and $1.3^\circ$ with 20/20 helicity sign agreement excluding 3AMPY's avoided crossing.
- **`03_analyze_chiral_bilayers.py`**: Reproduces Table 1 $\Gamma$-point hopping inversions, the $\sim 41\ \mathrm{meV}$ interdoublet vs. sub-$0.1\ \mathrm{meV}$ intradoublet separation in $(S\text{-}\mathrm{MBA})_2\mathrm{PbI_4}$, and the basis-invariant layer–spin locking $\mathcal{L}$ in quenched bilayers.
- **`04_verify_cross_symmetry.py`**: Verifies the 14-fold CB/VB octupolar coupling contrast in cubic $\mathrm{CsPbBr_3}$, the $>500$-fold double-group selection rule in $\mathrm{1T\text{-}PtSe_2}$, and the persistent CB/VB channel inversion in lead-free $\mathrm{Cs_2SnI_4}$.

### Predicting a Custom 2D Perovskite Structure

To run zero-refitting PSST predictions on any 2D corner-sharing $[\mathrm{PbX_4}]^{2-}$ ($\mathrm{X}=\mathrm{Cl,Br,I}$) FHI-aims `geometry.in` structure:

```bash
python scripts/02_predict_2d_perovskites.py --structure data/structures_blind7/MC3I.geometry.in --halide I
```

---

## License

This code is released under the **MIT License** (see [`LICENSE`](LICENSE)).

## Citation

If you use this code or the calibrated PSST parameters in your research, please cite the accompanying manuscript (and the Zenodo archive DOI once published). See [`CITATION.cff`](CITATION.cff) for machine-readable metadata.
