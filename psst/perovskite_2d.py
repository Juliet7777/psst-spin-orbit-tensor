"""2D A2MX4 perovskite PSST geometry extractor and zero-refitting predictor.

Implements Supplementary Note 2 (bond-frame construction Eq. S3, G_32 distortion
mode extraction Eqs. S4-S5) and Main Text Eqs. (1), (6), and (7) together with
Supplementary Eqs. (S6)-(S7) using frozen 14-atom Cs2PbX4 parameters.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
import numpy as np

_IMAGES_3D = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=float)
_DEFAULT_PARAM_PATH = Path(__file__).resolve().parent.parent / "parameters" / "cs2pbx4_g32_parameters.json"


def load_cs2pbx4_parameters(path: Path | str | None = None) -> dict:
    """Load calibrated 14-atom Cs2PbX4 (Cl, Br, I) parameters (Supplementary Table 3)."""
    p = Path(path) if path is not None else _DEFAULT_PARAM_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def read_aims_geometry(path: Path | str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Parse an FHI-aims geometry.in file into (lattice_3x3, positions_Nx3, species_list)."""
    lat, pos, sp = [], [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        tokens = line.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        if tokens[0] == "lattice_vector":
            lat.append([float(x) for x in tokens[1:4]])
        elif tokens[0] == "atom":
            pos.append([float(x) for x in tokens[1:4]])
            sp.append(tokens[4])
        elif tokens[0] == "atom_frac":
            frac = np.array([float(x) for x in tokens[1:4]], dtype=float)
            pos.append((frac @ np.array(lat, dtype=float)).tolist())
            sp.append(tokens[4])
    return np.array(lat, dtype=float), np.array(pos, dtype=float), sp


def minimum_image_vector(vec: np.ndarray, lat: np.ndarray, inv_lat: np.ndarray) -> np.ndarray:
    """Compute exact shortest periodic image of a displacement vector."""
    frac = vec @ inv_lat
    frac -= np.round(frac)
    candidates = (frac + _IMAGES_3D) @ lat
    return candidates[int(np.argmin(np.linalg.norm(candidates, axis=1)))]


def detect_inorganic_layers(
    lat: np.ndarray,
    pos: np.ndarray,
    species: list[str],
    metal: str = "Pb",
    halide: str | None = None,
    cutoff_A: float = 3.85,
) -> tuple[list[list[int]], list[int], str, tuple[int, int, int]]:
    """Automatically partition corner-sharing [MX4] layers and exclude organic halides.

    Follows Supplementary Note 2.2:
      - Longest primitive lattice vector defines the stacking axis.
      - Six nearest halides within d(M-X) < 3.85 A define each octahedron.
      - Connected components of the bridging M-X-M graph separate individual sheets.
    """
    inv_lat = np.linalg.inv(lat)

    metal_idx = [i for i, s in enumerate(species) if s == metal]
    if not metal_idx:
        raise ValueError(f"No metal atoms of species '{metal}' found in structure.")

    # Auto-detect coordinating halide if not explicitly specified
    if halide is None:
        counts = {"I": 0, "Br": 0, "Cl": 0}
        for h in counts:
            h_idx = [i for i, s in enumerate(species) if s == h]
            if not h_idx:
                continue
            for m in metal_idx:
                for j in h_idx:
                    if np.linalg.norm(minimum_image_vector(pos[j] - pos[m], lat, inv_lat)) < cutoff_A:
                        counts[h] += 1
        halide = max(counts, key=counts.get)
        if counts[halide] == 0:
            raise ValueError(f"No coordinating halides (Cl/Br/I) found within {cutoff_A} A of {metal}.")

    all_hal_idx = [i for i, s in enumerate(species) if s == halide]
    inorg_hal_set: set[int] = set()
    hal_to_metals: dict[int, list[int]] = {}
    for m in metal_idx:
        dists = sorted(
            (float(np.linalg.norm(minimum_image_vector(pos[j] - pos[m], lat, inv_lat))), j)
            for j in all_hal_idx
        )
        oct_hal = [j for d, j in dists[:6] if d < cutoff_A]
        if len(oct_hal) != 6:
            raise ValueError(f"Metal index {m} has {len(oct_hal)} halides within {cutoff_A} A (expected 6).")
        for j in oct_hal:
            inorg_hal_set.add(j)
            hal_to_metals.setdefault(j, []).append(m)

    # Identify exact sheet normal via SVD of all equatorial bridging M-X_eq bond vectors
    eq_bond_vecs = []
    adj: dict[int, set[int]] = {m: set() for m in metal_idx}
    for j, ms in hal_to_metals.items():
        if len(ms) == 2:
            a, b = ms
            adj[a].add(b)
            adj[b].add(a)
            eq_bond_vecs.append(minimum_image_vector(pos[j] - pos[a], lat, inv_lat))
            eq_bond_vecs.append(minimum_image_vector(pos[j] - pos[b], lat, inv_lat))
    if not eq_bond_vecs:
        raise ValueError("No equatorial M-X-M bridges found; structure is not a 2D corner-sharing sheet.")

    _, _, vh = np.linalg.svd(np.asarray(eq_bond_vecs, dtype=float), full_matrices=False)
    sheet_normal = vh[-1]
    lat_units = lat / np.linalg.norm(lat, axis=1, keepdims=True)
    stack_axis = int(np.argmax(np.abs(lat_units @ sheet_normal)))
    inplane_axes = [i for i in range(3) if i != stack_axis]
    axis_order = (inplane_axes[0], inplane_axes[1], stack_axis)

    visited: set[int] = set()
    layers: list[list[int]] = []
    for m in metal_idx:
        if m in visited:
            continue
        comp: list[int] = []
        queue = [m]
        visited.add(m)
        while queue:
            u = queue.pop(0)
            comp.append(u)
            for v in sorted(adj[u]):
                if v not in visited:
                    visited.add(v)
                    queue.append(v)
        layers.append(sorted(comp))

    return layers, sorted(inorg_hal_set), halide, axis_order


def build_bond_frame_and_sublattices(
    lat: np.ndarray,
    pos: np.ndarray,
    metal_indices: list[int],
    inorg_halide_indices: list[int],
    axis_order: tuple[int, int, int] = (0, 1, 2),
    swap_ab: bool = False,
    c4_rot: int = 0,
    flip_z: bool = False,
):
    """Construct checkerboard sublattices (A, B) and Löwdin bond frame (e1, e2, ez) [Eq. S3]."""
    inv_lat = np.linalg.inv(lat)
    a0, a1, a_st = lat[axis_order[0]], lat[axis_order[1]], lat[axis_order[2]]
    n_hat = np.cross(a0, a1)
    n_hat /= np.linalg.norm(n_hat)
    if np.dot(n_hat, a_st) < 0.0:
        n_hat = -n_hat

    m_neigh: dict[int, list[int]] = {}
    for p in metal_indices:
        ds = sorted(
            (float(np.linalg.norm(minimum_image_vector(pos[j] - pos[p], lat, inv_lat))), j)
            for j in inorg_halide_indices
        )
        m_neigh[p] = [j for _, j in ds[:6]]

    h_deg: dict[int, list[int]] = {}
    for p in metal_indices:
        for j in m_neigh[p]:
            h_deg.setdefault(j, []).append(p)
    eq_all = sorted(j for j, ps in h_deg.items() if len(ps) == 2)
    ax_by_m = {p: sorted(j for j in m_neigh[p] if len(h_deg[j]) == 1) for p in metal_indices}

    # Exact bipartite 2-coloring into checkerboard sublattices A and B
    adj: dict[int, set[int]] = {p: set() for p in metal_indices}
    for j in eq_all:
        pa, pb = h_deg[j]
        adj[pa].add(pb)
        adj[pb].add(pa)

    color = {metal_indices[0]: 0}
    queue = [metal_indices[0]]
    while queue:
        u = queue.pop(0)
        for v in adj[u]:
            if v not in color:
                color[v] = 1 - color[u]
                queue.append(v)
            elif color[v] != 1 - color[u]:
                raise ValueError("Equatorial M-X-M bridging graph is not bipartite.")

    sub_A = sorted(p for p, c in color.items() if c == 0)
    sub_B = sorted(p for p, c in color.items() if c == 1)
    if swap_ab:
        sub_A, sub_B = sub_B, sub_A
    if len(sub_A) != len(sub_B):
        raise ValueError(f"Unbalanced checkerboard sublattices: |A|={len(sub_A)}, |B|={len(sub_B)}.")

    # Symmetrically average all nearest-neighbor in-plane M-M vectors over A U B
    nn_vecs = []
    for p1 in metal_indices:
        for p2 in adj[p1]:
            dv = minimum_image_vector(pos[p2] - pos[p1], lat, inv_lat)
            for s0 in (-1, 0, 1):
                for s1 in (-1, 0, 1):
                    v = dv + s0 * a0 + s1 * a1
                    vin = v - np.dot(v, n_hat) * n_hat
                    norm_in = float(np.linalg.norm(vin))
                    if 4.5 < norm_in < 7.5:
                        nn_vecs.append(vin)
    nn_units = [v / np.linalg.norm(v) for v in nn_vecs]
    seed_e1 = max(nn_units, key=lambda u: u[0] + 0.01 * u[1])
    e1_raw = np.sum([u if np.dot(u, seed_e1) > 0 else -u for u in nn_units if abs(np.dot(u, seed_e1)) > 0.7], axis=0)
    u1_tmp = e1_raw / np.linalg.norm(e1_raw)
    rem = [u for u in nn_units if abs(np.dot(u, u1_tmp)) < 0.3]
    seed_e2 = max(rem, key=lambda u: np.dot(np.cross(u1_tmp, u), n_hat))
    e2_raw = np.sum([u if np.dot(u, seed_e2) > 0 else -u for u in rem], axis=0)

    # Symmetric Löwdin orthonormalization [Supplementary Eq. (S3)]
    u1 = e1_raw / np.linalg.norm(e1_raw)
    u2 = e2_raw / np.linalg.norm(e2_raw)
    m_plus = (u1 + u2) / np.linalg.norm(u1 + u2)
    m_minus = (u1 - u2) / np.linalg.norm(u1 - u2)
    e1 = (m_plus + m_minus) / np.sqrt(2.0)
    e2 = (m_plus - m_minus) / np.sqrt(2.0)
    if np.dot(np.cross(e1, e2), n_hat) < 0.0:
        e2 = -e2
    ez = n_hat.copy()

    # Optional symmetry gauge transformations for automated invariance checks
    for _ in range(c4_rot % 4):
        e1, e2 = e2.copy(), -e1.copy()
    if flip_z:
        e2, ez = -e2.copy(), -ez.copy()

    M_bond = np.vstack([e1, e2, ez])
    assert np.linalg.norm(M_bond @ M_bond.T - np.eye(3)) < 1e-12
    assert np.linalg.det(M_bond) > 0.999999
    return sub_A, sub_B, M_bond, m_neigh, h_deg, ax_by_m


def extract_layer_modes(
    lat: np.ndarray,
    pos: np.ndarray,
    metal_indices: list[int],
    inorg_halide_indices: list[int],
    axis_order: tuple[int, int, int] = (0, 1, 2),
    swap_ab: bool = False,
    c4_rot: int = 0,
    flip_z: bool = False,
) -> tuple[dict, np.ndarray]:
    """Extract all G_32 inversion-odd and inversion-even distortion modes [Eqs. S4-S5]."""
    inv_lat = np.linalg.inv(lat)
    sub_A, sub_B, M_bond, m_neigh, h_deg, ax_by_m = build_bond_frame_and_sublattices(
        lat, pos, metal_indices, inorg_halide_indices,
        axis_order=axis_order, swap_ab=swap_ab, c4_rot=c4_rot, flip_z=flip_z,
    )

    per_site: dict[int, dict[str, np.ndarray]] = {}
    eq_bonds, ax_bonds = [], []
    for p in metal_indices:
        eq_p = [j for j in m_neigh[p] if len(h_deg[j]) == 2]
        vecs = [M_bond @ minimum_image_vector(pos[j] - pos[p], lat, inv_lat) for j in eq_p]
        vp_p1 = max(vecs, key=lambda v: v[0])
        vp_m1 = min(vecs, key=lambda v: v[0])
        rem_v = [v for v in vecs if not (np.allclose(v, vp_p1) or np.allclose(v, vp_m1))]
        vp_p2 = max(rem_v, key=lambda v: v[1])
        vp_m2 = min(rem_v, key=lambda v: v[1])
        eq_bonds.extend([float(np.linalg.norm(v)) for v in (vp_p1, vp_m1, vp_p2, vp_m2)])

        vas = sorted(
            [M_bond @ minimum_image_vector(pos[j] - pos[p], lat, inv_lat) for j in ax_by_m[p]],
            key=lambda v: -v[2],
        )
        ax_bonds.extend([float(np.linalg.norm(v)) for v in vas])

        per_site[p] = {
            "c1": 0.5 * (vp_p1 + vp_m1),
            "c2": 0.5 * (vp_p2 + vp_m2),
            "d1": 0.5 * (vp_p1 - vp_m1),
            "d2": 0.5 * (vp_p2 - vp_m2),
            "q": 0.5 * (vas[0] + vas[1]),
        }

    def mean_sub(sub: list[int], key: str) -> np.ndarray:
        return np.mean([per_site[p][key] for p in sub], axis=0)

    d_eq = float(np.mean(eq_bonds))
    d_ax = float(np.mean(ax_bonds))

    c1_A, c1_B = mean_sub(sub_A, "c1"), mean_sub(sub_B, "c1")
    c2_A, c2_B = mean_sub(sub_A, "c2"), mean_sub(sub_B, "c2")
    d1_A, d1_B = mean_sub(sub_A, "d1"), mean_sub(sub_B, "d1")
    d2_A, d2_B = mean_sub(sub_A, "d2"), mean_sub(sub_B, "d2")
    q_A, q_B = mean_sub(sub_A, "q"), mean_sub(sub_B, "q")

    f1 = 0.5 * (c1_A + c1_B)
    f2 = 0.5 * (c2_A + c2_B)
    A_pb = 0.25 * ((c1_B - c1_A) + (c2_B - c2_A))
    F = 0.5 * (q_A + q_B)
    Q_st = 0.5 * (q_A - q_B)

    delta1 = 0.5 * (d1_A - d1_B)
    delta2 = 0.5 * (d2_A - d2_B)
    r_z = float((delta1[1] - delta2[0]) / (2.0 * d_eq))
    w1 = float(delta2[2] / d_eq)
    w2 = float(-delta1[2] / d_eq)

    modes = {
        "d_eq": d_eq,
        "d_ax": d_ax,
        "f1_par": float(f1[0]),
        "f2_par": float(f2[1]),
        "f1_perp": float(f1[1]),
        "f2_perp": float(f2[0]),
        "f1_z": float(f1[2]),
        "f2_z": float(f2[2]),
        "fz_plus": float(0.5 * (f1[2] + f2[2])),
        "fz_minus": float(0.5 * (f1[2] - f2[2])),
        "F": F.tolist(),
        "Q_st": Q_st.tolist(),
        "A_pb": A_pb.tolist(),
        "r_z": r_z,
        "omega": [w1, w2],
        "phi_z_deg": float(np.degrees(np.arcsin(np.clip(abs(r_z), 0.0, 0.999999)))),
        "tilt_w_deg": float(np.degrees(np.arcsin(np.clip(np.hypot(w1, w2), 0.0, 0.999999)))),
    }
    return modes, M_bond


def evaluate_layer_fields(
    modes: dict,
    k_cart: np.ndarray,
    M_bond: np.ndarray,
    halide: str,
    params_db: dict | None = None,
    use_arcsin_phi: bool = False,
) -> dict:
    """Evaluate frozen PSST CB and VB effective spin-orbit fields b(k_hat) [Eqs. 6-7, S6-S7].

    Parameters
    ----------
    modes : dict
        Output from `extract_layer_modes`.
    k_cart : ndarray, shape (M, 3)
        Unit momentum directions in Cartesian coordinates.
    M_bond : ndarray, shape (3, 3)
        Bond-frame rotation matrix with rows (e1, e2, ez).
    halide : {"Cl", "Br", "I"}
        Coordinating halide species.
    use_arcsin_phi : bool
        If False (default), uses phi = |r_z| in Gaussian decay as in the frozen blind-test
        evaluation (matches arcsin(|r_z|) within 3% for |phi_z| <= 15 deg; Supplementary Note 2.2).
    """
    db = params_db if params_db is not None else load_cs2pbx4_parameters()
    hp = db["halides"][halide]
    ref = hp["reference_lengths_A"]
    Cc = hp["CB"]
    Cv = hp["VB"]

    kh_bond = (M_bond @ np.asarray(k_cart, dtype=float).T).T[:, :2]
    k1, k2 = kh_bond[:, 0], kh_bond[:, 1]

    r_z = float(modes["r_z"])
    phi_rad = float(np.arcsin(np.clip(abs(r_z), 0.0, 0.999))) if use_arcsin_phi else abs(r_z)
    w1, w2 = float(modes["omega"][0]), float(modes["omega"][1])
    w_rad = float(np.arcsin(np.clip(np.hypot(w1, w2), 0.0, 0.999)))

    F1, F2, Fz = modes["F"]
    Q1, Q2, Qz = modes["Q_st"]
    A1, A2, _ = modes["A_pb"]
    fzp = float(modes["fz_plus"])
    fzm = float(modes["fz_minus"])

    # --- Conduction band (CB): bond-length scaling + dedicated fz+- decay + H3 ---
    B_cb = float(
        (modes["d_eq"] / ref["d_eq0"]) ** (-Cc["p_eq"])
        * (modes["d_ax"] / ref["d_ax0"]) ** (-Cc["p_ax"])
    )
    lam_p_c = float(np.exp(-Cc["lam_rot_perp"] * phi_rad**2 - Cc["lam_tilt_perp"] * w_rad**2))
    lam_l_c = float(np.exp(-Cc["lam_rot_par"] * phi_rad**2 - Cc["lam_tilt_par"] * w_rad**2))
    lam_F_c = float(np.exp(-Cc["lam_rot_F"] * phi_rad**2 - Cc["lam_tilt_F"] * w_rad**2))
    lam_zm_c = float(np.exp(-Cc["lam_rot_zm"] * phi_rad**2 - Cc["lam_tilt_zm"] * w_rad**2))
    lam_zp_c = float(np.exp(-Cc["lam_rot_zp"] * phi_rad**2 - Cc["lam_tilt_zp"] * w_rad**2))

    c_sum = Cc["c_zd"] + Cc["c_zc"]
    c_dif = Cc["c_zd"] - Cc["c_zc"]
    b1_c = B_cb * ((lam_zp_c * c_sum * fzp - lam_zm_c * c_dif * fzm) * k2 + lam_F_c * Cc["c_Fz"] * Fz * k2)
    b2_c = B_cb * (-(lam_zp_c * c_sum * fzp + lam_zm_c * c_dif * fzm) * k1 - lam_F_c * Cc["c_Fz"] * Fz * k1)
    bz_c = B_cb * (
        lam_p_c * Cc["c_perp"] * (modes["f1_perp"] * k1 - modes["f2_perp"] * k2)
        + lam_l_c * Cc["c_par"] * (modes["f2_par"] * k1 - modes["f1_par"] * k2)
        + lam_F_c * Cc["c_Fxy"] * (F2 * k1 - F1 * k2)
        + lam_p_c * Cc["kappa_rotQ"] * r_z * (Q1 * k1 + Q2 * k2)
        + lam_p_c * Cc["kappa_rotA"] * r_z * (A1 * k1 + A2 * k2)
        + lam_p_c * Cc["kappa_tiltQz"] * Qz * (w1 * k1 + w2 * k2)
        + lam_p_c * Cc["kappa_H3_bare"] * r_z * fzm * (w1 * k2 + w2 * k1)
    )
    cb_bond = np.stack([b1_c, b2_c, bz_c], axis=1)
    cb_cart = (M_bond.T @ cb_bond.T).T

    # --- Valence band (VB): B_VB = 1 for hybrid crystals (Supplementary Note 5) ---
    lam_p_v = float(np.exp(-Cv["lam_rot_perp"] * phi_rad**2 - Cv["lam_tilt_perp"] * w_rad**2))
    lam_l_v = float(np.exp(-Cv["lam_rot_par"] * phi_rad**2 - Cv["lam_tilt_par"] * w_rad**2))
    lam_F_v = float(np.exp(-Cv["lam_rot_F"] * phi_rad**2 - Cv["lam_tilt_F"] * w_rad**2))

    b1_v = lam_p_v * (Cv["c_zd"] * modes["f2_z"] + Cv["c_zc"] * modes["f1_z"]) * k2 + lam_F_v * Cv["c_Fz"] * Fz * k2
    b2_v = -lam_p_v * (Cv["c_zd"] * modes["f1_z"] + Cv["c_zc"] * modes["f2_z"]) * k1 - lam_F_v * Cv["c_Fz"] * Fz * k1
    bz_v = (
        lam_p_v * Cv["c_perp"] * (modes["f1_perp"] * k1 - modes["f2_perp"] * k2)
        + lam_l_v * Cv["c_par"] * (modes["f2_par"] * k1 - modes["f1_par"] * k2)
        + lam_F_v * Cv["c_Fxy"] * (F2 * k1 - F1 * k2)
        + lam_p_v * Cv["kappa_rotQ"] * r_z * (Q1 * k1 + Q2 * k2)
        + lam_p_v * Cv["kappa_rotA"] * r_z * (A1 * k1 + A2 * k2)
        + lam_p_v * Cv["kappa_tiltQz"] * Qz * (w1 * k1 + w2 * k2)
    )
    vb_bond = np.stack([b1_v, b2_v, bz_v], axis=1)
    vb_cart = (M_bond.T @ vb_bond.T).T

    # Physical CB spin direction via uniaxial spin-response tensor G_CB [Eq. (1)]
    g_cb = db["spin_response_tensor"]["CB_Pb_halide"]
    G_bond = np.diag([g_cb["g_par"], g_cb["g_par"], g_cb["g_perp"]])
    cb_norm = np.linalg.norm(cb_cart, axis=1, keepdims=True)
    cb_unit_bond = np.where(cb_norm > 1e-12, cb_bond / np.maximum(cb_norm, 1e-12), 0.0)
    cb_spin_cart = (M_bond.T @ (G_bond @ cb_unit_bond.T)).T

    return {
        "CB_field_cart": cb_cart,
        "CB_alpha": np.linalg.norm(cb_cart, axis=1),
        "CB_spin_pred_cart": cb_spin_cart,
        "VB_field_cart": vb_cart,
        "VB_alpha": np.linalg.norm(vb_cart, axis=1),
    }


def predict_structure_2d_perovskite(
    structure_path: Path | str,
    halide: str | None = None,
    k_directions_cart: np.ndarray | None = None,
    params_db: dict | None = None,
) -> dict:
    """End-to-end zero-refitting PSST prediction directly from an FHI-aims geometry.in file.

    Automatically detects inorganic [PbX4] layers, constructs symmetry-aligned bond frames,
    extracts G_32 modes, and evaluates both per-layer and bulk-coupled CB/VB effective fields.
    """
    lat, pos, species = read_aims_geometry(structure_path)
    layers, inorg_hal, det_hal, axis_order = detect_inorganic_layers(lat, pos, species, halide=halide)
    db = params_db if params_db is not None else load_cs2pbx4_parameters()

    # Default four in-plane paths: e1, e2, (e1+e2)/sqrt(2), (-e1+e2)/sqrt(2)
    if k_directions_cart is None:
        _, M_ref = extract_layer_modes(lat, pos, layers[0], inorg_hal, axis_order=axis_order)
        e1, e2 = M_ref[0], M_ref[1]
        k_directions_cart = np.vstack(
            [e1, e2, (e1 + e2) / np.sqrt(2.0), (-e1 + e2) / np.sqrt(2.0)]
        )
    else:
        k_directions_cart = np.asarray(k_directions_cart, dtype=float)

    per_layer = []
    for li, m_idx in enumerate(layers):
        modes, M_bond = extract_layer_modes(lat, pos, m_idx, inorg_hal, axis_order=axis_order)
        ev = evaluate_layer_fields(modes, k_directions_cart, M_bond, det_hal, params_db=db)
        per_layer.append({"layer_index": li, "modes": modes, "M_bond": M_bond, **ev})

    # Bulk symmetric field b_+ = mean over layers (exact first-order bulk field in scalar-coupled bilayers)
    cb_bulk = np.mean([x["CB_field_cart"] for x in per_layer], axis=0)
    vb_bulk = np.mean([x["VB_field_cart"] for x in per_layer], axis=0)

    # Apply uniaxial G_CB to bulk effective field in the layer-normal frame
    M0 = per_layer[0]["M_bond"]
    g_cb = db["spin_response_tensor"]["CB_Pb_halide"]
    G_cart = M0.T @ np.diag([g_cb["g_par"], g_cb["g_par"], g_cb["g_perp"]]) @ M0
    cb_bulk_norm = np.linalg.norm(cb_bulk, axis=1, keepdims=True)
    cb_bulk_unit = np.where(cb_bulk_norm > 1e-12, cb_bulk / np.maximum(cb_bulk_norm, 1e-12), 0.0)
    cb_spin_bulk = (G_cart @ cb_bulk_unit.T).T

    result = {
        "structure": str(structure_path),
        "halide": det_hal,
        "n_layers": len(layers),
        "k_directions_cart": k_directions_cart,
        "per_layer": per_layer,
        "CB_bulk_field_cart": cb_bulk,
        "CB_bulk_alpha": np.linalg.norm(cb_bulk, axis=1),
        "CB_bulk_alpha_max": float(np.max(np.linalg.norm(cb_bulk, axis=1))),
        "CB_bulk_spin_pred_cart": cb_spin_bulk,
        "VB_bulk_field_cart": vb_bulk,
        "VB_bulk_alpha": np.linalg.norm(vb_bulk, axis=1),
        "VB_bulk_alpha_max": float(np.max(np.linalg.norm(vb_bulk, axis=1))),
    }
    if len(layers) == 2:
        cb_stag = 0.5 * (per_layer[0]["CB_field_cart"] - per_layer[1]["CB_field_cart"])
        result["CB_staggered_field_cart"] = cb_stag
        result["CB_staggered_alpha_max"] = float(np.max(np.linalg.norm(cb_stag, axis=1)))
    return result
