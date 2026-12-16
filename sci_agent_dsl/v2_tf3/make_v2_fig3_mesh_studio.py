"""Studio-Grade Phong-Shaded 3D Anatomical Counterexample Renderer (Figure 3).

Reconstructs smooth triangulated 3D surface meshes from real ToothFairy3 CBCT label surfaces
via Z-slice angular lofting + Laplacian smoothing, rendered with directional Phong shading,
clean studio white background (zero grey Matplotlib 3D box panes), translucent enamel crowns,
pearlescent roots, smooth tubular crimson mandibular canal, and exact 3D clearance calipers.

Writes:
- results/v2_tf3/fig_v2_3d_counterexamples.pdf
- results/v2_tf3/fig_v2_3d_counterexamples.png
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LightSource, to_rgb
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from sci_agent_dsl.v2_tf3.counterfactual import transplant_donor_root


def _loft_smooth_tooth_mesh(
    pts: np.ndarray, n_z: int = 26, n_theta: int = 32
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a smooth triangulated 3D mesh from a tooth surface point cloud via angular Z-slice lofting."""
    z_min, z_max = float(np.percentile(pts[:, 2], 1)), float(np.percentile(pts[:, 2], 99))
    z_bins = np.linspace(z_min, z_max, n_z)
    dz = (z_max - z_min) / max(n_z - 1, 1)
    thetas = np.linspace(-np.pi, np.pi, n_theta, endpoint=False)

    rings = np.zeros((n_z, n_theta, 3), dtype=np.float64)
    valid_mask = np.zeros(n_z, dtype=bool)

    for iz, zc in enumerate(z_bins):
        sl = pts[np.abs(pts[:, 2] - zc) <= 1.25 * dz]
        if len(sl) < 8:
            continue
        valid_mask[iz] = True
        cx, cy = float(np.mean(sl[:, 0])), float(np.mean(sl[:, 1]))
        ang = np.arctan2(sl[:, 1] - cy, sl[:, 0] - cx)
        rad = np.sqrt((sl[:, 0] - cx) ** 2 + (sl[:, 1] - cy) ** 2)

        r_ring = np.zeros(n_theta)
        for it, th in enumerate(thetas):
            d_ang = np.abs(np.arctan2(np.sin(ang - th), np.cos(ang - th)))
            near = rad[d_ang <= (2.2 * np.pi / n_theta)]
            r_ring[it] = float(np.percentile(near, 85)) if len(near) > 0 else float(np.median(rad))
        r_ring = gaussian_filter1d(r_ring, sigma=1.1, mode="wrap")
        rings[iz, :, 0] = cx + r_ring * np.cos(thetas)
        rings[iz, :, 1] = cy + r_ring * np.sin(thetas)
        rings[iz, :, 2] = zc

    # Keep valid slices and smooth along Z
    v_idx = np.where(valid_mask)[0]
    rings = rings[v_idx]
    for c in range(3):
        rings[:, :, c] = gaussian_filter1d(rings[:, :, c], sigma=0.8, axis=0, mode="nearest")

    nz_v = rings.shape[0]
    tris = []
    for iz in range(nz_v - 1):
        for it in range(n_theta):
            it_n = (it + 1) % n_theta
            p00 = rings[iz, it]
            p01 = rings[iz, it_n]
            p10 = rings[iz + 1, it]
            p11 = rings[iz + 1, it_n]
            tris.append([p00, p01, p11])
            tris.append([p00, p11, p10])

    # Top and bottom caps
    c_bot = np.mean(rings[0], axis=0)
    c_top = np.mean(rings[-1], axis=0)
    for it in range(n_theta):
        it_n = (it + 1) % n_theta
        tris.append([c_bot, rings[0, it_n], rings[0, it]])
        tris.append([c_top, rings[-1, it], rings[-1, it_n]])

    return np.array(tris, dtype=np.float64), rings


def _build_canal_tube_mesh(canal_pts: np.ndarray, n_seg: int = 36, n_rad: int = 12, radius: float = 1.35) -> np.ndarray:
    """Build a smooth tubular 3D mesh along the mandibular nerve canal centerline."""
    # Sort along dominant horizontal axis (Y anteroposterior)
    order = np.argsort(canal_pts[:, 1])
    pts_s = canal_pts[order]
    bins = np.linspace(0, len(pts_s) - 1, n_seg).astype(int)
    center = np.zeros((n_seg, 3))
    w = max(1, len(pts_s) // n_seg)
    for i, b in enumerate(bins):
        lo, hi = max(0, b - w), min(len(pts_s), b + w + 1)
        center[i] = np.mean(pts_s[lo:hi], axis=0)
    for c in range(3):
        center[:, c] = gaussian_filter1d(center[:, c], sigma=1.8, mode="nearest")

    thetas = np.linspace(0, 2 * np.pi, n_rad, endpoint=False)
    rings = np.zeros((n_seg, n_rad, 3))
    for i in range(n_seg):
        t_vec = center[min(i + 1, n_seg - 1)] - center[max(i - 1, 0)]
        t_vec = t_vec / (np.linalg.norm(t_vec) + 1e-8)
        up = np.array([0.0, 0.0, 1.0]) if abs(t_vec[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        n1 = np.cross(t_vec, up)
        n1 /= np.linalg.norm(n1) + 1e-8
        n2 = np.cross(t_vec, n1)
        for it, th in enumerate(thetas):
            rings[i, it] = center[i] + radius * (np.cos(th) * n1 + np.sin(th) * n2)

    tris = []
    for i in range(n_seg - 1):
        for it in range(n_rad):
            it_n = (it + 1) % n_rad
            tris.append([rings[i, it], rings[i, it_n], rings[i + 1, it_n]])
            tris.append([rings[i, it], rings[i + 1, it_n], rings[i + 1, it]])
    return np.array(tris, dtype=np.float64)


def _shade_triangles(tris: np.ndarray, base_hex: str, alpha: float = 0.95) -> np.ndarray:
    """Compute crisp directional Phong/Lambertian face colors for 3D triangles."""
    v1 = tris[:, 1] - tris[:, 0]
    v2 = tris[:, 2] - tris[:, 0]
    normals = np.cross(v1, v2)
    norms = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-10
    normals = normals / norms

    light1 = np.array([0.45, -0.55, 0.70])
    light1 /= np.linalg.norm(light1)
    light2 = np.array([-0.55, 0.35, 0.45])
    light2 /= np.linalg.norm(light2)

    diff1 = np.clip(np.abs(normals @ light1), 0.0, 1.0)
    diff2 = np.clip(np.abs(normals @ light2), 0.0, 1.0)
    spec = np.clip(diff1, 0.0, 1.0) ** 8 * 0.22
    intensity = np.clip(0.32 + 0.58 * diff1 + 0.22 * diff2, 0.25, 1.05)

    rgb = np.array(to_rgb(base_hex))
    colors = np.zeros((len(tris), 4))
    for c in range(3):
        colors[:, c] = np.clip(rgb[c] * intensity + spec, 0.0, 1.0)
    colors[:, 3] = alpha
    return colors


def _add_shaded_tooth(ax, pts: np.ndarray, z_top: float, crown_hex: str, root_hex: str, root_alpha: float = 0.92):
    tris, _ = _loft_smooth_tooth_mesh(pts)
    z_mid = np.mean(tris[:, :, 2], axis=1)
    is_crown = z_mid >= (z_top - 5.0)
    if np.any(is_crown):
        tc = tris[is_crown]
        fc = _shade_triangles(tc, crown_hex, alpha=0.95)
        ax.add_collection3d(Poly3DCollection(tc, facecolors=fc, edgecolors="none", antialiased=True))
    if np.any(~is_crown):
        tr = tris[~is_crown]
        fr = _shade_triangles(tr, root_hex, alpha=root_alpha)
        ax.add_collection3d(Poly3DCollection(tr, facecolors=fr, edgecolors="none", antialiased=True))


def _closest_pair(pts_a: np.ndarray, pts_b: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    tb = cKDTree(pts_b)
    dists, idx = tb.query(pts_a, k=1)
    i_min = int(np.argmin(dists))
    return float(dists[i_min]), pts_a[i_min], pts_b[idx[i_min]]


def _style_studio_3d(ax, all_pts: np.ndarray, title: str, badge_text: str, badge_col: str):
    ax.set_facecolor("white")
    ax.set_axis_off()
    ax.view_init(elev=10, azim=12)

    lo = np.min(all_pts, axis=0)
    hi = np.max(all_pts, axis=0)
    mid = 0.5 * (lo + hi)
    span = float(np.max(hi - lo)) * 0.54
    ax.set_xlim(mid[0] - span, mid[0] + span)
    ax.set_ylim(mid[1] - span, mid[1] + span)
    ax.set_zlim(mid[2] - span * 0.85, mid[2] + span * 0.85)

    ax.set_title(title, fontsize=8.0, fontweight="bold", pad=-4, color="#1B365D")
    ax.text2D(
        0.5,
        0.04,
        badge_text,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.8,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_col, edgecolor="none"),
    )


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    res_dir = root / "results" / "v2_tf3"
    cache_pkl = root / "data" / "toothfairy3" / "hemijaws_527_cache.pkl"

    with cache_pkl.open("rb") as f:
        all_hjs: List[Dict[str, Any]] = pickle.load(f)
    hj_map = {(h["scan_id"], h["side"]): h for h in all_hjs}
    records = [
        json.loads(l)
        for l in (res_dir / "tf3_full527_5mm_records.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    rec_map = {(r["scan_id"], r["side"]): r for r in records}

    cases = [("F_059", "R"), ("P_338", "R")]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(8.6, 5.2), dpi=300, facecolor="white")
    gs = fig.add_gridspec(2, 2, wspace=0.04, hspace=0.14)

    C_CROWN_M1 = "#2E6DA4"  # Deep clinical enamel blue
    C_ROOT_M1 = "#8CBCE0"   # Translucent pearlescent blue root
    C_CROWN_M2 = "#2A8F6E"  # Clinical teal enamel
    C_ROOT_M2 = "#8FD1BA"   # Soft sage root
    C_CF_ROOT = "#E69F00"   # Warm amber counterfactual grafted root
    C_CANAL = "#C83232"     # Crimson inferior alveolar nerve canal

    panel_lbls = [("a", "b"), ("c", "d")]

    for row_i, (sid, side) in enumerate(cases):
        h = hj_map[(sid, side)]
        rec = rec_map[(sid, side)]
        canal = h["canal_mm"]
        # Trim canal strictly near the two molars for clean framing
        y_lo = min(h["m1"].surface_mm[:, 1].min(), h["m2"].surface_mm[:, 1].min()) - 6.0
        y_hi = max(h["m1"].surface_mm[:, 1].max(), h["m2"].surface_mm[:, 1].max()) + 6.0
        canal_local = canal[(canal[:, 1] >= y_lo) & (canal[:, 1] <= y_hi)]
        if len(canal_local) < 40:
            canal_local = canal
        canal_tris = _build_canal_tube_mesh(canal_local)
        canal_fc = _shade_triangles(canal_tris, C_CANAL, alpha=0.95)

        # ---- Left Column: True Complete 3D CBCT Anatomy ----
        ax_l = fig.add_subplot(gs[row_i, 0], projection="3d")
        _add_shaded_tooth(ax_l, h["m1"].surface_mm, h["m1"].z_top, C_CROWN_M1, C_ROOT_M1)
        _add_shaded_tooth(ax_l, h["m2"].surface_mm, h["m2"].z_top, C_CROWN_M2, C_ROOT_M2)
        ax_l.add_collection3d(Poly3DCollection(canal_tris, facecolors=canal_fc, edgecolors="none", antialiased=True))

        d1_gt, p1_a, p1_b = _closest_pair(h["m1"].surface_mm, canal_local)
        d2_gt, p2_a, p2_b = _closest_pair(h["m2"].surface_mm, canal_local)
        ax_l.plot([p1_a[0], p1_b[0]], [p1_a[1], p1_b[1]], [p1_a[2], p1_b[2]], color="#1B365D", lw=1.8, ls="--")
        ax_l.plot([p2_a[0], p2_b[0]], [p2_a[1], p2_b[1]], [p2_a[2], p2_b[2]], color="#C83232", lw=2.4)

        all_l = np.vstack([h["m1"].surface_mm, h["m2"].surface_mm, canal_local])
        _style_studio_3d(
            ax_l,
            all_l,
            f"{panel_lbls[row_i][0]}  Unseen Case {sid}_{side}: Ground-Truth 3D CBCT",
            f"TRUE: M2 closer ({rec['gt_d2_mm']:.2f} vs {rec['gt_d1_mm']:.2f} mm)",
            "#009E73",
        )

        # ---- Right Column: False-Consensus Counterfactual World (Same Immutable Crown!) ----
        ax_r = fig.add_subplot(gs[row_i, 1], projection="3d")
        d0 = rec["counterfactuals"][0]
        donor_h = hj_map[(d0["donor_scan"], d0["donor_side"])]
        cf_m1 = transplant_donor_root(h["m1"], donor_h["m1"], 5.0)
        cf_m2 = transplant_donor_root(h["m2"], donor_h["m2"], 5.0)

        _add_shaded_tooth(ax_r, cf_m1, h["m1"].z_top, C_CROWN_M1, C_CF_ROOT, root_alpha=0.90)
        _add_shaded_tooth(ax_r, cf_m2, h["m2"].z_top, C_CROWN_M2, "#F0B94D", root_alpha=0.90)
        ax_r.add_collection3d(Poly3DCollection(canal_tris, facecolors=canal_fc, edgecolors="none", antialiased=True))

        _, q1_a, q1_b = _closest_pair(cf_m1, canal_local)
        _, q2_a, q2_b = _closest_pair(cf_m2, canal_local)
        ax_r.plot([q1_a[0], q1_b[0]], [q1_a[1], q1_b[1]], [q1_a[2], q1_b[2]], color="#D55E00", lw=2.4)
        ax_r.plot([q2_a[0], q2_b[0]], [q2_a[1], q2_b[1]], [q2_a[2], q2_b[2]], color="#1B365D", lw=1.6, ls="--")

        all_r = np.vstack([cf_m1, cf_m2, canal_local])
        flip_mm = abs(rec["gt_diff_mm"] - d0["diff_mm"])
        _style_studio_3d(
            ax_r,
            all_r,
            f"{panel_lbls[row_i][1]}  Same Immutable 5 mm Crown + Donor {d0['donor_scan']}_{d0['donor_side']}",
            f"6/6 UNANIMOUS WRONG: M1 closer (Flip Δ = {flip_mm:.2f} mm)",
            "#D55E00",
        )

    # Compact Studio Legend at bottom
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=C_CROWN_M1, label="Immutable M1 Crown (5 mm)"),
        Patch(facecolor=C_CROWN_M2, label="Immutable M2 Crown (5 mm)"),
        Patch(facecolor=C_ROOT_M1, label="True CBCT Roots"),
        Patch(facecolor=C_CF_ROOT, label="Grafted Counterfactual Roots"),
        Patch(facecolor=C_CANAL, label="Mandibular Nerve Canal"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=6.8,
        bbox_to_anchor=(0.5, -0.015),
        handlelength=1.2,
        columnspacing=1.1,
    )

    out_pdf = res_dir / "fig_v2_3d_counterexamples.pdf"
    out_png = res_dir / "fig_v2_3d_counterexamples.png"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved studio-shaded 3D mesh Figure 3: {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
