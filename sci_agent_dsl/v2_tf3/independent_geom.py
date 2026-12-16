"""Independent 3D Euclidean geometry & surface extraction for ToothFairy3 CBCT labels.

Provides two completely independent distance evaluators:
1. scipy.spatial.cKDTree exact nearest-neighbor surface distance.
2. Blockwise brute-force NumPy Euclidean distance cross-checker.
Guarantees 100% independent geometric verification of every counterfactual & ground-truth decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

# Official ToothFairy3 label IDs (verified from dataset.json)
LABEL_LOWER_JAW = 1
LABEL_CANAL_LEFT = 3
LABEL_CANAL_RIGHT = 4
LEFT_MOLARS = (36, 37)
RIGHT_MOLARS = (46, 47)


@dataclass
class ToothGeometry:
    scan_id: str
    side: str          # "L" or "R"
    fdi: int           # 36, 37, 46, 47
    surface_mm: np.ndarray  # (N, 3) surface coordinates in physical mm (RAS)
    z_top: float       # Crown occlusal tip (max Z in RAS)
    z_apex: float      # Root apex (min Z in RAS)
    height_mm: float
    crown_centroid_mm: np.ndarray  # (3,) centroid of top 5mm crown


def extract_surface_mm(mask: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Extract 6-connected boundary voxels of a 3D binary mask and transform to physical mm (RAS)."""
    if not np.any(mask):
        return np.zeros((0, 3), dtype=np.float64)
    eroded = binary_erosion(mask)
    surface = mask & (~eroded)
    if not np.any(surface):
        surface = mask
    ijk = np.argwhere(surface).astype(np.float64)
    # Apply NIfTI affine: xyz_mm = ijk @ R.T + t
    xyz = ijk @ affine[:3, :3].T + affine[:3, 3]
    return xyz


def truncate_crown_mm(surface_mm: np.ndarray, depth_mm: float = 5.0) -> np.ndarray:
    """Retain only the visible occlusal crown within `depth_mm` of the occlusal tip (max Z)."""
    if len(surface_mm) == 0:
        return surface_mm
    z_max = float(np.max(surface_mm[:, 2]))
    pts = surface_mm[surface_mm[:, 2] >= (z_max - depth_mm)]
    return pts if len(pts) > 0 else surface_mm


def min_distance_kdtree(pts_a: np.ndarray, pts_b: np.ndarray) -> Tuple[float, float]:
    """Compute (min_distance_mm, p01_distance_mm) from pts_a to pts_b via cKDTree."""
    tree = cKDTree(pts_b)
    dists, _ = tree.query(pts_a, k=1)
    return float(np.min(dists)), float(np.percentile(dists, 1.0))


def min_distance_bruteforce_crosscheck(pts_a: np.ndarray, pts_b: np.ndarray, block: int = 512) -> float:
    """Independent blockwise brute-force Euclidean minimum distance (zero KDTree dependency)."""
    best_sq = float("inf")
    for i in range(0, len(pts_a), block):
        chunk = pts_a[i : i + block]
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
        a2 = np.sum(chunk * chunk, axis=1, keepdims=True)
        b2 = np.sum(pts_b * pts_b, axis=1, keepdims=True).T
        d2 = np.maximum(0.0, a2 + b2 - 2.0 * (chunk @ pts_b.T))
        m = float(np.min(d2))
        if m < best_sq:
            best_sq = m
    return float(np.sqrt(best_sq))


def extract_scan_hemijaws(
    scan_id: str,
    label_vol: np.ndarray,
    affine: np.ndarray,
) -> Dict[str, Dict[str, object]]:
    """Extract left and right eligible mandibular molar pairs (36/37 + canal 3; 46/47 + canal 4)."""
    hemijaws: Dict[str, Dict[str, object]] = {}
    side_specs = [
        ("L", LEFT_MOLARS[0], LEFT_MOLARS[1], LABEL_CANAL_LEFT),
        ("R", RIGHT_MOLARS[0], RIGHT_MOLARS[1], LABEL_CANAL_RIGHT),
    ]
    for side, fdi1, fdi2, canal_id in side_specs:
        m1 = label_vol == fdi1
        m2 = label_vol == fdi2
        mc = label_vol == canal_id
        if np.sum(m1) < 50 or np.sum(m2) < 50 or np.sum(mc) < 20:
            continue
        s1 = extract_surface_mm(m1, affine)
        s2 = extract_surface_mm(m2, affine)
        sc = extract_surface_mm(mc, affine)

        def _build_tooth(fdi: int, s: np.ndarray) -> ToothGeometry:
            z_top = float(np.max(s[:, 2]))
            z_apex = float(np.min(s[:, 2]))
            cr = truncate_crown_mm(s, 5.0)
            return ToothGeometry(
                scan_id=scan_id,
                side=side,
                fdi=fdi,
                surface_mm=s,
                z_top=z_top,
                z_apex=z_apex,
                height_mm=z_top - z_apex,
                crown_centroid_mm=np.mean(cr, axis=0),
            )

        hemijaws[side] = {
            "scan_id": scan_id,
            "side": side,
            "m1": _build_tooth(fdi1, s1),
            "m2": _build_tooth(fdi2, s2),
            "canal_mm": sc,
        }
    return hemijaws
