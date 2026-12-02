"""
Step 3 (v2): robust pothole measurement from the COLMAP dense cloud
====================================================================
Why a rewrite of 03_measure_pothole.py?  Tests on synthetic potholes of KNOWN size
showed v1 (a) failed ~50% of runs because the RANSAC plane normal has an arbitrary
sign, so "below the road" was sometimes "above" it, and (b) inflated length/width
once reconstruction noise exceeded ~0.1 cm, because noise points were counted as
pothole points.

v2 approach
  1. Fit the road plane (RANSAC + least squares) and ORIENT the normal using the
     camera positions (cameras are above the road).
  2. Build a HEIGHT MAP: project points on the plane, take the MEDIAN depth in every
     2 cm cell. Medians average the noise away, so thresholds can be small.
  3. Pothole = connected group of cells deeper than a noise-aware threshold.
  4. Re-fit the road plane locally (road cells around the pothole only) and repeat,
     which removes bias from road curvature.
  5. Report length/width (min-area rectangle), true AREA (cells x cell area),
     mean and max depth, plus uncertainty ranges and the detection limit.
All internal work is in cm.

Usage:  python 03_measure_pothole_v2.py [--all-clusters] [--mesh] [--wet]
        --wet  : water-filled / dark pothole -> measure only the opening, depth is reported as unknown [--scale CM_PER_UNIT]
        --scale : skip scale_factor.json and use this scale (provisional - for checking detection only)
        --mesh : measure on dense/meshed.ply instead of dense/fused.ply (compare both!)
"""

import os, sys, json
import numpy as np, pandas as pd, cv2, open3d as o3d

PROJECT_DIR = os.environ.get("POTHOLE_PROJECT_DIR", r"D:\MinProject")
FUSED_PLY = os.path.join(PROJECT_DIR, "dense", "fused.ply")
SCALE_JSON = os.path.join(PROJECT_DIR, "scale_factor.json")
SPARSE_DIR = os.path.join(PROJECT_DIR, "dense", "sparse")  # undistorted model
MESHED_PLY = os.path.join(
    PROJECT_DIR, "dense", "meshed.ply"
)  # Poisson mesh (used with --mesh)

GLOBAL_TOL_CM = 0.5  # RANSAC road tolerance
CELL_CM = 2.0  # height-map cell size
MIN_CELL_PTS = 4  # cells with fewer points are treated as "no data"
MIN_DEPTH_CM = 0.4  # never call anything shallower than this a pothole
SIGMA_K = 4.0  # threshold = max(MIN_DEPTH, SIGMA_K x noise of a cell median)
MIN_AREA_CM2 = 60.0  # smallest pothole kept
MARGIN_CM = 16.0  # road context kept around a pothole for the local plane fit
TARGET_PTS = 6  # aim for >= this many points in a typical occupied cell
CELL_CHOICES = (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
N_STRIPS = 6


def ls_plane(p):
    c = p.mean(0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    n = vt[2]
    return n, -float(n @ c)


def orient(n, d, cams):
    return (-n, -d) if np.mean(cams @ n + d) < 0 else (n, d)


def robust_sigma(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def basis(n):
    arb = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, arb)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def depth_grid(pts, n, d, origin, u, v):
    depth = -(pts @ n + d)
    rel = pts - origin
    ij = np.floor(np.stack([rel @ u, rel @ v], 1) / CELL_CM).astype(int)
    mn = ij.min(0)
    ij = ij - mn
    H, W = ij.max(0) + 1
    if H * W > 6e6:
        raise RuntimeError("Point cloud extent too large - crop it first.")
    g = (
        pd.DataFrame({"k": ij[:, 0] * W + ij[:, 1], "d": depth})
        .groupby("k")["d"]
        .agg(["median", "size"])
    )
    grid = np.full(H * W, np.nan)
    cnt = np.zeros(H * W)
    grid[g.index.values] = g["median"].values
    cnt[g.index.values] = g["size"].values
    grid[cnt < MIN_CELL_PTS] = np.nan
    return grid.reshape(H, W), cnt.reshape(H, W), mn, ij


def choose_cell(P, origin, u, v):
    """Smallest cell size whose well-populated cells hold >= TARGET_PTS points (adapts to cloud density)."""
    rel = P - origin
    a, b = rel @ u, rel @ v
    for cell in CELL_CHOICES:
        key = np.floor(a / cell).astype(np.int64) * 1000003 + np.floor(b / cell).astype(
            np.int64
        )
        counts = np.unique(key, return_counts=True)[1]
        if np.percentile(counts, 75) >= TARGET_PTS:
            return cell, True
    return CELL_CHOICES[-1], False


def threshold(cnt, sigma):
    typ = (
        np.median(cnt[cnt >= MIN_CELL_PTS])
        if np.any(cnt >= MIN_CELL_PTS)
        else MIN_CELL_PTS
    )
    return max(MIN_DEPTH_CM, SIGMA_K * sigma / np.sqrt(max(typ, 1.0)))


def components(grid, thr):
    mask = (np.nan_to_num(grid, nan=0.0) > thr).astype(np.uint8)
    nl, lab, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_cells = max(4, int(np.ceil(MIN_AREA_CM2 / CELL_CM**2)))
    keep = [k for k in range(1, nl) if stats[k, cv2.CC_STAT_AREA] >= min_cells]
    keep.sort(key=lambda k: -stats[k, cv2.CC_STAT_AREA])
    return lab, keep


def metrics(grid, comp):
    ii, jj = np.nonzero(comp)
    cx = (jj + 0.5) * CELL_CM
    cy = (ii + 0.5) * CELL_CM
    hull = cv2.convexHull(np.stack([cx, cy], 1).astype(np.float32))
    (rx, ry), (w, hh), ang = cv2.minAreaRect(hull)
    w, hh = (
        w + CELL_CM / 2,
        hh + CELL_CM / 2,
    )  # centres of edge cells sit ~half a cell inside the edge
    width, length = sorted([w, hh])
    th = np.deg2rad(ang)
    rot = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
    loc = (np.stack([cx, cy], 1) - np.array([rx, ry])) @ rot.T
    major = loc[:, 0] if w >= hh else loc[:, 1]
    smooth = cv2.blur(np.nan_to_num(grid, nan=0.0).astype(np.float32), (3, 3))
    depths = smooth[ii, jj]
    edges = np.linspace(major.min(), major.max() + 1e-6, N_STRIPS + 1)
    strip = [
        depths[(major >= edges[s]) & (major < edges[s + 1])].max()
        for s in range(N_STRIPS)
        if np.any((major >= edges[s]) & (major < edges[s + 1]))
    ]
    return dict(
        length=length,
        width=width,
        area=float(comp.sum() * CELL_CM**2),
        depth_mean=float(np.mean(strip)),
        depth_max=float(depths.max()),
        depth_min=float(np.min(strip)),
        strips=[float(s) for s in strip],
        ncells=int(comp.sum()),
    )


def measure_all(pts, cams, scale_unc_pct=0.02, all_clusters=False):
    global CELL_CM
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    (a, b, c, d), inl = pcd.segment_plane(GLOBAL_TOL_CM, 3, 2000)
    n, d = orient(*ls_plane(pts[inl]), cams)
    sd = pts @ n + d
    sigma = robust_sigma(sd[np.abs(sd) < 3.0])
    keep_pts = np.abs(sd) < 40.0
    P = pts[keep_pts]
    origin = pts[inl].mean(0)
    u, v = basis(n)
    CELL_CM, enough = choose_cell(P, origin, u, v)
    print(
        f"[v2] {len(P):,} points, noise sigma {sigma:.2f} cm, using {CELL_CM:g} cm cells"
    )
    if not enough:
        print(
            "[v2] WARNING: the point cloud is sparse even for 6 cm cells - results will be coarse/unreliable. "
            "Use more photos, larger PM_MAX_IMAGE_SIZE in 01, or move closer."
        )
    grid, cnt, mn, ij = depth_grid(P, n, d, origin, u, v)
    thr = threshold(cnt, sigma)
    lab, comps = components(grid, thr)
    if not comps:
        raise RuntimeError(
            f"No pothole deeper than {thr:.2f} cm found (noise sigma {sigma:.2f} cm)."
        )
    out = []
    for idx, k in enumerate(comps if all_clusters else comps[:1]):
        try:
            ci, cj = np.nonzero(lab == k)
            mc = int(np.ceil(MARGIN_CM / CELL_CM))
            i0, i1 = max(ci.min() - mc, 0), ci.max() + mc
            j0, j1 = max(cj.min() - mc, 0), cj.max() + mc
            in_crop = (
                (ij[:, 0] >= i0)
                & (ij[:, 0] <= i1)
                & (ij[:, 1] >= j0)
                & (ij[:, 1] <= j1)
            )
            crop = P[in_crop]
            # road points = crop points NOT near the pothole (dilated by 2 cells)
            dil = cv2.dilate(
                (lab == k).astype(np.uint8), np.ones((5, 5), np.uint8)
            ).astype(bool)
            near = dil[ij[in_crop, 0], ij[in_crop, 1]]
            road = crop[~near]
            road = road[np.abs(road @ n + d) < max(3 * sigma, GLOBAL_TOL_CM) + 1.0]
            if len(road) < 50:
                raise RuntimeError("Too few road points around pothole.")
            n2, d2 = orient(*ls_plane(road), cams)
            for _ in range(2):
                r2 = road[np.abs(road @ n2 + d2) < max(3 * sigma, GLOBAL_TOL_CM)]
                if len(r2) >= 50:
                    n2, d2 = orient(*ls_plane(r2), cams)
            o2 = crop.mean(0)
            u2, v2 = basis(n2)
            g2, c2, mn2, _ = depth_grid(crop, n2, d2, o2, u2, v2)
            thr2 = threshold(c2, sigma)
            lab2, comps2 = components(g2, thr2)
            if not comps2:
                raise RuntimeError("Pothole disappears after local plane fit.")
            cen = pcd_cell = None
            # pick the component nearest the old pothole centre
            c3 = P[ij[:, 0] == -1]  # placeholder (unused)
            cen_pt = P[in_crop][(~near)[:] == False]
            cen_pt = cen_pt.mean(0) if len(cen_pt) else crop.mean(0)
            rel = cen_pt - o2
            ci2 = int(np.floor((rel @ u2) / CELL_CM)) - mn2[0]
            cj2 = int(np.floor((rel @ v2) / CELL_CM)) - mn2[1]
            k2 = comps2[0]
            if (
                0 <= ci2 < lab2.shape[0]
                and 0 <= cj2 < lab2.shape[1]
                and lab2[ci2, cj2] in comps2
            ):
                k2 = lab2[ci2, cj2]
            m = metrics(g2, lab2 == k2)
        except RuntimeError as e:
            print(f"Skipping pothole {idx}: {e}")
            continue
        tol = max(0.03, scale_unc_pct)
        rng = lambda val, floor: (
            val - max(val * tol, floor),
            val + max(val * tol, floor),
        )
        warn = []
        if m["depth_max"] < 2 * thr2:
            warn.append("depth is close to the detection limit; treat as unreliable")
        out.append(
            dict(
                cluster_label=idx if all_clusters else "",
                num_cells=m["ncells"],
                length_cm=m["length"],
                length_range_cm=rng(m["length"], CELL_CM),
                width_cm=m["width"],
                width_range_cm=rng(m["width"], CELL_CM),
                area_cm2=m["area"],
                depth_cm=m["depth_mean"],
                depth_range_cm=rng(m["depth_mean"], max(0.3, thr2 / 2)),
                depth_max_cm=m["depth_max"],
                depth_max_range_cm=rng(m["depth_max"], max(0.3, thr2 / 2)),
                depth_min_cm=m["depth_min"],
                strip_depths_cm=m["strips"],
                noise_sigma_cm=float(sigma),
                detection_threshold_cm=float(thr2),
                warnings=warn,
                _debug=dict(
                    grid=grid,
                    mask=(lab == k),
                    g2=g2,
                    mask2=(lab2 == k2),
                    cell=float(CELL_CM),
                ),
            )
        )
    return out


# wet mode: (road-tolerance multiplier, gap-bridging in cm); tried in order until an enclosed opening is found
WET_ATTEMPTS = [(1.0, 10.0), (1.6, 15.0), (2.5, 20.0), (4.0, 30.0)]
MAX_OPENING_CM2 = float(
    os.environ.get("POTHOLE_MAX_OPENING_CM2", 10000)
)  # 1 m2: anything larger is almost surely a reconstruction GAP, not a pothole


def _find_enclosed(road_u8, close_cm):
    k = int(np.ceil(close_cm / CELL_CM))
    k += k % 2 == 0
    road_c = cv2.morphologyEx(road_u8, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    nonroad = (road_c == 0).astype(np.uint8)
    pad = np.pad(
        nonroad, 1, constant_values=1
    )  # outside of the scan counts as non-road
    ff = pad.copy()
    fm = np.zeros((pad.shape[0] + 2, pad.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, fm, (0, 0), 2)
    enclosed = (ff[1:-1, 1:-1] == 1).astype(
        np.uint8
    )  # non-road cells NOT connected to the outside
    nl, lab, stats, _ = cv2.connectedComponentsWithStats(enclosed, connectivity=8)
    min_cells = max(4, int(np.ceil(MIN_AREA_CM2 / CELL_CM**2)))
    comps = sorted(
        [i for i in range(1, nl) if stats[i, cv2.CC_STAT_AREA] >= min_cells],
        key=lambda i: -stats[i, cv2.CC_STAT_AREA],
    )
    return comps, lab, road_c, ff[1:-1, 1:-1]


def _save_wet_diagnostic(grid, road_strict, road_closed, flood, path):
    def up(img, f):
        return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)

    f = max(1, int(480 / max(grid.shape)))
    heat = cv2.applyColorMap(
        (np.clip(np.nan_to_num(grid, nan=0.0) / 5.0, 0, 1) * 255).astype(np.uint8),
        cv2.COLORMAP_JET,
    )
    heat[np.isnan(grid)] = (60, 60, 60)
    r1 = cv2.cvtColor(road_strict * 255, cv2.COLOR_GRAY2BGR)
    r2 = np.zeros(grid.shape + (3,), np.uint8)
    r2[flood == 2] = (90, 90, 90)
    r2[road_closed == 1] = (255, 255, 255)
    r2[flood == 1] = (0, 0, 255)
    panels = []
    for img, title in (
        (heat, "depth (blue=road, red=5cm+, grey=no data)"),
        (r1, "road cells (white) at strict tolerance"),
        (r2, "closed road (white) / outside (grey) / enclosed (red)"),
    ):
        big = up(img, f)
        band = np.full((26, big.shape[1], 3), 255, np.uint8)
        cv2.putText(band, title, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
        panels.append(np.vstack([band, big]))
    cv2.imwrite(path, np.hstack(panels))


def local_ground(grid, cell_cm, win_cm=50.0, schedule=(8.0, 4.0, 2.5)):
    """Smooth estimate of the road surface height (relative to the global plane) that FOLLOWS camber, ruts and
    patches. Moving-window mean over road-like cells; cells far from the current estimate (the hole, debris, phantom
    reflections) are excluded and the estimate is refined with shrinking tolerances."""
    valid = np.isfinite(grid)
    g = np.where(valid, grid, 0.0).astype(np.float32)
    k = int(np.ceil(win_cm / cell_cm))
    k += k % 2 == 0
    use = valid.copy()
    ground = np.full(grid.shape, np.nan, np.float32)
    for tol in schedule:
        num = cv2.blur(np.where(use, g, 0.0).astype(np.float32), (k, k))
        den = cv2.blur(use.astype(np.float32), (k, k))
        ground = np.where(den > 0.05, num / np.maximum(den, 1e-6), np.nan).astype(
            np.float32
        )
        use = valid & np.isfinite(ground) & (np.abs(g - ground) <= tol)
    return ground


def measure_opening(pts, cams, scale_unc_pct=0.02, all_clusters=False):
    """WET / DARK-INTERIOR MODE. Measures only the OPENING at road level (length, width, area).
    Depth is NOT measured: water is reflective/transparent, so photos cannot see the bottom.
    Opening = region of the road plane that is not road (no data, or phantom points from reflections)
    and is completely surrounded by road. Settings are relaxed step by step if no such region is found.
    """
    global CELL_CM
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    (a, b, c, d), inl = pcd.segment_plane(GLOBAL_TOL_CM, 3, 2000)
    n, d = orient(*ls_plane(pts[inl]), cams)
    sd = pts @ n + d
    sigma = robust_sigma(sd[np.abs(sd) < 3.0])
    P = pts[np.abs(sd) < 40.0]
    origin = pts[inl].mean(0)
    u, v = basis(n)
    CELL_CM, enough = choose_cell(P, origin, u, v)
    print(
        f"[v2-wet] {len(P):,} points, noise sigma {sigma:.2f} cm, using {CELL_CM:g} cm cells"
    )
    grid, cnt, mn, ij = depth_grid(P, n, d, origin, u, v)
    typ = (
        np.median(cnt[cnt >= MIN_CELL_PTS])
        if np.any(cnt >= MIN_CELL_PTS)
        else MIN_CELL_PTS
    )
    base_tol = max(1.5, SIGMA_K * sigma / np.sqrt(max(typ, 1.0)))
    ground = local_ground(grid, CELL_CM)
    resid = grid - ground  # depth relative to the local road surface
    valid = np.isfinite(resid)
    g0 = np.nan_to_num(resid, nan=1e9)
    comps = None
    used = None
    too_big = 0.0
    for mult, close_cm in WET_ATTEMPTS:
        road = (valid & (np.abs(g0) <= base_tol * mult)).astype(np.uint8)
        comps, lab, road_c, flood = _find_enclosed(road, close_cm)
        if comps:
            areas = np.bincount(lab.ravel()) * CELL_CM**2
            plausible = [i for i in comps if areas[i] <= MAX_OPENING_CM2]
            if plausible:
                comps = plausible
                used = (mult, close_cm, base_tol * mult)
                break
            too_big = max(too_big, float(max(areas[i] for i in comps)))
            comps = []
    if not comps and too_big > 0:
        diag = os.path.join(PROJECT_DIR, "wet_diagnostic.png")
        road_strict = (valid & (np.abs(g0) <= base_tol)).astype(np.uint8)
        _save_wet_diagnostic(grid, road_strict, road_c, flood, diag)
        raise RuntimeError(
            f"The empty region found is {too_big:,.0f} cm2 (limit {MAX_OPENING_CM2:,.0f} cm2) - far too big for a pothole. "
            "That is a GAP in the 3D reconstruction (no points were computed there), not the hole. "
            f"See {diag}. Re-photograph: no HDR mode, no moving shadows, locked exposure, 20-30 overlapping photos "
            "at mixed angles, with textured road visible all around the hole."
        )
    if not comps:
        road_strict = (valid & (np.abs(g0) <= base_tol)).astype(np.uint8)
        diag = os.path.join(PROJECT_DIR, "wet_diagnostic.png")
        _save_wet_diagnostic(grid, road_strict, road_c, flood, diag)
        print(
            f"[v2-wet] grid {grid.shape[0]}x{grid.shape[1]} cells | valid {valid.mean()*100:.0f}% | "
            f"road at strict tolerance {road_strict.mean()*100:.0f}% of all cells, {road_strict.sum()/max(valid.sum(),1)*100:.0f}% of valid cells"
        )
        raise RuntimeError(
            "No opening fully surrounded by road was found, even with relaxed settings. "
            f"Look at {diag} (3 panels). Usually: too little road around the hole, a large gap in the "
            "photogrammetry data, or a very rough surface. Photograph with >=30 cm of textured road all around."
        )
    tol = max(0.03, scale_unc_pct)
    rng = lambda val, floor: (val - max(val * tol, floor), val + max(val * tol, floor))
    warn = [
        "WET/dark interior: depth NOT measured - report a cost range, not a single number"
    ]
    if used[0] > 1.0:
        warn.append(
            f"relaxed settings were needed (road tolerance {used[2]:.1f} cm, gap bridging {used[1]:.0f} cm): "
            "the outline may be too large - CHECK THE PICTURE"
        )
        print(
            f"[v2-wet] strict settings failed; used road tolerance {used[2]:.1f} cm and gap bridging {used[1]:.0f} cm"
        )
    out = []
    for idx, kk in enumerate(comps if all_clusters else comps[:1]):
        comp = lab == kk
        ii, jj = np.nonzero(comp)
        cx = (jj + 0.5) * CELL_CM
        cy = (ii + 0.5) * CELL_CM
        xy = np.stack([cx, cy], 1)
        xy = xy - xy.mean(0)
        _, vecs = np.linalg.eigh(np.cov(xy.T))  # principal axes of the opening
        proj = xy @ vecs
        ext = (
            proj.max(0) - proj.min(0) + CELL_CM
        )  # extent along each principal axis (+1 cell)
        width, length = sorted(float(e) for e in ext)
        out.append(
            dict(
                cluster_label=idx if all_clusters else "",
                num_cells=int(comp.sum()),
                length_cm=length,
                length_range_cm=rng(length, CELL_CM),
                width_cm=width,
                width_range_cm=rng(width, CELL_CM),
                area_cm2=float(comp.sum() * CELL_CM**2),
                depth_unknown=True,
                noise_sigma_cm=float(sigma),
                detection_threshold_cm=float(used[2]),
                warnings=warn,
                _debug=dict(
                    grid=grid, mask=comp, g2=grid, mask2=comp, cell=float(CELL_CM)
                ),
            )
        )
    return out


def render_debug(r, path):
    """Picture to CHECK the detection by eye: depth-below-road heat map, detected pothole outlined in white."""
    d = r["_debug"]

    def panel(grid, mask, title, target=520):
        valid = np.isfinite(grid)
        vmax = max(3.0, float(np.percentile(grid[valid], 99.5))) if valid.any() else 3.0
        img8 = np.clip(np.nan_to_num(grid, nan=0.0) / vmax * 255, 0, 255).astype(
            np.uint8
        )
        col = cv2.applyColorMap(img8, cv2.COLORMAP_TURBO)
        col[~valid] = (30, 30, 30)
        z = max(1, int(target // max(grid.shape)))
        col = cv2.resize(col, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
        m8 = cv2.resize(
            mask.astype(np.uint8), None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST
        )
        cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(col, cnts, -1, (255, 255, 255), 2)
        bar = np.full((44, col.shape[1], 3), 255, np.uint8)
        cv2.putText(
            bar,
            title,
            (6, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            bar,
            f"blue = road level ... red = {vmax:.1f} cm deep",
            (6, 37),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (80, 80, 80),
            1,
            cv2.LINE_AA,
        )
        return np.vstack([bar, col])

    a = panel(d["grid"], d["mask"], "WHOLE SCENE (white = detected pothole)")
    b = panel(d["g2"], d["mask2"], "ZOOM on the pothole (depth in cm)")
    h = max(a.shape[0], b.shape[0])
    pad = lambda im: np.vstack(
        [im, np.full((h - im.shape[0], im.shape[1], 3), 255, np.uint8)]
    )
    img = np.hstack([pad(a), pad(b)])
    dep = (
        "depth NOT measured (water)"
        if r.get("depth_unknown")
        else f"depth mean {r['depth_cm']:.1f} / max {r['depth_max_cm']:.1f} cm"
    )
    txt = (
        f"{r['length_cm']:.0f} x {r['width_cm']:.0f} cm   area {r['area_cm2']:.0f} cm2   "
        f"{dep}   cell {d['cell']:g} cm   noise {r['noise_sigma_cm']:.2f} cm"
    )
    foot = np.full((34, img.shape[1], 3), 255, np.uint8)
    cv2.putText(
        foot, txt, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA
    )
    cv2.imwrite(path, np.vstack([img, foot]))


def camera_centers(sparse_dir):
    import pycolmap

    rec = pycolmap.Reconstruction(sparse_dir)
    cs = []
    for im in rec.images.values():
        cfw = im.cam_from_world
        cfw = cfw() if callable(cfw) else cfw
        cs.append(np.asarray(cfw.inverse().translation))
    return np.array(cs)


def main():
    scale_arg = (
        float(sys.argv[sys.argv.index("--scale") + 1])
        if "--scale" in sys.argv
        else None
    )
    checks = [
        (FUSED_PLY, "Run 01_reconstruct.py first."),
        (SPARSE_DIR, "Run 01_reconstruct.py first."),
    ]
    if scale_arg is None:
        checks.insert(
            0,
            (
                SCALE_JSON,
                "Run 02_scale_calibration.py (marker) or 02b_manual_scale.py first.",
            ),
        )
    for path, hint in checks:
        if not os.path.exists(path):
            raise SystemExit(f"Missing: {path}\n{hint}")
    if scale_arg is not None:
        s, unc = scale_arg, 0.25
        print(
            f"!! PROVISIONAL scale {s} cm/unit given on the command line - all cm values are UNVERIFIED "
            f"(use this only to check that the pothole is detected)."
        )
    else:
        sc = json.load(open(SCALE_JSON))
        s = sc["scale_factor_cm_per_unit"]
        unc = max(sc.get("disagreement_pct", 0.02), 0.02)
    if "--mesh" in sys.argv:  # measure on the Poisson mesh vertices instead
        pts = np.asarray(o3d.io.read_triangle_mesh(MESHED_PLY).vertices) * s
        print(f"Using mesh vertices from {MESHED_PLY}: {len(pts)} points")
    else:
        pcd = o3d.io.read_point_cloud(FUSED_PLY)
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        pts = np.asarray(pcd.points) * s  # -> cm
    cams = camera_centers(SPARSE_DIR) * s
    measure = measure_opening if "--wet" in sys.argv else measure_all
    res = measure(pts, cams, unc, "--all-clusters" in sys.argv)
    for r in res:
        dep = (
            "depth NOT measured (water)"
            if r.get("depth_unknown")
            else f"depth mean {r['depth_cm']:.1f} / max {r['depth_max_cm']:.1f} cm"
        )
        print(
            f"\nPOTHOLE {r['cluster_label']}: {r['length_cm']:.1f} x {r['width_cm']:.1f} cm, "
            f"area {r['area_cm2']:.0f} cm2, {dep} "
            f"(noise sigma {r['noise_sigma_cm']:.2f} cm, detection threshold {r['detection_threshold_cm']:.2f} cm)"
        )
        for w in r["warnings"]:
            print("  WARNING:", w)
    for i, r in enumerate(res):
        dbg_path = os.path.join(
            PROJECT_DIR,
            "pothole_debug.png" if len(res) == 1 else f"pothole_debug_{i}.png",
        )
        render_debug(r, dbg_path)
        r.pop("_debug")
        print(f"Check the detection by eye: {dbg_path}")
    json.dump(
        res, open(os.path.join(PROJECT_DIR, "pothole_measurements.json"), "w"), indent=2
    )
    print(f"\nSaved {len(res)} measurement(s).")


if __name__ == "__main__":
    main()
