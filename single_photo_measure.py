"""
Single-photo pothole measurement (citizen-friendly: ONE ordinary phone photo, any lighting, any HDR setting)
=============================================================================================================
Pipeline
  1. Segmentation (SAM) outlines the damaged area from a tap (--point) or a drawn box (--box).
  2. Depth Pro predicts METRIC depth and the camera's field of view from the same photo.
  3. The road plane is fitted from the ring of road pixels AROUND the outline (robust RANSAC + least squares).
  4. The outline's pixel rays are intersected with that plane  ->  length, width, area of the opening at road level (cm).
  5. DEPTH is not guessed from one photo (water, shadows, and single-image depth error make it unreliable):
     the citizen chooses --depth-class shallow|medium|deep, or it stays UNKNOWN and the cost is a range.
Writes pothole_measurements.json (same format as 03_measure_pothole_v2.py, so 04_estimate_cost.py works unchanged)
and pothole_single_debug.png (photo with the outline).

ACCURACY (honest): scale comes from single-image metric depth: expect roughly +-10-15 % on lengths, so +-20-30 % on
area. The saved ranges use --scale-unc (default 0.15). Validate against a tape measure.

Usage:
    python single_photo_measure.py --image images\\IMG_x.jpg --point 2000,1500
    python single_photo_measure.py --image photo.jpg --box 1200,900,2800,2200 --depth-class medium
Needs: pip install torch torchvision transformers pillow opencv-python (GPU build of torch recommended)
Offline by default (uses the models already cached on this PC). First time ever, or to re-download: add --online.
"""

import os, sys, json, argparse, math
import numpy as np, cv2

# Use the models already saved on this PC; do NOT contact huggingface.co (it can time out). Add --online for the first download.
if "--online" in sys.argv:
    sys.argv.remove("--online")
else:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PROJECT_DIR = os.environ.get("POTHOLE_PROJECT_DIR", r"D:\MinProject")
WORK_MAX_SIDE = 1024
DEPTH_CLASSES = {
    "shallow": (2.0, 1.0, 2.5),
    "medium": (5.0, 2.5, 7.5),
    "deep": (10.0, 7.5, 12.0),
}  # (typical, low, high) cm


# ------------------------------------------------------------------ geometry core (model-independent, unit-tested)
def fit_plane_ransac(P, thr_cm=1.0, iters=300, seed=0):
    """P (N,3) in cm, camera at origin. Returns unit normal n (pointing toward the camera), d with n.p + d = 0."""
    rng = np.random.default_rng(seed)
    best = None
    best_cnt = -1
    if len(P) > 30000:
        P = P[rng.choice(len(P), 30000, replace=False)]
    for _ in range(iters):
        i = rng.choice(len(P), 3, replace=False)
        a, b, c = P[i]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        d = -n @ a
        cnt = int((np.abs(P @ n + d) < thr_cm).sum())
        if cnt > best_cnt:
            best, best_cnt = (n, d), cnt
    n, d = best
    for _ in range(3):  # least-squares refinement on inliers
        inl = P[np.abs(P @ n + d) < thr_cm]
        c = inl.mean(0)
        _, _, vt = np.linalg.svd(inl - c, full_matrices=False)
        n = vt[2]
        d = -n @ c
    if d < 0:
        n, d = -n, -d  # camera (origin) must be on the positive side
    resid = P @ n + d
    return n, d, float(np.std(resid[np.abs(resid) < 3 * thr_cm]))


def clean_mask(mask, close_frac=0.10, min_frac=0.02, hull=False):
    """Merge a fragmented outline into ONE region: drop tiny specks, bridge thin gaps (rebar, cracks, sticks) with a
    closing whose size is ~10% of the outline's diameter, and fill holes. hull=True uses the convex hull instead.
    """
    m = mask.astype(np.uint8)
    nl, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if nl <= 1:
        return mask.astype(bool), 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    total = int(areas.sum())
    keep = [i + 1 for i, a in enumerate(areas) if a >= min_frac * total]
    m = np.isin(lab, keep).astype(np.uint8)
    if hull:
        pts = cv2.findNonZero(m)
        h = cv2.convexHull(pts)
        out = np.zeros_like(m)
        cv2.fillConvexPoly(out, h, 1)
        return out.astype(bool), len(keep)
    eq = 2.0 * math.sqrt(m.sum() / math.pi)
    k = max(3, int(close_frac * eq))
    k += k % 2 == 0
    m = cv2.morphologyEx(
        m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )
    pad = np.pad(m, 1)
    ff = pad.copy()
    fm = np.zeros((pad.shape[0] + 2, pad.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, fm, (0, 0), 2)
    m = (m | (ff[1:-1, 1:-1] == 0)).astype(np.uint8)  # fill holes inside the outline
    return m.astype(bool), len(keep)


def measure_from_depth_and_mask(depth_m, mask, f_px, cx, cy, hull=False):
    """depth_m (H,W) metric z-depth in metres; mask (H,W) bool; focal f_px and principal point in pixels.
    Returns dict with length/width/area (cm, cm2) of the mask footprint on the road plane + plane quality.
    """
    mask_raw_px = int(mask.sum())
    mask, n_pieces = clean_mask(mask, hull=hull)
    H, W = mask.shape
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = (u - cx) / f_px, (v - cy) / f_px
    Z = depth_m.astype(np.float32) * 100.0  # cm
    P_all = np.stack([dx * Z, dy * Z, Z], -1)
    area_px = int(mask.sum())
    if area_px < 200:
        raise RuntimeError("Mask too small.")
    req = int(math.sqrt(area_px / math.pi))
    k_in, k_out = max(4, int(0.25 * req)), max(25, int(1.2 * req))
    dil = lambda k: cv2.dilate(
        mask.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)),
    ).astype(bool)
    ok = np.isfinite(Z) & (Z > 0)
    ring = dil(k_out) & ~dil(k_in) & ok
    if ring.sum() < 3000:
        ring = ~dil(k_in) & ok  # fall back to all non-hole pixels
    if ring.sum() < 500:
        raise RuntimeError("Not enough road visible around the hole.")
    n, d, sigma = fit_plane_ransac(P_all[ring])
    cnts, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    cnt = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float32)
    dirs = np.stack(
        [
            (cnt[:, 0] - cx) / f_px,
            (cnt[:, 1] - cy) / f_px,
            np.ones(len(cnt), np.float32),
        ],
        1,
    )
    denom = dirs @ n
    if np.any(denom >= -1e-6):
        raise RuntimeError("Outline rays do not hit the road plane (plane fit failed).")
    Q = dirs * (-d / denom)[:, None]  # footprint of the outline on the road plane (cm)
    arb = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, arb)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    xy = np.stack([(Q - Q.mean(0)) @ e1, (Q - Q.mean(0)) @ e2], 1)
    area = 0.5 * abs(
        float(
            np.dot(xy[:, 0], np.roll(xy[:, 1], -1))
            - np.dot(xy[:, 1], np.roll(xy[:, 0], -1))
        )
    )  # shoelace
    _, vecs = np.linalg.eigh(np.cov(xy.T))
    proj = xy @ vecs
    ext = proj.max(0) - proj.min(0)
    width, length = sorted(float(e) for e in ext)
    tilt = math.degrees(
        math.acos(min(1.0, abs(float(n[2]))))
    )  # angle between optical axis and plane normal
    return dict(
        length_cm=length,
        width_cm=width,
        area_cm2=area,
        plane_noise_cm=sigma,
        ring_pixels=int(ring.sum()),
        camera_to_road_cm=float(d),
        tilt_deg=tilt,
        mask_used=mask,
        pieces=n_pieces,
        merged_gain_pct=100.0 * (int(mask.sum()) / max(mask_raw_px, 1) - 1.0),
    )


def build_result(m, depth_class, scale_unc):
    L, W, A = m["length_cm"], m["width_cm"], m["area_cm2"]
    rng = lambda v: [v * (1 - scale_unc), v * (1 + scale_unc)]
    r = dict(
        cluster_label="",
        length_cm=L,
        length_range_cm=rng(L),
        width_cm=W,
        width_range_cm=rng(W),
        area_cm2=A,
        noise_sigma_cm=m["plane_noise_cm"],
        detection_threshold_cm=0.0,
        method="single_photo",
        warnings=[],
    )
    if depth_class:
        typ, lo, hi = DEPTH_CLASSES[depth_class]
        r.update(
            depth_cm=typ,
            depth_max_cm=typ,
            depth_range_cm=[lo, hi],
            depth_max_range_cm=[lo, hi],
        )
        r["warnings"].append(
            f"depth is the citizen's class '{depth_class}', not a measurement"
        )
    else:
        r["depth_unknown"] = True
        r["warnings"].append("depth NOT measured (single photo) - report a cost range")
    if m["tilt_deg"] > 60:
        r["warnings"].append(
            f"camera looks very obliquely at the road ({m['tilt_deg']:.0f} deg): less accurate"
        )
    return r


# ------------------------------------------------------------------ models (need GPU + internet on first use)
def load_image(path):
    from PIL import Image, ImageOps

    return ImageOps.exif_transpose(Image.open(path).convert("RGB"))


def run_depth_pro(img, fov_override=None):
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained("apple/DepthPro-hf")
    model = (
        AutoModelForDepthEstimation.from_pretrained("apple/DepthPro-hf").to(dev).eval()
    )
    inputs = proc(images=img, return_tensors="pt").to(dev)
    with torch.inference_mode():
        out = model(**inputs)
    post = proc.post_process_depth_estimation(
        out, target_sizes=[(img.height, img.width)]
    )[0]
    depth = post["predicted_depth"].squeeze().float().cpu().numpy()
    fov = fov_override
    if fov is None and post.get("field_of_view") is not None:
        fov = float(
            np.asarray(
                post["field_of_view"].cpu()
                if hasattr(post["field_of_view"], "cpu")
                else post["field_of_view"]
            ).reshape(-1)[0]
        )
    f_px = 0.5 * img.width / math.tan(math.radians(fov) / 2) if fov else None
    if f_px is None and post.get("focal_length") is not None:
        f_px = float(
            np.asarray(
                post["focal_length"].cpu()
                if hasattr(post["focal_length"], "cpu")
                else post["focal_length"]
            ).reshape(-1)[0]
        )
    del model
    torch.cuda.empty_cache() if dev == "cuda" else None
    return depth, f_px


def run_sam(img, point=None, box=None, mask_index=None, all_masks=False):
    import torch
    from transformers import SamModel, SamProcessor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = SamProcessor.from_pretrained("facebook/sam-vit-base")
    model = SamModel.from_pretrained("facebook/sam-vit-base").to(dev).eval()
    kw = (
        {"input_boxes": [[list(map(float, box))]]}
        if box
        else {"input_points": [[list(map(float, point))]]}
    )
    inputs = proc(img, return_tensors="pt", **kw).to(dev)
    with torch.inference_mode():
        out = model(**inputs)
    masks = proc.image_processor.post_process_masks(
        out.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
    )[0][0]
    scores = out.iou_scores.cpu().numpy().reshape(-1)
    del model
    torch.cuda.empty_cache() if dev == "cuda" else None
    if all_masks:
        return [
            (masks[k].numpy().astype(bool), float(scores[k]))
            for k in range(len(scores))
        ]
    i = int(np.argmax(scores)) if mask_index is None else int(mask_index)
    return masks[i].numpy().astype(bool)


def fallback_focal(img):
    """35mm-equivalent focal length from EXIF if available, else a typical phone main camera (26 mm)."""
    f35 = None
    try:
        ex = img.getexif().get_ifd(0x8769)
        f35 = ex.get(0xA405)
    except Exception:
        pass
    f35 = float(f35) if f35 else 26.0
    return f35 * math.hypot(img.width, img.height) / 43.27


def save_debug(img, mask, r, path, tag=""):
    arr = np.array(img)[:, :, ::-1].copy()
    s = 900 / max(arr.shape[:2])
    arr = cv2.resize(arr, None, fx=s, fy=s)
    m = cv2.resize(
        mask.astype(np.uint8),
        (arr.shape[1], arr.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    ov = arr.copy()
    ov[m > 0] = (0.5 * ov[m > 0] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ov, cnts, -1, (255, 255, 255), 2)
    dep = (
        "depth unknown"
        if r.get("depth_unknown")
        else f"depth {r['depth_cm']:.0f} cm (citizen class)"
    )
    cv2.rectangle(ov, (0, 0), (ov.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(
        ov,
        f"{tag}{r['length_cm']:.0f} x {r['width_cm']:.0f} cm  area {r['area_cm2']:.0f} cm2  {dep}",
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
    )
    cv2.imwrite(path, ov)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument(
        "--point", help="x,y pixel tap inside the pothole (default: image centre)"
    )
    ap.add_argument(
        "--box", help="x0,y0,x1,y1 box around the pothole (more reliable than a point)"
    )
    ap.add_argument("--depth-class", choices=list(DEPTH_CLASSES))
    ap.add_argument(
        "--mask-index",
        type=int,
        help="0,1,2: pick another SAM mask if the outline is wrong",
    )
    ap.add_argument(
        "--hull",
        action="store_true",
        help="use the convex hull of the outline (good for holes crossed by bars/sticks)",
    )
    ap.add_argument(
        "--all-masks",
        action="store_true",
        help="measure and save a picture for ALL 3 SAM outlines in one run",
    )
    ap.add_argument(
        "--fov",
        type=float,
        help="horizontal field of view in degrees (overrides the model's estimate)",
    )
    ap.add_argument("--scale-unc", type=float, default=0.15)
    a = ap.parse_args()
    img = load_image(a.image)
    box = tuple(float(x) for x in a.box.split(",")) if a.box else None
    pt = (
        tuple(float(x) for x in a.point.split(","))
        if a.point
        else (img.width / 2, img.height / 2)
    )
    print("1/3 segmenting ...")
    got = run_sam(img, pt, box, a.mask_index, all_masks=True)
    cands = got if a.all_masks else None
    if not a.all_masks:
        i = (
            int(np.argmax([sc for _, sc in got]))
            if a.mask_index is None
            else a.mask_index
        )
        cands = [got[i]]
    print("2/3 estimating metric depth ...")
    depth, f_px = run_depth_pro(img, a.fov)
    if not f_px:
        f_px = fallback_focal(img)
        print(
            f"   (no field of view from the model; using EXIF/typical focal {f_px:.0f} px)"
        )
    s = min(1.0, WORK_MAX_SIDE / max(img.width, img.height))
    Wd, Hd = int(img.width * s), int(img.height * s)
    depth_s = cv2.resize(depth, (Wd, Hd), interpolation=cv2.INTER_AREA)
    print("3/3 measuring on the road plane ...")
    best = None
    for k, (mask, score) in enumerate(cands):
        mask_s = cv2.resize(
            mask.astype(np.uint8), (Wd, Hd), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        frac = mask.mean() * 100
        try:
            m = measure_from_depth_and_mask(
                depth_s, mask_s, f_px * s, Wd / 2.0, Hd / 2.0, hull=a.hull
            )
        except RuntimeError as e:
            print(f"   mask {k}: skipped ({e})")
            continue
        r = build_result(m, a.depth_class, a.scale_unc)
        tag = f"mask {k} (score {score:.2f}): " if a.all_masks else ""
        path = os.path.join(
            PROJECT_DIR,
            (
                f"pothole_single_debug_{k}.png"
                if a.all_masks
                else "pothole_single_debug.png"
            ),
        )
        mu = cv2.resize(
            m["mask_used"].astype(np.uint8),
            (img.width, img.height),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        save_debug(img, mu, r, path, tag)
        print(
            f"   {tag}{r['length_cm']:.0f} x {r['width_cm']:.0f} cm, area {r['area_cm2']:.0f} cm2  (outline covers {frac:.0f}% of the photo)  -> {os.path.basename(path)}"
        )
        if m["pieces"] > 1 or abs(m["merged_gain_pct"]) > 3:
            print(
                f"      (outline had {m['pieces']} pieces; merged them, outline area {m['merged_gain_pct']:+.0f}%)"
            )
        if frac < 2 or frac > 60:
            print(
                "      NOTE: the outline is very small/large for a pothole photo - probably wrong"
            )
        if best is None or score > best[0]:
            best = (score, r, m, path)
    if best is None:
        raise SystemExit("No usable outline.")
    _, r, m, path = best
    json.dump(
        [r], open(os.path.join(PROJECT_DIR, "pothole_measurements.json"), "w"), indent=2
    )
    dep = (
        "depth unknown"
        if r.get("depth_unknown")
        else f"depth ~{r['depth_cm']:.0f} cm (citizen class)"
    )
    print(
        f"\nSAVED (best-scoring outline): {r['length_cm']:.0f} x {r['width_cm']:.0f} cm, area {r['area_cm2']:.0f} cm2, {dep}"
    )
    print(
        f"   camera-to-road {m['camera_to_road_cm']:.0f} cm, plane noise {m['plane_noise_cm']:.2f} cm, ring pixels {m['ring_pixels']}"
    )
    for w in r["warnings"]:
        print("   NOTE:", w)
    print(
        "Look at the picture(s) and pick the outline that matches the hole; if it is not the first, re-run with --mask-index N."
    )
    print("Then: python 04_estimate_cost.py --location urban --traffic low")


if __name__ == "__main__":
    main()
