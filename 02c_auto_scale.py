"""
Step 2c: REFERENCE-FREE scale (no marker, no object of known size)
===================================================================
COLMAP knows the 3D shape but not its size (its units are arbitrary). This step gets the
size from an AI model that predicts METRIC depth (metres) from a single photo
(Apple Depth Pro). For every photo we compare
        predicted metric depth   vs   COLMAP's depth map (arbitrary units)
The median ratio is "metres per COLMAP unit". We combine several photos and write the same
scale_factor.json that step 3 reads.

HONEST ACCURACY NOTE
  Single-image metric depth is typically off by about 5-15 % (it can be biased for a given
  scene), so every length/width/depth inherits that error. The saved uncertainty is never
  below 10 %. ALWAYS verify once with a tape measurement. For better than ~5 %, use phone AR
  (ARCore/ARKit) pose data or a marker/reference object.

Needs (once):  pip install torch transformers pillow        (torch: choose your CUDA build at pytorch.org)
First run downloads the model (~2 GB) from Hugging Face.

Usage:  python 02c_auto_scale.py [--max-images 3] [--model apple/DepthPro-hf]
"""

import os, sys, json, argparse, time
import numpy as np
import cv2

PROJECT_DIR = os.environ.get("POTHOLE_PROJECT_DIR", r"D:\MinProject")
IMG_DIR = os.path.join(PROJECT_DIR, "dense", "images")
DEPTH_DIR = os.path.join(PROJECT_DIR, "dense", "stereo", "depth_maps")
OUTPUT_JSON = os.path.join(PROJECT_DIR, "scale_factor.json")
MIN_UNCERTAINTY = 0.10  # monocular metric depth: never claim better than 10 %


def read_colmap_depth(path):
    """COLMAP .bin depth map -> float32 array (H, W); 0 = no depth."""
    with open(path, "rb") as f:
        head = b""
        while head.count(b"&") < 3:
            head += f.read(1)
        w, h, c = (int(x) for x in head.decode().split("&")[:3])
        data = np.fromfile(f, np.float32)
    arr = data.reshape((w, h, c), order="F")
    return np.transpose(arr, (1, 0, 2)).squeeze()


def scale_from_pair(pred_m, colmap_depth):
    """metres per COLMAP unit for ONE photo, from the median per-pixel ratio. None if too little overlap."""
    ok = np.isfinite(pred_m) & (pred_m > 0) & (colmap_depth > 0)
    if ok.sum() < 5000:
        return None
    c, p = colmap_depth[ok], pred_m[ok]
    lo, hi = np.percentile(c, [5, 95])
    k = (c >= lo) & (c <= hi)  # drop extreme depths
    ratio = p[k] / c[k]
    s = float(np.median(ratio))
    spread = float(1.4826 * np.median(np.abs(ratio - s)) / s)
    return s, int(k.sum()), spread


def estimate_scale(names, load_colmap, predict):
    """names: image names; load_colmap(name)->depth array; predict(name, (H,W))->metric depth array (m)."""
    per = []
    for i, n in enumerate(names, 1):
        t0 = time.time()
        print(f"[{i}/{len(names)}] {n}: running the depth model ...", flush=True)
        cd = load_colmap(n)
        pm = predict(n, cd.shape[:2])
        print(f"    model finished in {time.time()-t0:.0f} s", flush=True)
        r = scale_from_pair(pm, cd)
        if r is None:
            print(f"  {n}: skipped (too little valid depth)")
            continue
        per.append(r[0])
        print(f"  {n}: {r[0]*100:.3f} cm/unit   (within-photo spread {r[2]*100:.1f}%)")
    if len(per) < 2:
        raise SystemExit("Fewer than 2 usable photos - cannot estimate the scale.")
    per = np.array(per)
    med = float(np.median(per))
    keep = (
        np.abs(per / med - 1.0) <= 0.35
    )  # drop photos whose scale is >35% from the median
    used = per[keep] if keep.sum() >= 2 else per
    for n_, v_, k_ in zip(names, per, keep):
        if not k_:
            print(f"  (outlier ignored: {n_} gave {v_*100:.2f} cm/unit)")
    s = float(np.median(used))
    between = float(np.std(used) / np.mean(used))
    return s * 100.0, between, used * 100.0  # cm per unit


def load_predictor(model_id, allow_cpu=False):
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    if torch.cuda.is_available():
        dev = "cuda"
        p = torch.cuda.get_device_properties(0)
        print(f"Using GPU: {p.name} ({p.total_memory/2**30:.1f} GB)")
    else:
        if not allow_cpu:
            raise SystemExit(
                "PyTorch cannot see your GPU (CPU only). This model takes >10 minutes per photo on a CPU.\n"
                "Install the GPU build:\n"
                "  pip uninstall -y torch torchvision\n"
                "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126\n"
                'then check:  python -c "import torch; print(torch.cuda.is_available())"  -> True\n'
                "(or run with --allow-cpu if you really want the slow path)."
            )
        dev = "cpu"
    print(f"Loading {model_id} on {dev} ...")
    proc = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).to(dev).eval()
    state = {"half": False}

    def run(img):
        inputs = proc(images=img, return_tensors="pt").to(dev)
        if state["half"]:
            inputs["pixel_values"] = inputs["pixel_values"].half()
        with torch.inference_mode():
            return model(**inputs)

    def predict(name, hw):
        img = Image.open(os.path.join(IMG_DIR, name)).convert("RGB")
        try:
            out = run(img)
        except torch.cuda.OutOfMemoryError:
            print("      GPU out of memory -> retrying in half precision", flush=True)
            torch.cuda.empty_cache()
            model.half()
            state["half"] = True
            out = run(img)
        if hasattr(proc, "post_process_depth_estimation"):
            d = proc.post_process_depth_estimation(
                out, target_sizes=[(img.height, img.width)]
            )[0]["predicted_depth"]
        else:
            d = out.predicted_depth
        d = d.squeeze().float().cpu().numpy()
        return cv2.resize(d, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR)

    return predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-images", type=int, default=3)
    ap.add_argument("--model", default="apple/DepthPro-hf")
    ap.add_argument("--allow-cpu", action="store_true")
    a = ap.parse_args()
    if not os.path.isdir(DEPTH_DIR):
        raise SystemExit(f"Missing {DEPTH_DIR} - run 01_reconstruct.py first.")
    names = sorted(
        f[: -len(".geometric.bin")]
        for f in os.listdir(DEPTH_DIR)
        if f.endswith(".geometric.bin")
    )
    if not names:
        raise SystemExit("No geometric depth maps found.")
    step = max(1, len(names) // a.max_images)
    names = names[::step][: a.max_images]
    print(f"Using {len(names)} photos")
    load = lambda n: read_colmap_depth(os.path.join(DEPTH_DIR, n + ".geometric.bin"))
    try:
        predict = load_predictor(a.model, a.allow_cpu)
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(
            f"Could not load the depth model: {e}\nInstall: pip install torch transformers pillow"
        )
    scale, between, per = estimate_scale(names, load, predict)
    unc = max(between, MIN_UNCERTAINTY)
    print(
        f"\nScale: {scale:.4f} cm/unit   (spread between photos {between*100:.1f}%, saved uncertainty {unc*100:.0f}%)"
    )
    json.dump(
        {
            "scale_factor_cm_per_unit": scale,
            "disagreement_pct": unc,
            "method": "monocular_metric_depth",
            "model": a.model,
            "per_image_cm_per_unit": [float(x) for x in per],
            "num_images_used": int(len(per)),
        },
        open(OUTPUT_JSON, "w"),
        indent=2,
    )
    print(
        f"Saved {OUTPUT_JSON}\nREMINDER: verify once against a tape measurement before trusting absolute sizes."
    )


if __name__ == "__main__":
    main()
