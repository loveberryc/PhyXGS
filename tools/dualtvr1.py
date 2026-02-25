import argparse
import cv2
import glob
import os
import struct

import numpy as np

def flow_to_hsv(flow):
    # Convert optical flow to HSV image for visualization
    h, w = flow.shape[:2]
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def write_flo(filename: str, flow: np.ndarray) -> None:
    # Write optical flow to .flo file in Middlebury format
    if flow.dtype != np.float32 or flow.ndim != 3 or flow.shape[2] != 2:
        raise ValueError("flow must be H×W×2 float32")
    h, w = flow.shape[:2]
    with open(filename, 'wb') as f:
        f.write(b'PIEH')
        f.write(struct.pack('<i', w))
        f.write(struct.pack('<i', h))
        f.write(flow.tobytes(order='C'))


def _maybe_prepare_rgb_scale(scene_path: str, src_scale: str, dst_scale: str) -> None:
    src_dir = os.path.join(scene_path, "rgb", src_scale)
    dst_dir = os.path.join(scene_path, "rgb", dst_scale)
    if not os.path.isdir(src_dir):
        raise SystemExit(f"Missing source rgb dir: {src_dir}")
    os.makedirs(dst_dir, exist_ok=True)

    src_imgs = sorted(glob.glob(os.path.join(src_dir, "*.png")))
    if len(src_imgs) == 0:
        raise SystemExit(f"No .png files found in {src_dir}")

    existing = glob.glob(os.path.join(dst_dir, "*.png"))
    if len(existing) >= len(src_imgs):
        return

    for p in src_imgs:
        img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise SystemExit(f"Failed to read image: {p}")
        h, w = img.shape[:2]
        out = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        out_path = os.path.join(dst_dir, os.path.basename(p))
        cv2.imwrite(out_path, out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_path", required=True, help="Path to scene folder, e.g. data/HyperNeRF/vrig/chicken-single")
    parser.add_argument("--scale", default="2x", help="Scale folder to compute flow on and to write into (default: 2x)")
    parser.add_argument("--prepare_rgb", action="store_true", help="If set, generate rgb/<scale> by downsampling from rgb/<src_scale>")
    parser.add_argument("--src_scale", default="1x", help="Source rgb scale for downsampling when --prepare_rgb is set (default: 1x)")
    parser.add_argument(
        "--glob",
        default="left1_*.png",
        help="Glob pattern inside rgb/<scale> to select frames for flow (default: left1_*.png)",
    )
    args = parser.parse_args()

    scene_path = os.path.abspath(args.scene_path)
    print("scene_path:", scene_path)

    if args.prepare_rgb and args.scale != args.src_scale:
        _maybe_prepare_rgb_scale(scene_path, args.src_scale, args.scale)

    input_dir = os.path.join(scene_path, "rgb", args.scale)
    output_dir = os.path.join(scene_path, "flow", args.scale)
    print("input_dir:", input_dir)
    print("output_dir:", output_dir)

    os.makedirs(output_dir, exist_ok=True)

    img_paths = sorted(glob.glob(os.path.join(input_dir, args.glob)))
    if len(img_paths) == 0:
        raise SystemExit(f"No images found in {input_dir} with glob '{args.glob}'")
    print(f"found {len(img_paths)} images")

    if not hasattr(cv2, "optflow"):
        raise SystemExit(
            "cv2.optflow is not available. Please install opencv-contrib-python (not opencv-python)."
        )

    tvl1 = cv2.optflow.createOptFlow_DualTVL1()
    tvl1.setTau(0.25)
    tvl1.setLambda(0.15)
    tvl1.setTheta(0.3)
    tvl1.setScalesNumber(5)
    tvl1.setWarpingsNumber(5)
    tvl1.setEpsilon(0.01)

    for i in range(len(img_paths) - 1):
        prev_path = img_paths[i]
        curr_path = img_paths[i + 1]

        prev = cv2.imread(prev_path, cv2.IMREAD_GRAYSCALE)
        curr = cv2.imread(curr_path, cv2.IMREAD_GRAYSCALE)
        if prev is None or curr is None:
            raise SystemExit(f"Failed to read images: {prev_path}, {curr_path}")

        prev_name = os.path.splitext(os.path.basename(prev_path))[0]
        curr_name = os.path.splitext(os.path.basename(curr_path))[0]

        flow_f = tvl1.calc(prev, curr, None).astype(np.float32)
        out_f_flo = os.path.join(output_dir, f"{prev_name}_flow_fwd.flo")
        out_f_png = os.path.join(output_dir, f"{prev_name}_flow_fwd.png")
        cv2.imwrite(out_f_png, flow_to_hsv(flow_f))
        write_flo(out_f_flo, flow_f)

        flow_b = tvl1.calc(curr, prev, None).astype(np.float32)
        out_b_flo = os.path.join(output_dir, f"{curr_name}_flow_bwd.flo")
        out_b_png = os.path.join(output_dir, f"{curr_name}_flow_bwd.png")
        cv2.imwrite(out_b_png, flow_to_hsv(flow_b))
        write_flo(out_b_flo, flow_b)

    print(f"Done. Wrote flows to: {output_dir}")


if __name__ == "__main__":
    main()
