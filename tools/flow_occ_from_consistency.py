import argparse
import glob
import os
import sys
from typing import Tuple

import cv2
import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from utils.flow_utils import readFlow


def _bilinear_sample(flow: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sample flow at (x,y) with bilinear interpolation.

    flow: [H,W,2]
    x,y: [H,W] float32 pixel coordinates
    return: [H,W,2]
    """
    h, w = flow.shape[:2]

    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1

    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x1, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y1, 0, h - 1)

    wa = (x1 - x) * (y1 - y)
    wb = (x1 - x) * (y - y0)
    wc = (x - x0) * (y1 - y)
    wd = (x - x0) * (y - y0)

    fa = flow[y0c, x0c]
    fb = flow[y1c, x0c]
    fc = flow[y0c, x1c]
    fd = flow[y1c, x1c]

    out = (
        fa * wa[..., None]
        + fb * wb[..., None]
        + fc * wc[..., None]
        + fd * wd[..., None]
    )
    return out.astype(np.float32)


def _compute_occ_fwd_bwd(
    flow_fwd: np.ndarray,
    flow_bwd: np.ndarray,
    alpha: float = 0.01,
    beta: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Forward-backward consistency occlusion.

    occ_fwd(p)=1 if p+fwd is oob or ||fwd(p)+bwd(p+fwd(p))|| > alpha*(||fwd||+||bwd||)+beta
    Similarly for backward.

    Returns uint8 masks in {0,255}.
    """
    h, w = flow_fwd.shape[:2]
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    x2 = xx + flow_fwd[..., 0]
    y2 = yy + flow_fwd[..., 1]

    oob_fwd = (x2 < 0) | (x2 > (w - 1)) | (y2 < 0) | (y2 > (h - 1))
    bwd_at_2 = _bilinear_sample(flow_bwd, x2, y2)

    diff_fwd = flow_fwd + bwd_at_2
    mag_fwd = np.linalg.norm(flow_fwd, axis=2)
    mag_bwd = np.linalg.norm(bwd_at_2, axis=2)
    thresh_fwd = alpha * (mag_fwd + mag_bwd) + beta
    occ_fwd = oob_fwd | (np.linalg.norm(diff_fwd, axis=2) > thresh_fwd)

    x1 = xx + flow_bwd[..., 0]
    y1 = yy + flow_bwd[..., 1]
    oob_bwd = (x1 < 0) | (x1 > (w - 1)) | (y1 < 0) | (y1 > (h - 1))
    fwd_at_1 = _bilinear_sample(flow_fwd, x1, y1)

    diff_bwd = flow_bwd + fwd_at_1
    mag_bwd0 = np.linalg.norm(flow_bwd, axis=2)
    mag_fwd1 = np.linalg.norm(fwd_at_1, axis=2)
    thresh_bwd = alpha * (mag_bwd0 + mag_fwd1) + beta
    occ_bwd = oob_bwd | (np.linalg.norm(diff_bwd, axis=2) > thresh_bwd)

    occ_fwd_u8 = (occ_fwd.astype(np.uint8) * 255)
    occ_bwd_u8 = (occ_bwd.astype(np.uint8) * 255)
    return occ_fwd_u8, occ_bwd_u8


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_path", required=True)
    parser.add_argument("--scale", default="2x")
    parser.add_argument("--glob", default="left1_*.png", help="frame glob for rgb/<scale>, used to enumerate names")
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    scene_path = os.path.abspath(args.scene_path)
    rgb_dir = os.path.join(scene_path, "rgb", args.scale)
    flow_dir = os.path.join(scene_path, "flow", args.scale)

    if not os.path.isdir(rgb_dir):
        raise SystemExit(f"Missing rgb dir: {rgb_dir}")
    if not os.path.isdir(flow_dir):
        raise SystemExit(f"Missing flow dir: {flow_dir}")

    frames = sorted(glob.glob(os.path.join(rgb_dir, args.glob)))
    if len(frames) == 0:
        raise SystemExit(f"No frames matched: {os.path.join(rgb_dir, args.glob)}")

    # dualtvl1 writes:
    #   prev_name_flow_fwd.flo for i->i+1
    #   curr_name_flow_bwd.flo for i+1->i
    n_pairs = 0
    n_written = 0

    for i in range(len(frames) - 1):
        prev_name = os.path.splitext(os.path.basename(frames[i]))[0]
        curr_name = os.path.splitext(os.path.basename(frames[i + 1]))[0]

        fwd_path = os.path.join(flow_dir, f"{prev_name}_flow_fwd.flo")
        bwd_path = os.path.join(flow_dir, f"{curr_name}_flow_bwd.flo")
        if not (os.path.isfile(fwd_path) and os.path.isfile(bwd_path)):
            continue

        occ_fwd_path = os.path.join(flow_dir, f"{prev_name}_occ_fwd.png")
        occ_bwd_path = os.path.join(flow_dir, f"{curr_name}_occ_bwd.png")
        if (not args.overwrite) and os.path.isfile(occ_fwd_path) and os.path.isfile(occ_bwd_path):
            continue

        flow_fwd = readFlow(fwd_path).astype(np.float32)
        flow_bwd = readFlow(bwd_path).astype(np.float32)
        occ_fwd, occ_bwd = _compute_occ_fwd_bwd(flow_fwd, flow_bwd, alpha=args.alpha, beta=args.beta)

        cv2.imwrite(occ_fwd_path, occ_fwd)
        cv2.imwrite(occ_bwd_path, occ_bwd)
        n_pairs += 1
        n_written += 2

    print(f"Done. computed pairs={n_pairs}, wrote occ pngs={n_written} into: {flow_dir}")


if __name__ == "__main__":
    main()
