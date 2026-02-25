import argparse
import glob
import os
import sys
from typing import Optional

import numpy as np
from PIL import Image
from tqdm import tqdm


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _try_import_sam2(third_party_dir: Optional[str] = None):
    try:
        import sam2  # noqa: F401
        return
    except Exception:
        pass

    if third_party_dir is not None:
        sam2_dir = os.path.abspath(third_party_dir)
    else:
        sam2_dir = os.path.join(_REPO_ROOT, "third_party", "sam2")

    if os.path.isdir(sam2_dir) and sam2_dir not in sys.path:
        sys.path.insert(0, sam2_dir)

    import sam2  # noqa: F401


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_path", required=True)
    parser.add_argument("--scale", default="2x")
    parser.add_argument("--glob", dest="pattern", default="left1_*.png")

    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to sam2.1_hiera_large.pt",
    )
    parser.add_argument(
        "--model_cfg",
        default=None,
        help="SAM2 config yaml path. Default uses third_party/sam2/configs/sam2.1/sam2.1_hiera_l.yaml",
    )
    parser.add_argument(
        "--sam2_dir",
        default=None,
        help="Optional path to the cloned facebookresearch/sam2 repo (if not installed with pip -e).",
    )

    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min_area", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()

    _try_import_sam2(args.sam2_dir)

    import torch
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    scene_path = os.path.abspath(args.scene_path)
    rgb_dir = os.path.join(scene_path, "rgb", args.scale)
    out_dir = os.path.join(scene_path, "resized_mask", args.scale)
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.isdir(rgb_dir):
        raise FileNotFoundError(f"Missing rgb dir: {rgb_dir}")

    img_paths = sorted(glob.glob(os.path.join(rgb_dir, args.pattern)))
    if args.limit is not None:
        img_paths = img_paths[: args.limit]
    if len(img_paths) == 0:
        raise RuntimeError(f"No images matched: {os.path.join(rgb_dir, args.pattern)}")

    ckpt = os.path.abspath(args.checkpoint)
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    if args.model_cfg is None:
        sam2_root = os.path.abspath(args.sam2_dir) if args.sam2_dir else os.path.join(_REPO_ROOT, "third_party", "sam2")
        # facebookresearch/sam2 repo layout keeps configs under the python package folder "sam2/configs/..."
        cand1 = os.path.join(sam2_root, "sam2", "configs", "sam2.1", "sam2.1_hiera_l.yaml")
        cand2 = os.path.join(sam2_root, "configs", "sam2.1", "sam2.1_hiera_l.yaml")
        model_cfg = cand1 if os.path.isfile(cand1) else cand2
    else:
        model_cfg = os.path.abspath(args.model_cfg)

    if not os.path.isfile(model_cfg):
        raise FileNotFoundError(
            "model_cfg not found. Tried: "
            + str(model_cfg)
            + "\nExpected one of:\n"
            + "  - <sam2_dir>/sam2/configs/sam2.1/sam2.1_hiera_l.yaml\n"
            + "  - <sam2_dir>/configs/sam2.1/sam2.1_hiera_l.yaml"
        )

    if str(args.device).startswith("cuda") and (not torch.cuda.is_available()):
        print("[sam2_mask] WARNING: torch.cuda.is_available() is False. Falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print("[sam2_mask] scene_path:", scene_path)
    print("[sam2_mask] rgb_dir   :", rgb_dir)
    print("[sam2_mask] out_dir   :", out_dir)
    print("[sam2_mask] images    :", len(img_paths))
    print("[sam2_mask] checkpoint:", ckpt)
    print("[sam2_mask] model_cfg :", model_cfg)
    print("[sam2_mask] device    :", device)

    model = build_sam2(model_cfg, ckpt, device=device)
    generator = SAM2AutomaticMaskGenerator(model)

    for p in tqdm(img_paths, desc="SAM2 masks"):
        name = os.path.splitext(os.path.basename(p))[0]
        out_path = os.path.join(out_dir, name + ".png")
        if (not args.overwrite) and os.path.isfile(out_path):
            continue

        image = np.array(Image.open(p).convert("RGB"))

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            masks = generator.generate(image)

        union = np.zeros(image.shape[:2], dtype=np.uint8)
        for m in masks:
            seg = m.get("segmentation")
            area = int(m.get("area", 0))
            if seg is None or area < args.min_area:
                continue
            union |= seg.astype(np.uint8)

        out_img = (union * 255).astype(np.uint8)
        Image.fromarray(out_img).save(out_path)


if __name__ == "__main__":
    main()
