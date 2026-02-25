import argparse
import glob
import os
from typing import Optional

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


def _resolve_input_dir(scene_path: str, scale: str) -> str:
    # HyperNeRF convention in this repo: rgb/<scale>
    input_dir = os.path.join(scene_path, "rgb", scale)
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Input dir not found: {input_dir}")
    return input_dir


def _resolve_output_dir(scene_path: str, scale: str) -> str:
    out_dir = os.path.join(scene_path, "depth_distill", scale)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def _load_pipe(model: str, device: str):
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForDepthEstimation, pipeline
    from transformers.utils import logging as transformers_logging
    try:
        from huggingface_hub.utils import logging as hf_logging
    except Exception:
        hf_logging = None

    dev = 0 if device.startswith("cuda") else -1
    torch_dtype = torch.float16 if dev >= 0 else torch.float32

    transformers_logging.set_verbosity_info()
    if hf_logging is not None:
        hf_logging.set_verbosity_info()

    print(f"[distill_any_depth] Initializing pipeline... model={model} device={device} torch_dtype={torch_dtype}")

    config = AutoConfig.from_pretrained(model, trust_remote_code=True)
    # transformers 4.41.x sometimes defaults Dinov2 patch_size=16, but this model uses patch_size=14.
    # If we don't align these, state_dict loading will fail with (14x14) vs (16x16) projection mismatch.
    desired_patch = getattr(config, "patch_size", None)
    if hasattr(config, "backbone_config") and desired_patch is not None:
        backbone_patch = getattr(config.backbone_config, "patch_size", None)
        if backbone_patch is not None and backbone_patch != desired_patch:
            print(
                f"[distill_any_depth] Override backbone_config.patch_size: {backbone_patch} -> {desired_patch} (to match checkpoint)"
            )
            config.backbone_config.patch_size = desired_patch

    image_processor = AutoImageProcessor.from_pretrained(model, trust_remote_code=True)
    model_obj = AutoModelForDepthEstimation.from_pretrained(
        model,
        config=config,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    )

    return pipeline(
        task="depth-estimation",
        model=model_obj,
        image_processor=image_processor,
        device=dev,
    )


def _infer_depth(pipe, image: Image.Image) -> np.ndarray:
    out = pipe(image)
    depth = out["depth"]
    if isinstance(depth, Image.Image):
        depth = np.array(depth)
    elif torch.is_tensor(depth):
        depth = depth.detach().cpu().numpy()

    depth = depth.astype(np.float32)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    return depth


def main(
    scene_path: str,
    scale: str,
    pattern: str,
    model: str,
    device: str,
    overwrite: bool,
    also_write_unscaled: bool,
    limit: Optional[int],
):
    input_dir = _resolve_input_dir(scene_path, scale)
    output_dir = _resolve_output_dir(scene_path, scale)

    image_paths = sorted(glob.glob(os.path.join(input_dir, pattern)))
    if limit is not None:
        image_paths = image_paths[:limit]

    if len(image_paths) == 0:
        raise RuntimeError(f"No images matched: {os.path.join(input_dir, pattern)}")

    print("[distill_any_depth] scene_path:", scene_path)
    print("[distill_any_depth] input_dir :", input_dir)
    print("[distill_any_depth] output_dir:", output_dir)
    print("[distill_any_depth] images    :", len(image_paths))
    print("[distill_any_depth] first_img :", image_paths[0])

    pipe = _load_pipe(model=model, device=device)

    print("[distill_any_depth] Pipeline ready. Starting inference...")

    for p in tqdm(image_paths, desc="Distill Any Depth"):
        name = os.path.splitext(os.path.basename(p))[0]
        out_path = os.path.join(output_dir, name + ".npy")
        if (not overwrite) and os.path.isfile(out_path):
            continue

        image = Image.open(p).convert("RGB")
        depth = _infer_depth(pipe, image)
        np.save(out_path, depth)

        if also_write_unscaled:
            # Some codepaths in this repo also try depth_distill/<image>.npy (without scale folder)
            out_dir2 = os.path.join(scene_path, "depth_distill")
            os.makedirs(out_dir2, exist_ok=True)
            np.save(os.path.join(out_dir2, name + ".npy"), depth)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_path", required=True)
    parser.add_argument("--scale", default="2x")
    parser.add_argument("--glob", dest="pattern", default="left1_*.png")
    parser.add_argument(
        "--model",
        default="xingyang1/Distill-Any-Depth-Large-hf",
        help="HuggingFace model id or local HF model folder (must contain config.json + weights)",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--also_write_unscaled", action="store_true")
    parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()
    main(
        scene_path=args.scene_path,
        scale=args.scale,
        pattern=args.pattern,
        model=args.model,
        device=args.device,
        overwrite=args.overwrite,
        also_write_unscaled=args.also_write_unscaled,
        limit=args.limit,
    )
