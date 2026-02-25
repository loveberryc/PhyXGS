import argparse
import json
import os
import sys
from collections import Counter


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _exists(p: str) -> bool:
    return os.path.isfile(p)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_path", required=True)
    parser.add_argument("--scale", default="2x")
    parser.add_argument("--dataset_json", default=None, help="defaults to <scene_path>/dataset.json")
    args = parser.parse_args()

    scene_path = os.path.abspath(args.scene_path)
    dataset_json = args.dataset_json or os.path.join(scene_path, "dataset.json")

    if not os.path.isfile(dataset_json):
        raise SystemExit(f"Missing dataset.json: {dataset_json}")

    with open(dataset_json, "r", encoding="utf-8") as f:
        ds = json.load(f)

    train_ids = ds.get("train_ids", [])
    val_ids = ds.get("val_ids", [])

    flow_dir = os.path.join(scene_path, "flow", args.scale)
    depth_dir = os.path.join(scene_path, "depth_distill", args.scale)
    mask_dir = os.path.join(scene_path, "resized_mask", args.scale)

    timeline = list(ds.get("ids", []))
    if len(timeline) == 0:
        # fallback: use all train+val if ids absent
        timeline = list(dict.fromkeys(train_ids + val_ids))

    train_set = set(train_ids)
    timeline_pos = {k: i for i, k in enumerate(timeline)}

    missing = Counter()
    broken_next_in_train = 0
    broken_next_in_timeline = 0

    for img_id in train_ids:
        if img_id not in timeline_pos:
            missing["train_id_not_in_timeline"] += 1
            continue

        pos = timeline_pos[img_id]
        next_id = timeline[pos + 1] if pos < len(timeline) - 1 else None
        prev_id = timeline[pos - 1] if pos > 0 else None

        if next_id is None:
            broken_next_in_timeline += 1
            broken_next_in_train += 1
        else:
            if next_id not in train_set:
                broken_next_in_train += 1

        # file existence checks for current frame
        fwd_flo = os.path.join(flow_dir, f"{img_id}_flow_fwd.flo")
        bwd_flo = os.path.join(flow_dir, f"{img_id}_flow_bwd.flo")
        occ_fwd = os.path.join(flow_dir, f"{img_id}_occ_fwd.png")
        occ_bwd = os.path.join(flow_dir, f"{img_id}_occ_bwd.png")
        depth_npy = os.path.join(depth_dir, f"{img_id}.npy")
        mask_png = os.path.join(mask_dir, f"{img_id}.png")

        if not _exists(depth_npy):
            missing["depth_npy"] += 1
        if not _exists(mask_png):
            missing["mask_png"] += 1

        # flow files are asymmetric: fwd corresponds to this frame, bwd corresponds to this frame (as next->this)
        # depending on your generator, some frames at ends may miss one direction.
        if not _exists(fwd_flo):
            missing["flow_fwd_flo"] += 1
        if not _exists(bwd_flo):
            missing["flow_bwd_flo"] += 1
        if not _exists(occ_fwd):
            missing["occ_fwd_png"] += 1
        if not _exists(occ_bwd):
            missing["occ_bwd_png"] += 1

    print("scene_path:", scene_path)
    print("dataset_json:", dataset_json)
    print("scale:", args.scale)
    print("train_ids:", len(train_ids), "val_ids:", len(val_ids), "timeline:", len(timeline))
    print("broken_next_cam_in_train (next is None or not in train split):", broken_next_in_train)
    print("broken_next_cam_in_timeline (next is None in global timeline):", broken_next_in_timeline)
    print("missing counts:")
    for k, v in missing.most_common():
        print("  -", k, v)


if __name__ == "__main__":
    main()
