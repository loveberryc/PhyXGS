import argparse
import json
import os


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_json", required=True)
    parser.add_argument(
        "--val_last",
        type=int,
        default=0,
        help="Put the last N frames (from dataset['ids'] order) into val_ids; the rest into train_ids.",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=None,
        help="Alternative to --val_last: ratio (0-1) of frames to put into val_ids from the tail.",
    )
    parser.add_argument("--out", default=None, help="Output path; default overwrite input")

    args = parser.parse_args()

    in_path = os.path.abspath(args.dataset_json)
    out_path = os.path.abspath(args.out) if args.out else in_path

    with open(in_path, "r", encoding="utf-8") as f:
        ds = json.load(f)

    ids = ds.get("ids")
    if not isinstance(ids, list) or len(ids) == 0:
        raise SystemExit("dataset.json missing non-empty 'ids' timeline")

    n = len(ids)
    if args.val_ratio is not None:
        if not (0.0 <= args.val_ratio < 1.0):
            raise SystemExit("--val_ratio must be in [0,1)")
        val_last = int(round(n * args.val_ratio))
    else:
        val_last = int(args.val_last)

    if val_last < 0 or val_last >= n:
        raise SystemExit(f"--val_last must be in [0, {n-1}]")

    if val_last == 0:
        train_ids = ids
        val_ids = []
    else:
        train_ids = ids[:-val_last]
        val_ids = ids[-val_last:]

    ds["train_ids"] = train_ids
    ds["val_ids"] = val_ids
    if "test_ids" in ds:
        ds["test_ids"] = []
    ds["count"] = len(ids)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(ds, f, ensure_ascii=False, indent=2)

    print(
        f"Resplit complete: count={ds.get('count')}, train_ids={len(train_ids)}, val_ids={len(val_ids)}, test_ids={len(ds.get('test_ids', []))}."
    )


if __name__ == "__main__":
    main()
