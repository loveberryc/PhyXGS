import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to input dataset.json")
    parser.add_argument("--output", required=True, help="Path to output dataset.json")
    parser.add_argument(
        "--remove_prefix",
        default="right",
        help="Remove entries in train/val/test split lists that start with this prefix (default: right)",
    )
    parser.add_argument(
        "--keep_prefix",
        default=None,
        help="If set, keep only ids/splits that start with this prefix (e.g. left1_). Overrides --remove_prefix.",
    )
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    def _filter_list(items):
        if items is None:
            return items
        if args.keep_prefix is not None:
            kp = str(args.keep_prefix)
            return [item for item in items if str(item).startswith(kp)]
        rp = str(args.remove_prefix)
        return [item for item in items if not str(item).startswith(rp)]

    # Filter split lists
    for key in ("train_ids", "val_ids", "test_ids"):
        if key in data:
            data[key] = _filter_list(data[key])

    # Also filter the global timeline ids so next_cam/prev_cam chaining stays within the kept view
    if "ids" in data and isinstance(data["ids"], list):
        data["ids"] = _filter_list(data["ids"])

    # Update count to match the length of ids if present
    if "ids" in data:
        data["count"] = len(data["ids"])

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    train_n = len(data.get("train_ids", []))
    val_n = len(data.get("val_ids", []))
    test_n = len(data.get("test_ids", []))
    print(
        f"Filtering complete: count={data.get('count', 'N/A')}, train_ids={train_n}, val_ids={val_n}, test_ids={test_n}."
    )


if __name__ == "__main__":
    main()
