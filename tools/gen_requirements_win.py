import pathlib


def _pkg_name(req_line: str) -> str:
    # Extract package name without using regex containing < or > (cmd redirection pitfalls)
    line = req_line.strip()
    for sep in ("==", ">=", "<=", "~=", ">", "<"):
        if sep in line:
            return line.split(sep, 1)[0].strip()
    return line


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    src = repo_root / "requirements.txt"
    dst = repo_root / "requirements_win.txt"

    skip_exact = {
        "torch",
        "torchvision",
        "torchaudio",
        "triton",
        "mmcv",
        "numpy",
        "scipy",
        "pandas",
    }

    lines = src.read_text(encoding="utf-8").splitlines()
    keep: list[str] = []
    for raw in lines:
        line = raw.strip()
        if (not line) or line.startswith("#"):
            continue
        name = _pkg_name(line)
        if name in skip_exact:
            continue
        if name.startswith("nvidia-"):
            continue
        keep.append(line)

    # Notebook runtime deps
    keep.append("notebook")
    keep.append("ipykernel")

    dst.write_text("\n".join(keep) + "\n", encoding="utf-8")
    print(f"wrote {dst} lines {len(keep)}")


if __name__ == "__main__":
    main()
