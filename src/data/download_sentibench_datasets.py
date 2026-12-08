"""Download official SentiBench 12 datasets from upstream HITSZ-HLT/Sentiment-Distillation."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

UPSTREAM_REPO = "https://github.com/HITSZ-HLT/Sentiment-Distillation.git"


def download_datasets(target_dir: Path, force: bool = False) -> None:
    if target_dir.exists() and any(target_dir.iterdir()) and not force:
        print(f"[download_sentibench] '{target_dir}' already exists. Pass --force to overwrite.")
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp_repo = Path(tmp) / "upstream"
        print(f"[download_sentibench] Sparse-cloning datasets/ from {UPSTREAM_REPO} ...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", UPSTREAM_REPO, str(tmp_repo)],
            check=True,
        )
        subprocess.run(["git", "-C", str(tmp_repo), "sparse-checkout", "set", "datasets"], check=True)
        src_ds = tmp_repo / "datasets"
        if not src_ds.is_dir():
            raise RuntimeError("Upstream repository did not contain a datasets/ directory.")
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.copytree(src_ds, target_dir)
        print(f"[download_sentibench] Ready -> {target_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official 12 SentiBench datasets.")
    parser.add_argument("--output_dir", type=Path, default=Path("datasets"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    download_datasets(args.output_dir, force=args.force)


if __name__ == "__main__":
    main()
