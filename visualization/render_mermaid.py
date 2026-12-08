#!/usr/bin/env python3
"""Render all Mermaid (.mmd) diagrams in visualization/mermaid/ to 300-DPI PNGs."""

from __future__ import annotations

import subprocess
from pathlib import Path

VIS_DIR = Path(__file__).resolve().parent
MMD_DIR = VIS_DIR / "mermaid"
OUT_DIR = VIS_DIR / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    mmd_files = sorted(MMD_DIR.glob("*.mmd"))
    if not mmd_files:
        print("No .mmd files found.")
        return
    for mmd in mmd_files:
        out_png = OUT_DIR / f"{mmd.stem}.png"
        print(f"Rendering {mmd.name} -> {out_png.name} ...")
        subprocess.run(
            ["npx", "--yes", "@mermaid-js/mermaid-cli", "-i", str(mmd), "-o", str(out_png), "-s", "3", "-b", "white"],
            check=True,
        )
    print(f"Done. Rendered {len(mmd_files)} diagrams into {OUT_DIR}")


if __name__ == "__main__":
    main()
