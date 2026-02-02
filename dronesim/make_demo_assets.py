"""
Script for generating demo assets (images/videos) for the drone simulation.
"""
from __future__ import annotations
import argparse
from pathlib import Path

from .image_targets import render_text_image
from .synth_video import make_synthetic_video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="data")
    ap.add_argument("--name", type=str, default="Machitidze")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Demo handwritten-like name: rendered text (for quick testing).
    # For your real submission: replace with your pen-written image file.
    demo_name = out_dir / "demo_name.png"
    render_text_image(args.name, demo_name, image_size=(1600, 600), font_size=210)

    demo_video = out_dir / "demo_video.mp4"
    make_synthetic_video(demo_video)

    print(f"Created:\n  {demo_name}\n  {demo_video}")


if __name__ == "__main__":
    main()


