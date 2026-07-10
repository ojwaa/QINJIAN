"""
Artifact-oriented metrics for ancient-character restoration.

Besides PSNR/SSIM, these metrics directly measure the issues discussed in the
paper draft:
  - black-stroke grayness: predicted luminance on GT black stroke pixels
  - chroma noise: RGB channel disagreement
  - background high-frequency energy: ringing/artifact proxy on GT background
"""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def psnr(pred, target, eps=1e-12):
    mse = np.mean((pred - target) ** 2)
    return 20.0 * np.log10(1.0 / np.sqrt(mse + eps))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_dir", default="./data/data_new_128/val/target")
    parser.add_argument("--pred_dir", required=True)
    parser.add_argument("--black_thr", type=float, default=0.1)
    parser.add_argument("--bg_thr", type=float, default=0.9)
    args = parser.parse_args()

    target_dir = Path(args.target_dir)
    pred_dir = Path(args.pred_dir)
    names = sorted(set(p.name for p in target_dir.iterdir()) & set(p.name for p in pred_dir.iterdir()))
    if not names:
        raise RuntimeError(f"No matched images between {target_dir} and {pred_dir}")

    stats = {
        "psnr": [],
        "black_luminance": [],
        "black_abs_error": [],
        "chroma_noise": [],
        "bg_hf_energy": [],
    }

    for name in names:
        target = load_rgb(target_dir / name)
        pred = load_rgb(pred_dir / name)
        if pred.shape != target.shape:
            pred = cv2.resize(pred, (target.shape[1], target.shape[0]), interpolation=cv2.INTER_AREA)

        t_gray = target.mean(axis=2)
        p_gray = pred.mean(axis=2)
        black = t_gray < args.black_thr
        bg = t_gray > args.bg_thr

        stats["psnr"].append(psnr(pred, target))
        stats["chroma_noise"].append(np.std(pred, axis=2).mean())

        if black.any():
            stats["black_luminance"].append(p_gray[black].mean())
            stats["black_abs_error"].append(np.abs(p_gray[black] - t_gray[black]).mean())

        if bg.any():
            lap = cv2.Laplacian(p_gray.astype(np.float32), cv2.CV_32F, ksize=3)
            stats["bg_hf_energy"].append(np.abs(lap[bg]).mean())

    print(f"Matched images: {len(names)}")
    for k, v in stats.items():
        if len(v) == 0:
            continue
        print(f"{k:18s}: {float(np.mean(v)):.6f}")


if __name__ == "__main__":
    main()
