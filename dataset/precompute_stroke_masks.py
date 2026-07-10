"""
Precompute stroke-aware masks for faster SBD/LWTformer training.

For each image in <split>/target, this script writes:
  <split>/masks/<original_filename>.npz

Each .npz contains:
  - stroke_weight: float16 HxW, same weighting used by StrokeAwareLoss
  - stroke_binary: uint8 HxW, 1 means stroke region
  - skeleton: uint8 HxW, dilated skeleton target for skeleton supervision

Example:
  python dataset/precompute_stroke_masks.py --root ./data/data_new_128 --splits train val
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from stroke_loss import create_stroke_weight_map, estimate_stroke_mask, zhang_suen_thinning
from utils.image_utils import is_image_file, load_img


def _make_one(args):
    img_path, out_path, weight_radius, skeleton_radius, polarity, overwrite = args
    if os.path.exists(out_path) and not overwrite:
        return 'skip', out_path

    img = load_img(img_path)

    stroke_weight = create_stroke_weight_map(
        img,
        skeleton_dilate_radius=weight_radius,
        polarity=polarity,
    ).astype(np.float16)

    stroke_binary = estimate_stroke_mask(img, polarity=polarity).astype(np.uint8)

    skeleton = zhang_suen_thinning((stroke_binary * 255).astype(np.uint8)).astype(np.float32) / 255.0
    if skeleton_radius and skeleton_radius > 0:
        k = skeleton_radius * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        skeleton = cv2.dilate(skeleton.astype(np.uint8), kernel, iterations=1)
    skeleton = skeleton.astype(np.uint8)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(
        out_path,
        stroke_weight=stroke_weight,
        stroke_binary=stroke_binary,
        skeleton=skeleton,
    )
    return 'write', out_path


def collect_jobs(root, splits, weight_radius, skeleton_radius, polarity, overwrite):
    jobs = []
    for split in splits:
        target_dir = os.path.join(root, split, 'target')
        mask_dir = os.path.join(root, split, 'masks')
        if not os.path.isdir(target_dir):
            raise FileNotFoundError(f'Target directory not found: {target_dir}')
        files = sorted(f for f in os.listdir(target_dir) if is_image_file(f))
        for name in files:
            img_path = os.path.join(target_dir, name)
            # Keep the original extension in the mask filename to avoid
            # collisions such as 100.jpg and 100.png.
            out_path = os.path.join(mask_dir, name + '.npz')
            jobs.append((img_path, out_path, weight_radius, skeleton_radius, polarity, overwrite))
    return jobs


def main():
    parser = argparse.ArgumentParser(description='Precompute stroke masks for LWTformer training.')
    parser.add_argument('--root', default='./data/data_new_128', help='Dataset root containing train/val/test splits.')
    parser.add_argument('--splits', nargs='+', default=['train', 'val'], help='Splits to process.')
    parser.add_argument('--weight_radius', type=int, default=3, help='Radius used for stroke weight map.')
    parser.add_argument('--skeleton_radius', type=int, default=1, help='Radius used for skeleton supervision mask.')
    parser.add_argument('--polarity', default='auto', choices=['auto', 'black', 'white'])
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    jobs = collect_jobs(
        args.root, args.splits, args.weight_radius, args.skeleton_radius,
        args.polarity, args.overwrite
    )
    print(f'Precomputing {len(jobs)} mask files under {args.root} for splits={args.splits}')

    counts = {'write': 0, 'skip': 0}
    if args.workers <= 1:
        iterator = (_make_one(j) for j in jobs)
        for status, _ in tqdm(iterator, total=len(jobs)):
            counts[status] = counts.get(status, 0) + 1
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(_make_one, j) for j in jobs]
            for fut in tqdm(as_completed(futures), total=len(futures)):
                status, _ = fut.result()
                counts[status] = counts.get(status, 0) + 1

    print(f'Done. written={counts.get("write", 0)}, skipped={counts.get("skip", 0)}')


if __name__ == '__main__':
    main()
