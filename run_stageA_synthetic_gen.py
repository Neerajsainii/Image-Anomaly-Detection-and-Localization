#!/usr/bin/env python3
"""
Stage-A: Synthetic anomaly generator
Generates anomaly-masked synthetic samples for each MVTec category.
"""

import os, cv2, random, numpy as np
from glob import glob
from tqdm import tqdm
from PIL import Image, ImageFilter, ImageEnhance

def create_synth_category(data_root, category, out_root, num_samples=200):
    in_dir = os.path.join(data_root, category, "train", "good")
    out_img_dir = os.path.join(out_root, category, "images")
    out_mask_dir = os.path.join(out_root, category, "masks")
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_mask_dir, exist_ok=True)

    files = sorted(glob(os.path.join(in_dir, "*.png")))
    print(f"Generating synthetic data for {category}: {len(files)} base images")

    for i in tqdm(range(num_samples)):
        src = Image.open(random.choice(files)).convert("RGB")
        arr = np.array(src).astype(np.float32) / 255.0

        # generate random irregular mask
        mask = np.zeros_like(arr[...,0])
        for _ in range(random.randint(1,3)):
            x, y = random.randint(0, arr.shape[1]-1), random.randint(0, arr.shape[0]-1)
            w, h = random.randint(10,80), random.randint(10,80)
            cv2.ellipse(mask, (x,y), (w,h), random.randint(0,180), 0, 360, 1, -1)

        # anomaly effect: color shift + blur
        noisy = arr.copy()
        color_jitter = np.random.uniform(0.6,1.4)
        noisy[...,0] *= color_jitter
        noisy[...,1] *= np.random.uniform(0.8,1.2)
        noisy[...,2] *= np.random.uniform(0.8,1.2)
        noisy = np.clip(noisy,0,1)
        noisy = cv2.GaussianBlur(noisy,(5,5),0)

        final = arr*(1-mask[...,None]) + noisy*mask[...,None]
        final = (final*255).astype(np.uint8)
        mask_u8 = (mask*255).astype(np.uint8)

        Image.fromarray(final).save(f"{out_img_dir}/{i:05d}.png")
        Image.fromarray(mask_u8).save(f"{out_mask_dir}/{i:05d}_mask.png")

    print(f"Synthetic dataset ready at {out_root}/{category}")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--category", required=True)
    p.add_argument("--out_root", required=True)
    args = p.parse_args()
    create_synth_category(args.data_root, args.category, args.out_root)
