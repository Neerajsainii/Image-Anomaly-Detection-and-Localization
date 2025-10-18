#!/usr/bin/env python3
"""
synth_data_generator.py
Generate synthetic anomaly images and masks (CutPaste + textured paste).
Saves to out_root/images and out_root/masks.

Usage:
python synth_data_generator.py --data_dir /content/drive/MyDrive/MVTec_AD --category bottle --out_root ./synthetic_bottle --n 500
"""
import os, glob, random, argparse
from PIL import Image, ImageDraw, ImageFilter
import numpy as np

def random_patch_box(img_w, img_h, min_ratio=0.02, max_ratio=0.25):
    area = img_w * img_h
    target_area = random.uniform(min_ratio, max_ratio) * area
    aspect = random.uniform(0.3, 3.0)
    h = int((target_area / aspect) ** 0.5)
    w = int((target_area * aspect) ** 0.5)
    if w >= img_w: w = img_w // 2
    if h >= img_h: h = img_h // 2
    x1 = random.randint(0, img_w - w)
    y1 = random.randint(0, img_h - h)
    return x1, y1, x1 + w, y1 + h

def cutpaste_image(image):
    img_w, img_h = image.size
    src_box = random_patch_box(img_w, img_h)
    patch = image.crop(src_box)
    if random.random() < 0.5:
        patch = patch.transpose(Image.FLIP_LEFT_RIGHT)
    dst_box = random_patch_box(img_w, img_h)
    out = image.copy()
    out.paste(patch, dst_box)
    mask = Image.new('L', image.size)
    draw = ImageDraw.Draw(mask)
    draw.rectangle(dst_box, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.0,3.0)))
    return out, mask

def textured_paste(image, textures):
    img_w, img_h = image.size
    src_box = random_patch_box(img_w, img_h, min_ratio=0.01, max_ratio=0.25)
    tex = random.choice(textures).resize((src_box[2]-src_box[0], src_box[3]-src_box[1]))
    alpha = Image.new('L', tex.size, int(180 * random.random()) + 30)
    out = image.copy()
    out.paste(tex, (src_box[0], src_box[1]), alpha)
    mask = Image.new('L', image.size)
    draw = ImageDraw.Draw(mask)
    draw.rectangle(src_box, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.0,2.0)))
    return out, mask

def load_textures(texture_dir, max_textures=100):
    files = glob.glob(os.path.join(texture_dir, '*'))
    textures = []
    for f in files[:max_textures]:
        try:
            t = Image.open(f).convert('RGB')
            textures.append(t)
        except:
            pass
    return textures

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--category', default='bottle')
    parser.add_argument('--out_root', default='./synthetic')
    parser.add_argument('--n', type=int, default=500)
    parser.add_argument('--texture_dir', default=None)
    args = parser.parse_args()

    src_dir = os.path.join(args.data_dir, args.category, 'train', 'good')
    images = glob.glob(os.path.join(src_dir, '*.png'))
    if len(images) == 0:
        raise RuntimeError(f"No images found: {src_dir}")

    os.makedirs(os.path.join(args.out_root, 'images'), exist_ok=True)
    os.makedirs(os.path.join(args.out_root, 'masks'), exist_ok=True)

    textures = []
    if args.texture_dir:
        textures = load_textures(args.texture_dir)

    for i in range(args.n):
        img = Image.open(random.choice(images)).convert('RGB')
        if random.random() < 0.6:
            out, mask = cutpaste_image(img)
        else:
            if textures:
                out, mask = textured_paste(img, textures)
            else:
                out, mask = cutpaste_image(img)
        out = out.resize((256,256))
        mask = mask.resize((256,256))
        out.save(os.path.join(args.out_root, 'images', f'synth_{i:04d}.png'))
        mask.save(os.path.join(args.out_root, 'masks', f'synth_{i:04d}_mask.png'))
    print('Saved synthetic dataset to', args.out_root)

if __name__ == '__main__':
    main()
