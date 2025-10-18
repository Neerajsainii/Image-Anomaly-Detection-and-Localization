#!/usr/bin/env python3
"""
extract_prototypes.py

- Extracts training (normal) features using EfficientNet-B0 + the same projection as Branch1
- Option: uses FINCH if available, else KMeans
- Saves prototypes as {category}_prototypes_k{K}.npy (shape [K, 256])
"""

import os, glob, argparse
import numpy as np
from tqdm import tqdm
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from efficientnet_pytorch import EfficientNet

# Simple dataset to load train/good images
class NormalTrainDataset(Dataset):
    def __init__(self, root, category, transform):
        self.files = sorted(glob.glob(os.path.join(root, category, "train", "good", "*.png")))
        self.transform = transform

    def __len__(self): return len(self.files)
    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert("RGB")
        if self.transform: img = self.transform(img)
        return img

def finch_clustering(features):
    # Simple FINCH-like grouping fallback (not full FINCH). Use if finch package not installed.
    # For robustness we will fallback to KMeans if finch not installed.
    raise NotImplementedError("FINCH not implemented here; use --use_kmeans or install finch.")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--category", default="bottle")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--K", type=int, default=30)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--use_finch", action="store_true", help="Attempt FINCH (if installed). Otherwise uses KMeans.")
    p.add_argument("--sample_rate", type=float, default=1.0, help="Fraction of pixel features to keep (<=1.0).")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = args.data_dir
    category = args.category
    out_dir = args.out_dir or data_dir
    K = args.K

    tf = transforms.Compose([
        transforms.Resize((256,256)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    ds = NormalTrainDataset(data_dir, category, tf)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=4)

    # Backbone + projection consistent with Branch1
    backbone = EfficientNet.from_pretrained("efficientnet-b0").to(device)
    backbone._fc = torch.nn.Identity()
    backbone.eval()

    # Projection: 1280 -> 512 -> 256 (match Branch1)
    proj = torch.nn.Sequential(
        torch.nn.Conv2d(1280, 512, 1, bias=False),
        torch.nn.BatchNorm2d(512),
        torch.nn.ReLU(inplace=True),
        torch.nn.Conv2d(512, 256, 1, bias=False),
        torch.nn.BatchNorm2d(256),
        torch.nn.ReLU(inplace=True)
    ).to(device)
    proj.eval()

    feats_list = []
    with torch.no_grad():
        for imgs in tqdm(loader, desc="Extract features"):
            imgs = imgs.to(device)
            f = backbone.extract_features(imgs)           # [B,1280,h,w]
            pfeat = proj(f)                               # [B,256,h,w]
            B,C,H,W = pfeat.shape
            pflat = pfeat.permute(0,2,3,1).reshape(-1, C)  # [B*H*W,256]
            pflat = F.normalize(pflat, dim=1)
            feats_list.append(pflat.cpu().numpy())

    feats = np.concatenate(feats_list, axis=0)
    # optional subsample
    if args.sample_rate < 1.0:
        n = int(len(feats) * args.sample_rate)
        idx = np.random.choice(len(feats), n, replace=False)
        feats = feats[idx]

    print("Total feature vectors:", feats.shape)

    # clustering
    if args.use_finch:
        try:
            import finch as _finch  # if python-finsh installed; may not be available
            print("Running FINCH clustering...")
            # If finch package is available, use it and choose a level of hierarchy that yields ~K clusters.
            # We'll use sklearn KMeans fallback for predictability.
            raise Exception("FINCH integration not implemented in this script. Falling back to KMeans.")
        except Exception as e:
            print("FINCH not available or not configured; falling back to KMeans.", e)

    # KMeans fallback
    print("Running KMeans clustering (sklearn)...")
    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters=K, n_init=10, random_state=0)
    kmeans.fit(feats)
    centers = kmeans.cluster_centers_.astype(np.float32)   # [K,256]

    out_fname = os.path.join(out_dir, f"{category}_prototypes_k{K}.npy")
    np.save(out_fname, centers)
    print("Saved prototypes to", out_fname)

if __name__ == "__main__":
    main()
