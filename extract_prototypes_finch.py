#!/usr/bin/env python3
"""
Extract prototypes using FINCH clustering
- Input: normal training images
- Output: bottle_prototypes_finch.npy
"""

import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
from efficientnet_pytorch import EfficientNet
from PIL import Image
import glob
from torchvision import transforms

# --------------------------
# FINCH clustering function
# --------------------------
def finch_clustering(features, initial_rank=1):
    """
    FINCH: Fast, Parameter-Free, Hierarchical Clustering
    Returns cluster assignments + cluster centers
    """
    from sklearn.metrics import pairwise_distances

    X = features
    D = pairwise_distances(X)
    np.fill_diagonal(D, np.inf)
    nearest = np.argmin(D, axis=1)
    clusters = np.zeros(len(X), dtype=int)
    cluster_id = 0
    visited = set()

    for i in range(len(X)):
        if i not in visited:
            members = set([i, nearest[i]])
            while True:
                new_members = set(nearest[list(members)])
                if new_members.issubset(members):
                    break
                members |= new_members
            for m in members:
                clusters[m] = cluster_id
                visited.add(m)
            cluster_id += 1

    centers = []
    for c in np.unique(clusters):
        centers.append(X[clusters == c].mean(axis=0))
    return np.array(centers)

# --------------------------
# Dataset
# --------------------------
class NormalDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, category='bottle', transform=None):
        self.files = glob.glob(os.path.join(data_dir, category, 'train', 'good', '*.png'))
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img

# --------------------------
# Main
# --------------------------
def main():
    data_dir = "/content/drive/MyDrive/MVTec_AD"
    category = "bottle"

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = NormalDataset(data_dir, category, transform)
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = EfficientNet.from_pretrained("efficientnet-b0").to(device)
    backbone._fc = torch.nn.Identity()
    backbone.eval()

    feats_all = []
    with torch.no_grad():
        for imgs in tqdm(loader, desc="Extracting features"):
            imgs = imgs.to(device)
            feats = backbone.extract_features(imgs)
            pooled = torch.nn.functional.adaptive_avg_pool2d(feats, 1).squeeze(-1).squeeze(-1)
            feats_all.append(pooled.cpu().numpy())

    feats_all = np.concatenate(feats_all, axis=0)
    print(f"Feature bank shape: {feats_all.shape}")

    # FINCH clustering
    centers = finch_clustering(feats_all)
    print(f"FINCH produced {len(centers)} prototypes")

    # Keep top 50 (or all if less)
    if len(centers) > 50:
        idx = np.random.choice(len(centers), 50, replace=False)
        centers = centers[idx]

    np.save(f"{category}_prototypes_finch.npy", centers)
    print(f"✅ Saved {len(centers)} prototypes to {category}_prototypes_finch.npy")

if __name__ == "__main__":
    main()
