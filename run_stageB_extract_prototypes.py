#!/usr/bin/env python3
"""
Stage-B: Extract multiscale prototypes (K=40) from EfficientNet backbone
"""

import os, torch, numpy as np
from tqdm import tqdm
from torchvision import transforms
from efficientnet_pytorch import EfficientNet
from PIL import Image
import glob

def extract_features(model, img_path, device):
    img = Image.open(img_path).convert("RGB")
    tf = transforms.Compose([
        transforms.Resize((256,256)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    x = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = model.extract_features(x)
    return feat.squeeze().cpu().numpy()

def build_prototypes(data_root, category, out_path, backbone_name='efficientnet-b4', K=40):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EfficientNet.from_pretrained(backbone_name)
    model._fc = torch.nn.Identity()
    model.eval().to(device)

    imgs = sorted(glob.glob(os.path.join(data_root, category, "train", "good", "*.png")))
    feats = []
    for img_path in tqdm(imgs, desc=f"Extracting {category}"):
        f = extract_features(model, img_path, device)
        feats.append(f.reshape(f.shape[0], -1).mean(axis=1))
    feats = np.stack(feats)
    np.random.shuffle(feats)

    if feats.shape[0] > K:
        idx = np.linspace(0, feats.shape[0]-1, K).astype(int)
        protos = feats[idx]
    else:
        protos = feats

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, protos.astype(np.float32))
    print(f"Saved {protos.shape[0]} prototypes → {out_path}")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--category", required=True)
    p.add_argument("--out_path", required=True)
    args = p.parse_args()
    build_prototypes(args.data_root, args.category, args.out_path)
