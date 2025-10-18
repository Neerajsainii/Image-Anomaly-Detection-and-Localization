import os
import glob
import torch
import numpy as np
from tqdm import tqdm
from torchvision import transforms
from PIL import Image
from efficientnet_pytorch import EfficientNet


@torch.no_grad()
def extract_multiscale_features(model, img_tensor):
    """Extract multiscale features (low, mid, high) from EfficientNet-B4."""
    feats = []
    x = img_tensor

    # Layer 1: Low-level (edges, colors)
    x = model._conv_stem(x)
    x = model._bn0(x)
    feats.append(torch.nn.functional.adaptive_avg_pool2d(x, (8, 8)))

    # Layers 2–6: Mid-level (textures)
    for idx in range(2, 6):
        x = model._blocks[idx](x)
    feats.append(torch.nn.functional.adaptive_avg_pool2d(x, (8, 8)))

    # Remaining: High-level (semantics)
    for idx in range(6, len(model._blocks)):
        x = model._blocks[idx](x)
    feats.append(torch.nn.functional.adaptive_avg_pool2d(x, (8, 8)))

    # Flatten each level
    feats = [f.flatten(2).permute(0, 2, 1).squeeze(0) for f in feats]
    return torch.cat(feats, dim=0)  # [N, C]


def extract_features(data_root, category, backbone="efficientnet-b4", out_dir="./features"):
    os.makedirs(out_dir, exist_ok=True)

    # Load pretrained EfficientNet backbone
    model = EfficientNet.from_pretrained(backbone)
    model._fc = torch.nn.Identity()
    model.eval().cuda()

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    img_paths = sorted(glob.glob(os.path.join(data_root, category, "train", "good", "*.png")))
    if len(img_paths) == 0:
        raise RuntimeError(f"No images found for category '{category}'")

    all_feats = []
    for path in tqdm(img_paths, desc=f"Extracting {category} features"):
        img = Image.open(path).convert("RGB")
        tensor = transform(img).unsqueeze(0).cuda()
        feat = extract_multiscale_features(model, tensor)
        all_feats.append(feat.cpu().numpy())

    feats = np.concatenate(all_feats, axis=0).astype(np.float32)
    out_path = os.path.join(out_dir, f"{category}_multiscale_feats_b4.npy")
    np.save(out_path, feats)
    print(f"✅ Saved {feats.shape} features → {out_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--category", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="./features")
    args = parser.parse_args()

    extract_features(args.data_root, args.category, out_dir=args.out_dir)
