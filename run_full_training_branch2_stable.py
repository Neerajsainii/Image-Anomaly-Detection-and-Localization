#!/usr/bin/env python3
"""
Branch-2 Stable (Prototype-Enhanced) training.

Key design:
- EfficientNet-B0 backbone (pretrained)
- Feature projection -> 256 channels (same as Branch-1)
- Offline prototypes loaded from .npy (supports 1280-dim FINCH/KMeans output OR 256-dim)
- If prototypes are 1280-dim they are projected (proto_projector) to 256-dim
- Warmup: freeze backbone + feature_extractor for warmup_epochs
- Prototype used as auxiliary regularizer (not directly fused into pixel map by default)
- Loss = 0.80 * pixel_focal + 0.15 * global_focal + 0.04 * proto_align + 0.01 * proto_diversity
- Safe defaults chosen to avoid collapse; tune weights later if needed.
"""

import os, glob, numpy as np
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from efficientnet_pytorch import EfficientNet
from sklearn.metrics import roc_auc_score

# -------------------------
# Dataset (same structure as Branch1)
# -------------------------
class MVTecDataset(Dataset):
    def __init__(self, root, category='bottle', split='train', transform=None):
        self.root, self.category, self.split, self.transform = root, category, split, transform
        self.normal_files = sorted(glob.glob(os.path.join(root, category, split, 'good', '*.png')))
        self.anomaly_files = []
        self.mask_files = []
        if split == 'test':
            test_dir = os.path.join(root, category, 'test')
            if os.path.isdir(test_dir):
                for sc in sorted(os.listdir(test_dir)):
                    sc_path = os.path.join(test_dir, sc)
                    if not os.path.isdir(sc_path) or sc == 'good': continue
                    imgs = sorted(glob.glob(os.path.join(sc_path, '*.png')))
                    for im in imgs:
                        self.anomaly_files.append(im)
                        mask_p = im.replace(os.path.join('test', ''), os.path.join('ground_truth', ''))
                        mask_p = mask_p.replace('.png', '_mask.png')
                        self.mask_files.append(mask_p)
        if split == 'train':
            self.files = self.normal_files
        else:
            self.files = self.normal_files + self.anomaly_files

    def __len__(self): return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        if self.split == 'train':
            label = 0
            mask_path = None
        else:
            if idx < len(self.normal_files):
                label = 0
                mask_path = None
            else:
                label = 1
                mask_path = self.mask_files[idx - len(self.normal_files)]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img_t = self.transform(img)
        else:
            img_t = transforms.ToTensor()(img)
        if label == 0:
            mask = torch.zeros(1, img_t.shape[1], img_t.shape[2], dtype=torch.float32)
        else:
            if mask_path and os.path.exists(mask_path):
                m = Image.open(mask_path).convert('L')
                m = m.resize((img_t.shape[2], img_t.shape[1]), Image.NEAREST)
                mask = torch.from_numpy(np.array(m)).unsqueeze(0).float() / 255.0
            else:
                mask = torch.ones(1, img_t.shape[1], img_t.shape[2], dtype=torch.float32)
        return img_t, mask, label

# -------------------------
# SEBlock (same as Branch1)
# -------------------------
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels//reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels//reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        w = self.avg(x)
        w = self.fc(w)
        return x * w

# -------------------------
# Model
# -------------------------
class Branch2StableModel(nn.Module):
    def __init__(self, backbone_name='efficientnet-b0', prototypes_path=None, use_proto_as_input=False):
        super().__init__()
        self.backbone = EfficientNet.from_pretrained(backbone_name)
        self.backbone._fc = nn.Identity()
        # Attention mechanism (like your working script)
        self.attention_conv = nn.Sequential(
            nn.Conv2d(256, 128, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 1),
            nn.Sigmoid()
        )

# Make anomaly head deeper like your working script
        self.anomaly_head = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
            nn.Sigmoid()
        )

# Global classifier (same as working script)
        self.global_classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )


        # feature projection (1280 -> 512 -> 256)
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1280, 512, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        self.se = SEBlock(256)

        # pixel anomaly head (learned)
        self.anomaly_head = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
            nn.Sigmoid()
        )

        # global classifier
        self.global_classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        # prototypes handling:
        self.prototype_raw = None   # raw loaded prototypes (numpy -> Tensor)
        self.proto_projector = nn.Linear(1280, 256, bias=False)  # if raw prototypes are 1280-dim
        self.prototypes = None      # final tensor used (K,256)
        self.use_proto_as_input = bool(use_proto_as_input)  # rarely used; default False

        if prototypes_path is not None and os.path.exists(prototypes_path):
            arr = np.load(prototypes_path)
            t = torch.tensor(arr, dtype=torch.float32)
            self.prototype_raw = nn.Parameter(t)  # keep raw as a parameter so we can optionally fine-tune or regularize
            # prototypes will be computed at train time (projected) to match 256-dim

    def forward(self, x):
    # x: [B,3,H,W]
        feats1280 = self.backbone.extract_features(x)        # [B,1280,h,w]
    # processed_features: project then apply SE (these are the *processed* features)
        processed_features = self.feature_extractor(feats1280)   # [B,256,h,w]

    # Attention path (same pattern as your working script)
    # build a small attention module: conv(256->128)->bn->relu->conv(128->256)->sigmoid
        att = self.attention_conv(processed_features)            # attention weights [B,256,h,w], sigmoid inside
        attended_features = processed_features * att            # apply channel attention

    # anomaly head should operate on attended features (important for pixel localization)
        pixel_map = self.anomaly_head(attended_features)         # [B,1,h,w]
        pixel_map_up = F.interpolate(pixel_map, size=(x.shape[2], x.shape[3]),
                                 mode='bilinear', align_corners=False)

    # global classifier should act on processed_features (not the attended_features)
    # (your working script used processed_features for global head)
        global_score = self.global_classifier(processed_features) # [B,1]

    # prototypes alignment (if present) — compute on processed_features (so align matches the global-like embedding)
        proto_align_term = None
        proto_map_up = None
        if self.prototype_raw is not None:
        # project prototypes if needed and normalize as before
            prot = self.prototype_raw
            if prot.dim() == 2 and prot.shape[1] == 1280:
                prot_proj = self.proto_projector(prot)   # [K,256]
            elif prot.dim() == 2 and prot.shape[1] == 256:
                prot_proj = prot
            else:
                raise ValueError("Prototypes must be shape [K,1280] or [K,256]. Found: " + str(prot.shape))
            prot_proj = F.normalize(prot_proj.to(processed_features.device), dim=1)

            B,C,h,w = processed_features.shape
            flat_feats = processed_features.permute(0,2,3,1).reshape(-1, C)   # [B*H*W,256]
            flat_norm = F.normalize(flat_feats, dim=1)
            sim = torch.matmul(flat_norm, prot_proj.t())    # [Npix, K]
            dists = 1.0 - sim
            min_dists, _ = dists.min(dim=1)
            proto_align_term = min_dists.mean()
            proto_map = min_dists.reshape(B, h, w).unsqueeze(1)
            proto_map_up = F.interpolate(proto_map, size=(x.shape[2], x.shape[3]),
                                         mode='bilinear', align_corners=False)

        return pixel_map_up, global_score, proto_align_term, proto_map_up

# -------------------------
# Losses & helpers
# -------------------------
def focal_loss(pred, target, alpha=0.25, gamma=2.0):
    # stable focal for maps and global
    ce = F.binary_cross_entropy(pred, target, reduction='none')
    pt = torch.exp(-ce)
    loss = (alpha * (1 - pt) ** gamma * ce).mean()
    return loss

def prototype_diversity_loss(raw_prototypes):
    # Use projected prototypes if proto_projector exists; raw_prototypes is a nn.Parameter
    if raw_prototypes is None:
        return torch.tensor(0.0, device='cpu')
    device = raw_prototypes.device
    p = raw_prototypes
    # If shape is [K,1280] reduce using proto_projector outside this function (we will use proto_projector to get proj if needed).
    # For safety compute pairwise on projected if possible (will be handled in training loop).
    # here, we compute on raw: use Euclidean distances along dim=1
    with torch.no_grad():
        pass
    # We'll compute diversity on projected prototypes in training loop (so this is a placeholder)
    return torch.tensor(0.0, device=device)

# -------------------------
# Training loop (with warmup)
# -------------------------
def train_branch2(data_root, category='bottle',
                  prototypes_path=None,
                  batch_size=8, epochs=50, warmup_epochs=10,
                  lr=1e-4, proto_align_w=0.04, proto_div_w=0.01,
                  pixel_w=0.80, global_w=0.15,
                  use_proto_as_input=False,
                  checkpoint_prefix='branch2_stable'):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device:", device)

    # transforms
    train_tf = transforms.Compose([
        transforms.Resize((256,256)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.05,0.05,0.05,0.02),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    val_tf = transforms.Compose([
        transforms.Resize((256,256)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    train_ds = MVTecDataset(data_root, category, 'train', transform=train_tf)
    val_ds = MVTecDataset(data_root, category, 'test', transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = Branch2StableModel(backbone_name='efficientnet-b0', prototypes_path=prototypes_path,
                               use_proto_as_input=use_proto_as_input).to(device)

    # If prototype_raw present and it's large (1280), move proto_projector to same device and init projector carefully
    if model.prototype_raw is not None:
        model.proto_projector.to(device)

    # optimizer: include proto_projector and prototype_raw so they can be fine-tuned a little
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_pixel, best_global = 0.0, 0.0

    # Warmup: freeze backbone and feature_extractor for warmup_epochs (heads and prototype params will train)
    def set_requires_grad(module, req):
        for p in module.parameters():
            p.requires_grad = req

    set_requires_grad(model.backbone, False)
    set_requires_grad(model.feature_extractor, False)
    print(f"Warmup: backbone + feature_extractor frozen for {warmup_epochs} epochs.")

    for epoch in range(epochs):
        model.train()
        running = []
        for imgs, masks, labels in tqdm(train_loader, desc=f"[Train] Epoch {epoch+1}/{epochs}"):
            imgs = imgs.to(device)
            masks = masks.to(device)
            labels_t = labels.float().unsqueeze(1).to(device)

            optimizer.zero_grad()
            pixel_map, global_score, proto_align_term, proto_map_up = model(imgs)

            # core losses
            pixel_loss = focal_loss(pixel_map, masks)
            global_loss = focal_loss(global_score, labels_t)

            proto_align_loss = proto_align_term if proto_align_term is not None else torch.tensor(0.0, device=device)

            # compute diversity on projected prototypes if prototype_raw present
            proto_div_loss = torch.tensor(0.0, device=device)
            if model.prototype_raw is not None:
                with torch.no_grad():
                    prot = model.prototype_raw
                # project and compute pairwise distances (project on-the-fly to use projector weights)
                try:
                    prot_proj = model.proto_projector(prot.to(device))
                except Exception:
                    prot_proj = prot.to(device)
                # pairwise euclidean
                pdist = torch.cdist(prot_proj, prot_proj, p=2)
                eye = torch.eye(pdist.size(0), device=pdist.device).bool()
                pdist = pdist.masked_fill(eye, float('inf'))
                proto_div_loss = (1.0 / (pdist + 1e-6)).mean()

            # total_loss = pixel_w * pixel_loss + global_w * global_loss + proto_align_w * proto_align_loss + proto_div_w * proto_div_loss
            total_loss = 1.0 * pixel_loss + 0.2 * global_loss + 0.01 * proto_align_loss + 0.005 * proto_div_loss

            total_loss.backward()
            optimizer.step()
            running.append(total_loss.item())

        # after warmup_epochs, unfreeze backbone/feature_extractor
        if epoch + 1 == warmup_epochs:
            set_requires_grad(model.backbone, True)
            set_requires_grad(model.feature_extractor, True)
            print("Unfroze backbone and feature_extractor — now fine-tuning entire network.")

        scheduler.step()

        # validation
        model.eval()
        all_pix_preds, all_pix_tgts = [], []
        all_glob_preds, all_glob_tgts = [], []
        with torch.no_grad():
            for imgs, masks, labels in tqdm(val_loader, desc=f"[Val] Epoch {epoch+1}/{epochs}"):
                imgs = imgs.to(device)
                masks = masks.to(device)
                labels_t = labels.float().unsqueeze(1).to(device)
                pixel_map, global_score, _, _ = model(imgs)
                all_pix_preds.extend(pixel_map.cpu().numpy().flatten().tolist())
                all_pix_tgts.extend(masks.cpu().numpy().flatten().tolist())
                all_glob_preds.extend(global_score.cpu().numpy().flatten().tolist())
                all_glob_tgts.extend(labels_t.cpu().numpy().flatten().tolist())

        try:
            pixel_auc = roc_auc_score(all_pix_tgts, all_pix_preds)
        except Exception:
            pixel_auc = 0.0
        try:
            global_auc = roc_auc_score(all_glob_tgts, all_glob_preds)
        except Exception:
            global_auc = 0.0

        print(f"Epoch {epoch+1}/{epochs} | loss={np.mean(running):.6f} | Pixel AUROC={pixel_auc:.4f} | Global AUROC={global_auc:.4f}")

        # save best
        if pixel_auc > best_pixel:
            best_pixel = pixel_auc
            torch.save(model.state_dict(), f"{checkpoint_prefix}_best_pixel_{category}.pth")
            print(f"Saved best pixel model (AUROC {best_pixel:.4f})")
        if global_auc > best_global:
            best_global = global_auc
            torch.save(model.state_dict(), f"{checkpoint_prefix}_best_global_{category}.pth")
            print(f"Saved best global model (AUROC {best_global:.4f})")

    print("Training finished. Best pixel AUROC:", best_pixel, " Best global AUROC:", best_global)

# -------------------------
# CLI
# -------------------------
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="/content/drive/MyDrive/MVTec_AD")
    p.add_argument("--category", default="bottle")
    p.add_argument("--prototypes", default=None, help="path to prototypes .npy (optional)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--proto_align_w", type=float, default=0.04)
    p.add_argument("--proto_div_w", type=float, default=0.01)
    p.add_argument("--pixel_w", type=float, default=0.80)
    p.add_argument("--global_w", type=float, default=0.15)
    p.add_argument("--checkpoint_prefix", default="branch2_stable")
    args = p.parse_args()

    train_branch2(data_root=args.data_root, category=args.category,
                  prototypes_path=args.prototypes,
                  batch_size=args.batch, epochs=args.epochs, warmup_epochs=args.warmup,
                  lr=args.lr, proto_align_w=args.proto_align_w, proto_div_w=args.proto_div_w,
                  pixel_w=args.pixel_w, global_w=args.global_w,
                  checkpoint_prefix=args.checkpoint_prefix)
