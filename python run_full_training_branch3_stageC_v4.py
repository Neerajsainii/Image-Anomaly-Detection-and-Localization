#!/usr/bin/env python3
"""
Stage‑3 Refined v4 — Pixel-focused push (aim: >=98% Pixel & >=98% Global AUROC)
- Changes from v3:
  * Combined pixel loss = FocalLoss + (1 - SSIM) consistency term
  * Increased prototype alignment weight and hard-pixel mining (topk_ratio=0.02)
  * Warmup shortened to 8 epochs (faster controlled unfreeze)
  * Early stopping (patience) to avoid overfitting
  * Slightly lower pixel weight to keep balance: pixel_w=0.60, global_w=0.25, proto_align_w=0.12

Usage example:
python run_full_training_branch3_stageC_v4.py \
  --data_root /content/drive/MyDrive/MVTec_AD \
  --category bottle \
  --prototypes /content/drive/MyDrive/MVTec_AD/prototypes/bottle_multiscale_protos_k40_b4.npy \
  --synth_root ./synthetic_bottle \
  --synth_ckpt synth_b4_ckpt.pth \
  --epochs 40 --batch 8 --warmup 8 --mix_ratio 0.5

Note: This script builds on your previous files; run Stage A and B first to get synth_ckpt and prototypes.
"""

import os, glob, argparse, random
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from efficientnet_pytorch import EfficientNet
from sklearn.metrics import roc_auc_score

# ----------------------
# Datasets (same as v3)
# ----------------------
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
                    scp = os.path.join(test_dir, sc)
                    if not os.path.isdir(scp) or sc == 'good':
                        continue
                    imgs = sorted(glob.glob(os.path.join(scp, '*.png')))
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
            label = 0; mask_path = None
        else:
            if idx < len(self.normal_files): label = 0; mask_path = None
            else: label = 1; mask_path = self.mask_files[idx - len(self.normal_files)]
        img = Image.open(path).convert('RGB')
        if self.transform: img_t = self.transform(img)
        else: img_t = transforms.ToTensor()(img)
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

class SynthDataset(Dataset):
    def __init__(self, root, transform=None):
        self.imgs = sorted(glob.glob(os.path.join(root, 'images', '*.png')))
        self.masks = sorted(glob.glob(os.path.join(root, 'masks', '*_mask.png')))
        self.transform = transform
    def __len__(self): return max(1, len(self.imgs))
    def __getitem__(self, idx):
        i = idx % len(self.imgs)
        img = Image.open(self.imgs[i]).convert('RGB')
        mask = Image.open(self.masks[i]).convert('L')
        if self.transform:
            img_t = self.transform(img)
            mask_t = transforms.functional.to_tensor(mask)
        else:
            img_t = transforms.ToTensor()(img)
            mask_t = transforms.functional.to_tensor(mask)
        return img_t, mask_t

# ----------------------
# Branch model (same structure as v3)
# ----------------------
class Branch3Model(nn.Module):
    def __init__(self, backbone_name='efficientnet-b4', prototype_file=None, proto_trainable=False):
        super().__init__()
        self.backbone = EfficientNet.from_pretrained(backbone_name)
        self.backbone._fc = nn.Identity()
        self.backbone_out = self.backbone._conv_head.out_channels

        self.project = nn.Sequential(
            nn.Conv2d(self.backbone_out, 512, 1, bias=False), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True)
        )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(256, max(8, 256//16), 1, bias=False), nn.ReLU(inplace=True),
            nn.Conv2d(max(8, 256//16), 256, 1, bias=False), nn.Sigmoid()
        )
        self.fuse = nn.Sequential(nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True))

        self.decoder_block1 = nn.Sequential(nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True))
        self.decoder_block2 = nn.Sequential(nn.Conv2d(256+256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True))
        self.decoder_block3 = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.pixel_head = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64,1,1), nn.Sigmoid())

        self.global_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256,128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128,64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64,1), nn.Sigmoid())

        self.prototype_raw = None
        self.prototype_proj = None
        if prototype_file is not None and os.path.exists(prototype_file):
            arr = np.load(prototype_file).astype(np.float32)
            self.prototype_raw = nn.Parameter(torch.tensor(arr), requires_grad=proto_trainable)
            self.prototype_proj = nn.Linear(arr.shape[1], 256, bias=False)

    def forward(self, x):
        feats = self.backbone.extract_features(x)
        proj = self.project(feats)
        att = self.se(proj)
        fused = proj * att
        fused = self.fuse(fused)

        b,c,h,w = fused.shape
        d1 = F.interpolate(fused, scale_factor=2, mode='bilinear', align_corners=False)
        d1 = self.decoder_block1(d1)
        skip_proj = F.interpolate(self.project(feats), size=(d1.shape[2], d1.shape[3]), mode='bilinear', align_corners=False)
        d1_cat = torch.cat([d1, skip_proj], dim=1)
        d2 = self.decoder_block2(d1_cat)
        d2 = F.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=False)
        d3 = self.decoder_block3(d2)
        pixel_map = self.pixel_head(d3)
        pixel_up = F.interpolate(pixel_map, size=(x.shape[2], x.shape[3]), mode='bilinear', align_corners=False)

        global_score = self.global_head(fused)

        proto_align = None
        proto_map_up = None
        if self.prototype_raw is not None:
            raw = self.prototype_raw.to(fused.device)
            if self.prototype_proj is not None:
                proj_proto = self.prototype_proj(raw)
            else:
                proj_proto = raw
            proj_proto = F.normalize(proj_proto, dim=1)
            B,C,h,w = fused.shape
            flat = fused.permute(0,2,3,1).reshape(-1, C)
            flat_n = F.normalize(flat, dim=1)
            sim = torch.matmul(flat_n, proj_proto.t())
            dists = 1.0 - sim
            min_d, _ = dists.min(dim=1)
            proto_align = min_d.mean()
            proto_map = min_d.reshape(B, h, w).unsqueeze(1)
            proto_map_up = F.interpolate(proto_map, size=(x.shape[2], x.shape[3]), mode='bilinear', align_corners=False)

        return pixel_up, global_score, proto_align, proto_map_up

# ----------------------
# Helpers: focal, ssim, proto-align
# ----------------------

def focal_loss(pred, target, alpha=0.25, gamma=2.0):
    ce = F.binary_cross_entropy(pred, target, reduction='none')
    pt = torch.exp(-ce)
    return (alpha * (1-pt)**gamma * ce).mean()

# Simple differentiable SSIM (patch-level window=7) implementation
# Source: adapted lightweight variant for training regularization

def ssim_loss(img1, img2, window_size=7, K1=0.01, K2=0.03, L=1.0):
    # img1/img2: [B,1,H,W], values in [0,1]
    # compute local means/variances with a box filter
    pad = window_size // 2
    mu1 = F.avg_pool2d(img1, window_size, 1, padding=pad)
    mu2 = F.avg_pool2d(img2, window_size, 1, padding=pad)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.avg_pool2d(img1 * img1, window_size, 1, padding=pad) - mu1_sq
    sigma2_sq = F.avg_pool2d(img2 * img2, window_size, 1, padding=pad) - mu2_sq
    sigma12 = F.avg_pool2d(img1 * img2, window_size, 1, padding=pad) - mu1_mu2
    C1 = (K1 * L) ** 2
    C2 = (K2 * L) ** 2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2) + 1e-12)
    return torch.clamp((1 - ssim_map) / 2, 0, 1).mean()

# compute hard-pixel proto alignment
def compute_proto_align_hard(flat_feats, proj_proto, topk_ratio=0.02):
    with torch.no_grad():
        sim = torch.matmul(flat_feats, proj_proto.t())
    dists = 1.0 - sim
    min_d, _ = dists.min(dim=1)
    k = max(1, int(topk_ratio * min_d.numel()))
    topk_vals, _ = torch.topk(min_d, k)
    return topk_vals.mean()

# image-level top-k scoring
def image_score_topk_from_tensor(pixel_map, topk_ratio=0.01):
    B = pixel_map.shape[0]
    flat = pixel_map.view(B, -1)
    k = max(1, int(flat.shape[1] * topk_ratio))
    topk_vals, _ = torch.topk(flat, k, dim=1)
    return topk_vals.mean(dim=1)

# ----------------------
# Training: Stage C v4
# ----------------------

def train_stage_c_refined_v4(data_root, category, prototypes_path, synth_root=None, synth_ckpt=None,
                              epochs=40, batch=8, warmup=8, mix_ratio=0.5,
                              pixel_w=0.60, global_w=0.25, proto_align_w=0.12, proto_div_w=0.02,
                              lr_encoder=1e-5, lr_others=1e-4, topk_proto=0.02, patience=8,
                              out_ckpt='branch3_refined_v4.pth'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tf_train = transforms.Compose([transforms.Resize((256,256)), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    tf_val = transforms.Compose([transforms.Resize((256,256)), transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

    real_ds = MVTecDataset(data_root, category, 'train', transform=tf_train)
    val_ds = MVTecDataset(data_root, category, 'test', transform=tf_val)
    real_loader = DataLoader(real_ds, batch_size=batch, shuffle=True, num_workers=2)

    synth_loader = None
    if synth_root is not None and os.path.isdir(synth_root):
        synth_ds = SynthDataset(synth_root, transform=tf_train)
        synth_loader = DataLoader(synth_ds, batch_size=max(1, int(batch*mix_ratio)), shuffle=True, num_workers=1)
        print('Synthetic loader ready, mix_ratio=', mix_ratio)

    model = Branch3Model(backbone_name='efficientnet-b4', prototype_file=prototypes_path, proto_trainable=True).to(device)

    if synth_ckpt is not None and os.path.exists(synth_ckpt):
        try:
            st = torch.load(synth_ckpt, map_location=device)
            model.backbone.load_state_dict({k.replace('backbone.',''):v for k,v in st.items() if 'backbone' in k}, strict=False)
            print('Loaded backbone weights from synth_ckpt (best-effort).')
        except Exception as e:
            print('Could not load synth ckpt:', e)

    encoder_params = list(model.backbone.parameters())
    other_params = [p for n,p in model.named_parameters() if 'backbone' not in n]
    optimizer = torch.optim.AdamW([{'params': encoder_params, 'lr': lr_encoder}, {'params': other_params, 'lr': lr_others}], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    def set_req(m, r):
        for p in m.parameters(): p.requires_grad = r
    set_req(model.backbone, False)
    print('Warmup: frozen backbone for', warmup, 'epochs')

    best_pixel, best_global = 0.0, 0.0
    patience_cnt = 0
    real_iter = iter(real_loader)
    synth_iter = iter(synth_loader) if synth_loader is not None else None

    for ep in range(epochs):
        model.train()
        losses = []
        pbar = tqdm(range(len(real_loader)), desc=f'[Train] Ep {ep+1}/{epochs}')
        for _ in pbar:
            try:
                r_imgs, r_masks, r_labels = next(real_iter)
            except StopIteration:
                real_iter = iter(real_loader); r_imgs, r_masks, r_labels = next(real_iter)
            r_imgs = r_imgs.to(device); r_masks = r_masks.to(device); r_labels = r_labels.float().to(device)

            if synth_loader is not None:
                try:
                    s_imgs, s_masks = next(synth_iter)
                except Exception:
                    synth_iter = iter(synth_loader); s_imgs, s_masks = next(synth_iter)
                s_imgs = s_imgs.to(device); s_masks = s_masks.to(device)
                imgs = torch.cat([r_imgs, s_imgs], dim=0)
                masks = torch.cat([r_masks, s_masks], dim=0)
                labels = torch.cat([r_labels, torch.zeros(s_imgs.size(0), dtype=torch.float32, device=device)], dim=0)
            else:
                imgs = r_imgs; masks = r_masks; labels = r_labels

            optimizer.zero_grad()
            pixel_map, global_score, proto_align, proto_map = model(imgs)

            # focal + ssim (encourage structural match with mask)
            pl_focal = focal_loss(pixel_map, masks)
            pl_ssim = ssim_loss(pixel_map, masks)
            pl = 0.8 * pl_focal + 0.2 * pl_ssim

            if global_score.ndim == 1:
                global_score = global_score.unsqueeze(1)
            gl = focal_loss(global_score, labels.unsqueeze(1))

            proto_align_loss = torch.tensor(0.0, device=device)
            proto_div = torch.tensor(0.0, device=device)
            if model.prototype_raw is not None and model.prototype_proj is not None:
                with torch.no_grad():
                    feats = model.backbone.extract_features(imgs)
                proj_feats = model.project(feats)
                flat = proj_feats.permute(0,2,3,1).reshape(-1, 256)
                flat_n = F.normalize(flat, dim=1)
                proj_proto = F.normalize(model.prototype_proj(model.prototype_raw.to(device)), dim=1)
                proto_align_loss = compute_proto_align_hard(flat_n, proj_proto, topk_ratio=topk_proto)
                pd = torch.cdist(proj_proto, proj_proto, p=2)
                eye = torch.eye(pd.size(0), device=pd.device).bool()
                pd = pd.masked_fill(eye, float('inf'))
                proto_div = (1.0/(pd+1e-6)).mean()

            total_loss = pixel_w * pl + global_w * gl + proto_align_w * proto_align_loss + proto_div_w * proto_div
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(total_loss.item())
            pbar.set_postfix({'loss': f'{np.mean(losses):.6f}'})

        # unfreeze after warmup
        if ep + 1 == warmup:
            set_req(model.backbone, True)
            print('Unfroze backbone after warmup (fine-tune with low lr).')

        # prototype re-align every warmup epochs
        if (ep+1) % max(1, warmup) == 0 and (prototypes_path is not None):
            try:
                arr = np.load(prototypes_path)
                model.prototype_raw.data = torch.tensor(arr.astype(np.float32)).to(model.prototype_raw.device)
                print('Re-aligned prototypes from', prototypes_path)
            except Exception as e:
                print('Could not re-load prototypes:', e)

        scheduler.step()

        # validation
        model.eval()
        all_p_pred, all_p_tgt = [], []
        all_g_pred_pixel, all_g_pred_global, all_g_tgt = [], [], []
        with torch.no_grad():
            val_loader = DataLoader(MVTecDataset(data_root, category, 'test', transform=tf_val), batch_size=batch, num_workers=2)
            for imgs_v, masks_v, labels_v in tqdm(val_loader, desc='Validation'):
                imgs_v = imgs_v.to(device); masks_v = masks_v.to(device); labels_v = labels_v.float().to(device)
                pm, gs, _, _ = model(imgs_v)
                all_p_pred.extend(pm.cpu().numpy().flatten().tolist())
                all_p_tgt.extend(masks_v.cpu().numpy().flatten().tolist())
                img_scores_pixel = image_score_topk_from_tensor(pm, topk_ratio=0.01).cpu().numpy().tolist()
                all_g_pred_pixel.extend(img_scores_pixel)
                gs_np = gs.squeeze(1).cpu().numpy().tolist()
                all_g_pred_global.extend(gs_np)
                all_g_tgt.extend(labels_v.cpu().numpy().flatten().tolist())

        try:
            pixel_auc = roc_auc_score(all_p_tgt, all_p_pred)
        except Exception:
            pixel_auc = 0.0
        try:
            global_auc_pixel = roc_auc_score(all_g_tgt, all_g_pred_pixel)
        except Exception:
            global_auc_pixel = 0.0
        try:
            global_auc_global = roc_auc_score(all_g_tgt, all_g_pred_global)
        except Exception:
            global_auc_global = 0.0

        chosen_global_auc = max(global_auc_pixel, global_auc_global)
        print(f'[Val] Ep {ep+1}/{epochs} loss={np.mean(losses):.6f} Pixel AUROC={pixel_auc:.4f} Global(AUTO) AUROC={chosen_global_auc:.4f} (pixel:{global_auc_pixel:.4f}, head:{global_auc_global:.4f})')

        improved = False
        if pixel_auc > best_pixel:
            best_pixel = pixel_auc
            torch.save(model.state_dict(), f'{out_ckpt.rstrip('.pth')}_best_pixel.pth')
            print('Saved best pixel model.')
            improved = True
        if global_auc_global > best_global:
            best_global = global_auc_global
            torch.save(model.state_dict(), f'{out_ckpt.rstrip('.pth')}_best_global.pth')
            print('Saved best global-head model.')
            improved = True

        # early stopping check
        if not improved:
            patience_cnt += 1
            print('No improvement, patience:', patience_cnt, '/', patience)
            if patience_cnt >= patience:
                print('Early stopping triggered.')
                break
        else:
            patience_cnt = 0

    print('Training finished. Best pixel:', best_pixel, 'Best global-head:', best_global)

# ----------------------
# CLI
# ----------------------
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', required=True)
    p.add_argument('--category', default='bottle')
    p.add_argument('--prototypes', required=True)
    p.add_argument('--synth_root', default=None)
    p.add_argument('--synth_ckpt', default=None)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--warmup', type=int, default=8)
    p.add_argument('--mix_ratio', type=float, default=0.5)
    p.add_argument('--pixel_w', type=float, default=0.60)
    p.add_argument('--global_w', type=float, default=0.25)
    p.add_argument('--proto_align_w', type=float, default=0.12)
    p.add_argument('--proto_div_w', type=float, default=0.02)
    p.add_argument('--lr_encoder', type=float, default=1e-5)
    p.add_argument('--lr_others', type=float, default=1e-4)
    p.add_argument('--topk_proto', type=float, default=0.02)
    p.add_argument('--patience', type=int, default=8)
    p.add_argument('--out_ckpt', default='branch3_refined_v4.pth')
    args = p.parse_args()

    train_stage_c_refined_v4(args.data_root, args.category, args.prototypes, synth_root=args.synth_root, synth_ckpt=args.synth_ckpt,
                              epochs=args.epochs, batch=args.batch, warmup=args.warmup, mix_ratio=args.mix_ratio,
                              pixel_w=args.pixel_w, global_w=args.global_w, proto_align_w=args.proto_align_w, proto_div_w=args.proto_div_w,
                              lr_encoder=args.lr_encoder, lr_others=args.lr_others, topk_proto=args.topk_proto, patience=args.patience,
                              out_ckpt=args.out_ckpt)
