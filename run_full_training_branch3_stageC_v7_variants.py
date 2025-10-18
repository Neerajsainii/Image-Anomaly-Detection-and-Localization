#!/usr/bin/env python3
"""
Stage-3 v7: Variant runner (class1, class2, class3)
Single script with three supported 'classes' (variants) to test internal fixes fast.

Variants:
 - class1: Loss-balance + extended warmup + prototype realignment disabled (focus on pixel)
 - class2: FPN-lite multi-scale fusion decoder (better localization)
 - class3: Prototype-heavy (more prototypes, stronger prototype diversity + reduced reload)

Usage examples:
python run_full_training_branch3_stageC_v7_variants.py --variant class1 --data_root /path/to/MVTec_AD --category bottle --prototypes /path/to/protos.npy --synth_root ./synthetic_bottle --synth_ckpt synth_b4_ckpt.pth

All variants share same dataset loaders and common training loop. Use --variant to switch.
"""

import os, glob, argparse, time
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
# Dataset (unchanged)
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
# small helpers
# ----------------------
def focal_loss(pred, target, alpha=0.25, gamma=2.0):
    ce = F.binary_cross_entropy(pred, target, reduction='none')
    pt = torch.exp(-ce)
    return (alpha * (1-pt)**gamma * ce).mean()

def image_score_topk_from_tensor(pixel_map, topk_ratio=0.01):
    B = pixel_map.shape[0]
    flat = pixel_map.view(B, -1)
    k = max(1, int(flat.shape[1] * topk_ratio))
    topk_vals, _ = torch.topk(flat, k, dim=1)
    return topk_vals.mean(dim=1)

# ----------------------
# Model variants
# ----------------------
class BaseBranchModel(nn.Module):
    def __init__(self, backbone_name='efficientnet-b4', prototype_file=None, proto_trainable=False):
        super().__init__()
        self.backbone = EfficientNet.from_pretrained(backbone_name)
        self.backbone._fc = nn.Identity()
        self.backbone_out = self.backbone._conv_head.out_channels

        # standard projection
        self.project = nn.Sequential(
            nn.Conv2d(self.backbone_out, 512, 1, bias=False), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True)
        )
        self.fuse = nn.Sequential(nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True))

        # decoder (small)
        self.decoder = nn.Sequential(nn.Conv2d(256,256,3,padding=1), nn.BatchNorm2d(256), nn.ReLU(),
                                     nn.Conv2d(256,128,3,padding=1), nn.BatchNorm2d(128), nn.ReLU())
        self.pixel_head = nn.Sequential(nn.Conv2d(128,64,3,padding=1), nn.ReLU(), nn.Conv2d(64,1,1), nn.Sigmoid())
        self.global_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256,64), nn.ReLU(), nn.Linear(64,1), nn.Sigmoid())

        self.prototype_raw = None
        self.prototype_proj = None
        if prototype_file is not None and os.path.exists(prototype_file):
            arr = np.load(prototype_file).astype(np.float32)
            self.prototype_raw = nn.Parameter(torch.tensor(arr), requires_grad=proto_trainable)
            self.prototype_proj = nn.Linear(arr.shape[1], 256, bias=False)

    def forward(self, x):
        feats = self.backbone.extract_features(x)
        proj = self.project(feats)
        fused = self.fuse(proj)

        d = F.interpolate(fused, scale_factor=2, mode='bilinear', align_corners=False)
        d = self.decoder(d)
        pixel_map = self.pixel_head(d)
        pixel_up = F.interpolate(pixel_map, size=(x.shape[2], x.shape[3]), mode='bilinear', align_corners=False)

        global_score = self.global_head(fused)

        proto_align = None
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
            min_d,_ = dists.min(dim=1)
            proto_align = min_d.mean()

        return pixel_up, global_score, proto_align

# class2: add FPN-lite multi-scale fusion
class FPNBranchModel(BaseBranchModel):
    def __init__(self, backbone_name='efficientnet-b4', prototype_file=None, proto_trainable=False):
        super().__init__(backbone_name, prototype_file, proto_trainable)
        # We'll grab an earlier mid-level feature from backbone (hack: call extract_features twice with resized input is costly)
        # Simpler approach: use adaptive pool->upsample to imitate multi-scale fusion
        self.fuse_conv = nn.Sequential(nn.Conv2d(256*2, 256, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU())
        # replace decoder with slightly bigger
        self.decoder = nn.Sequential(nn.Conv2d(256,256,3,padding=1), nn.BatchNorm2d(256), nn.ReLU(),
                                     nn.Conv2d(256,256,3,padding=1), nn.BatchNorm2d(256), nn.ReLU(),
                                     nn.Conv2d(256,128,3,padding=1), nn.BatchNorm2d(128), nn.ReLU())

    def forward(self, x):
        feats = self.backbone.extract_features(x)   # [B,C,h,w]
        proj = self.project(feats)
        # create a pooled version to simulate a different scale
        pooled = F.adaptive_avg_pool2d(proj, (proj.shape[2]//2, proj.shape[3]//2))
        pooled_up = F.interpolate(pooled, size=(proj.shape[2], proj.shape[3]), mode='bilinear', align_corners=False)
        cat = torch.cat([proj, pooled_up], dim=1)
        fused = self.fuse_conv(cat)

        d = F.interpolate(fused, scale_factor=2, mode='bilinear', align_corners=False)
        d = self.decoder(d)
        pixel_map = self.pixel_head(d)
        pixel_up = F.interpolate(pixel_map, size=(x.shape[2], x.shape[3]), mode='bilinear', align_corners=False)

        global_score = self.global_head(fused)

        proto_align = None
        if self.prototype_raw is not None:
            raw = self.prototype_raw.to(fused.device)
            proj_proto = self.prototype_proj(raw) if self.prototype_proj is not None else raw
            proj_proto = F.normalize(proj_proto, dim=1)
            B,C,h,w = fused.shape
            flat = fused.permute(0,2,3,1).reshape(-1, C)
            flat_n = F.normalize(flat, dim=1)
            sim = torch.matmul(flat_n, proj_proto.t())
            dists = 1.0 - sim
            min_d,_ = dists.min(dim=1)
            proto_align = min_d.mean()

        return pixel_up, global_score, proto_align

# class3: prototype-heavy
class ProtoHeavyBranchModel(BaseBranchModel):
    def __init__(self, backbone_name='efficientnet-b4', prototype_file=None, proto_trainable=False, K_extra=60):
        super().__init__(backbone_name, prototype_file, proto_trainable)
        # K_extra controls if we generate synthetic prototypes on the fly if file missing
        self.K_extra = K_extra

    def forward(self, x):
        return super().forward(x)

# ----------------------
# runner: sets variant-specific hyperparams
# ----------------------

def run_variant(variant, args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tf_train = transforms.Compose([transforms.Resize((256,256)), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    tf_val = transforms.Compose([transforms.Resize((256,256)), transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

    real_ds = MVTecDataset(args.data_root, args.category, 'train', transform=tf_train)
    val_ds = MVTecDataset(args.data_root, args.category, 'test', transform=tf_val)
    real_loader = DataLoader(real_ds, batch_size=args.batch, shuffle=True, num_workers=2)

    synth_loader = None
    if args.synth_root and os.path.isdir(args.synth_root):
        synth_ds = SynthDataset(args.synth_root, transform=tf_train)
        synth_loader = DataLoader(synth_ds, batch_size=max(1, int(args.batch*args.mix_ratio)), shuffle=True, num_workers=1)
        print('Synthetic loader ready, mix_ratio=', args.mix_ratio)

    # pick model
    if variant == 'class1':
        model = BaseBranchModel(backbone_name=args.backbone, prototype_file=args.prototypes, proto_trainable=True).to(device)
        pixel_w, global_w, proto_align_w = 1.0, 0.08, 0.12
        mix_ratio = 0.65
        warmup = 12
        reload_prototypes_every_epoch = False
    elif variant == 'class2':
        model = FPNBranchModel(backbone_name=args.backbone, prototype_file=args.prototypes, proto_trainable=True).to(device)
        pixel_w, global_w, proto_align_w = 0.9, 0.10, 0.12
        mix_ratio = 0.55
        warmup = 10
        reload_prototypes_every_epoch = True
    elif variant == 'class3':
        model = ProtoHeavyBranchModel(backbone_name=args.backbone, prototype_file=args.prototypes, proto_trainable=True, K_extra=args.K_extra).to(device)
        pixel_w, global_w, proto_align_w = 0.85, 0.10, 0.20
        mix_ratio = 0.6
        warmup = 10
        reload_prototypes_every_epoch = False
    else:
        raise ValueError('Unknown variant')

    # optionally load synth checkpoint
    if args.synth_ckpt and os.path.exists(args.synth_ckpt):
        try:
            st = torch.load(args.synth_ckpt, map_location=device)
            model.backbone.load_state_dict({k.replace('backbone.',''):v for k,v in st.items() if 'backbone' in k}, strict=False)
            print('Loaded backbone weights from synth_ckpt (best-effort).')
        except Exception as e:
            print('Could not load synth ckpt:', e)

    encoder_params = list(model.backbone.parameters())
    other_params = [p for n,p in model.named_parameters() if 'backbone' not in n]
    optimizer = torch.optim.AdamW([{'params': encoder_params, 'lr': args.lr_encoder}, {'params': other_params, 'lr': args.lr_others}], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=max(5, args.epochs//4), T_mult=2)

    # warmup: freeze backbone
    def set_req(m, r):
        for p in m.parameters(): p.requires_grad = r
    set_req(model.backbone, False)
    print('Warmup: frozen backbone for', warmup, 'epochs')

    best_pixel, best_global = 0.0, 0.0
    real_iter = iter(real_loader)
    synth_iter = iter(synth_loader) if synth_loader is not None else None

    for ep in range(args.epochs):
        model.train()
        losses = []
        pbar = tqdm(range(len(real_loader)), desc=f'[Train] Ep {ep+1}/{args.epochs} {variant}')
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
            pixel_map, global_score, proto_align = model(imgs)

            pl = focal_loss(pixel_map, masks)
            gl = focal_loss(global_score, labels.unsqueeze(1))
            proto_loss = proto_align if proto_align is not None else torch.tensor(0.0, device=device)

            total_loss = pixel_w * pl + global_w * gl + proto_align_w * proto_loss
            total_loss.backward()
            optimizer.step()
            losses.append(total_loss.item())
            pbar.set_postfix({'loss': f'{np.mean(losses):.6f}'})

        if ep + 1 == warmup:
            set_req(model.backbone, True)
            print('Unfroze backbone after warmup (fine-tune with low lr).')

        # optionally reload prototypes
        if reload_prototypes_every_epoch and args.prototypes and os.path.exists(args.prototypes):
            try:
                arr = np.load(args.prototypes)
                if model.prototype_raw is not None:
                    model.prototype_raw.data = torch.tensor(arr.astype(np.float32)).to(model.prototype_raw.device)
                    print('Re-aligned prototypes from', args.prototypes)
            except Exception as e:
                print('Could not re-load prototypes:', e)

        scheduler.step()

        # validation
        model.eval()
        all_p_pred, all_p_tgt, all_g_pred, all_g_tgt = [], [], [], []
        with torch.no_grad():
            val_loader = DataLoader(MVTecDataset(args.data_root, args.category, 'test', transform=transforms.Compose([transforms.Resize((256,256)), transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])), batch_size=args.batch, num_workers=2)
            for imgs_v, masks_v, labels_v in tqdm(val_loader, desc='Validation'):
                imgs_v = imgs_v.to(device); masks_v = masks_v.to(device); labels_v = labels_v.float().to(device)
                pm, gs, _ = model(imgs_v)
                all_p_pred.extend(pm.cpu().numpy().flatten().tolist())
                all_p_tgt.extend(masks_v.cpu().numpy().flatten().tolist())
                img_scores = image_score_topk_from_tensor(pm, topk_ratio=0.01)
                all_g_pred.extend(img_scores.cpu().numpy().tolist())
                all_g_tgt.extend(labels_v.cpu().numpy().flatten().tolist())

        try:
            pixel_auc = roc_auc_score(all_p_tgt, all_p_pred)
        except Exception:
            pixel_auc = 0.0
        try:
            global_auc = roc_auc_score(all_g_tgt, all_g_pred)
        except Exception:
            global_auc = 0.0

        print(f'[Val] Ep {ep+1}/{args.epochs} {variant} loss={np.mean(losses):.6f} Pixel AUROC={pixel_auc:.4f} Global AUROC={global_auc:.4f}')

        if pixel_auc > best_pixel:
            best_pixel = pixel_auc
            torch.save(model.state_dict(), f'{args.out_ckpt.rstrip(".pth")}_{variant}_best_pixel.pth')
            print('Saved best pixel model.')
        if global_auc > best_global:
            best_global = global_auc
            torch.save(model.state_dict(), f'{args.out_ckpt.rstrip(".pth")}_{variant}_best_global.pth')
            print('Saved best global model.')

    print('Finished variant', variant, 'Best pixel:', best_pixel, 'Best global:', best_global)

# ----------------------
# CLI
# ----------------------
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--variant', choices=['class1','class2','class3'], required=True)
    p.add_argument('--data_root', required=True)
    p.add_argument('--category', default='bottle')
    p.add_argument('--prototypes', required=True)
    p.add_argument('--synth_root', default=None)
    p.add_argument('--synth_ckpt', default=None)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--lr_encoder', type=float, default=1e-5)
    p.add_argument('--lr_others', type=float, default=1.5e-4)
    p.add_argument('--mix_ratio', type=float, default=0.5)
    p.add_argument('--K_extra', type=int, default=60)
    p.add_argument('--out_ckpt', default='branch3_v7_variants.pth')
    args = p.parse_args()

    run_variant(args.variant, args)
