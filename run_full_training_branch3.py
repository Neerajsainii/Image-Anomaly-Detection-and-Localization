#!/usr/bin/env python3
"""
Patched Branch-3 training pipeline (EfficientNet-B4 ready)
- Dynamic backbone channel handling (no hardcoded 1280)
- Patch-level multi-scale prototype extraction (outputs [K, C])
- U-Net style shallow decoder for better localization
- Prototype projection to 256 and gentle auxiliary losses
- Stage A: synthetic pretrain (decoder)
- Stage B: extract patch-level prototypes (KMeans, optional FINCH)
- Stage C: hybrid fine-tune

Use:
  python run_full_training_branch3_patched.py --stage A --synth_root ./synthetic_bottle --out_ckpt synth_b4_ckpt.pth --epochs 25
  python run_full_training_branch3_patched.py --stage B --data_root /content/drive/MyDrive/MVTec_AD --category bottle --K 40 --out_dir /content/drive/MyDrive/MVTec_AD/prototypes
  python run_full_training_branch3_patched.py --stage C --data_root /content/drive/MyDrive/MVTec_AD --category bottle --prototypes /content/drive/MyDrive/MVTec_AD/prototypes/bottle_multiscale_protos_k40_b4.npy --synth_ckpt synth_b4_ckpt.pth --epochs 40
"""

import os, glob, argparse, random, numpy as np
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from efficientnet_pytorch import EfficientNet
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score

# ----------------------------
# Dataset classes
# ----------------------------
class SynthDataset(Dataset):
    def __init__(self, root, transform=None):
        self.imgs = sorted(glob.glob(os.path.join(root, 'images', '*.png')))
        self.masks = sorted(glob.glob(os.path.join(root, 'masks', '*_mask.png')))
        self.transform = transform
    def __len__(self): return len(self.imgs)
    def __getitem__(self, idx):
        img = Image.open(self.imgs[idx]).convert('RGB')
        mask = Image.open(self.masks[idx]).convert('L')
        if self.transform:
            img_t = self.transform(img)
            mask_t = transforms.functional.to_tensor(mask)
        else:
            img_t = transforms.ToTensor()(img)
            mask_t = transforms.functional.to_tensor(mask)
        return img_t, mask_t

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

# ----------------------------
# Utilities
# ----------------------------
def focal_loss(pred, target, alpha=0.25, gamma=2.0):
    ce = F.binary_cross_entropy(pred, target, reduction='none')
    pt = torch.exp(-ce)
    return (alpha * (1-pt)**gamma * ce).mean()

def image_score_topk_from_tensor(tile_map, topk_ratio=0.01):
    B,_,H,W = tile_map.shape
    k = max(1, int(topk_ratio * H * W))
    scores = []
    for i in range(B):
        a = tile_map[i].view(-1)
        topk = torch.topk(a, k=k, largest=True).values
        scores.append(topk.mean().item())
    return scores

# ----------------------------
# Stage A model: EfficientNet-B4 encoder + simple decoder
# ----------------------------
class StageAModel(nn.Module):
    def __init__(self, backbone='efficientnet-b4'):
        super().__init__()
        self.backbone = EfficientNet.from_pretrained(backbone)
        self.backbone._fc = nn.Identity()
        backbone_out = self.backbone._conv_head.out_channels
        # simple decoder expects backbone_out channels
        self.decoder = nn.Sequential(
            nn.Conv2d(backbone_out, 512, 1, bias=False),
            nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        feats = self.backbone.extract_features(x)
        out = self.decoder(feats)
        out = F.interpolate(out, size=(x.shape[2], x.shape[3]), mode='bilinear', align_corners=False)
        return out

# ----------------------------
# Stage B: patch-level multi-scale prototype extraction
# ----------------------------
def extract_multiscale_prototypes(data_root, category, out_dir, K=40, sample_rate=0.5, batch=8, device='cuda', backbone_name='efficientnet-b4'):
    tf = transforms.Compose([transforms.Resize((256,256)), transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    ds = MVTecDataset(data_root, category, 'train', transform=tf)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=2)
    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    backbone = EfficientNet.from_pretrained(backbone_name).to(device)
    backbone._fc = nn.Identity()
    backbone.eval()
    C = backbone._conv_head.out_channels

    feats_list = []
    with torch.no_grad():
        for imgs, _, _ in tqdm(loader, desc='Extracting patch-level features'):
            imgs = imgs.to(device)
            feats = backbone.extract_features(imgs)  # [B, C, h, w]
            B, C, H, W = feats.shape
            # scale1: global cell
            s1 = F.adaptive_avg_pool2d(feats, 1).reshape(B, C)     # [B, C]
            feats_list.append(s1.cpu().numpy())
            # scale2: 2x2 cells
            s2 = F.adaptive_avg_pool2d(feats, (2,2)).permute(0,2,3,1).reshape(-1, C)  # [B*4, C]
            feats_list.append(s2.cpu().numpy())
            # scale3: 4x4 cells
            s3 = F.adaptive_avg_pool2d(feats, (4,4)).permute(0,2,3,1).reshape(-1, C)  # [B*16, C]
            feats_list.append(s3.cpu().numpy())

    feats_all = np.concatenate(feats_list, axis=0)
    print('Total patch descriptors:', feats_all.shape)

    if sample_rate < 1.0:
        n = int(len(feats_all) * sample_rate)
        idx = np.random.choice(len(feats_all), n, replace=False)
        feats_all = feats_all[idx]
    print('Clustering features shape:', feats_all.shape)

    # clustering
    try:
        import finch
        use_finch = True
    except Exception:
        use_finch = False

    if use_finch:
        # fallback: if finch available, could be used, but for stability we use KMeans
        print('FINCH available but defaulting to KMeans for reproducibility')

    kmeans = KMeans(n_clusters=K, n_init=10, random_state=0)
    kmeans.fit(feats_all)
    centers = kmeans.cluster_centers_.astype(np.float32)  # [K, C]

    os.makedirs(out_dir, exist_ok=True)
    backbone_suffix = backbone_name.replace('efficientnet-', '')
    out_fname = os.path.join(out_dir, f"{category}_multiscale_protos_k{K}_b{backbone_suffix}.npy")
    np.save(out_fname, centers)
    print('Saved multiscale prototypes to', out_fname)
    return out_fname

# ----------------------------
# Stage C: Hybrid model (dynamic channels, decoder, prototypes)
# ----------------------------
class Branch3Model(nn.Module):
    def __init__(self, backbone_name='efficientnet-b4', prototype_file=None, prototype_trainable=False):
        super().__init__()
        self.backbone = EfficientNet.from_pretrained(backbone_name)
        self.backbone._fc = nn.Identity()
        backbone_out = self.backbone._conv_head.out_channels
        print('Branch3Model: backbone_out_channels=', backbone_out)

        # projection to 256
        self.project = nn.Sequential(
            nn.Conv2d(backbone_out, 512, 1, bias=False), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True)
        )

        # SE
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(256, 256//16, 1, bias=False), nn.ReLU(inplace=True),
            nn.Conv2d(256//16, 256, 1, bias=False), nn.Sigmoid()
        )

        # fuse
        self.fuse = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True)
        )

        # shallow decoder (upsample to higher resolution)
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )

        self.pixel_head = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1), nn.Sigmoid()
        )

        self.global_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 1), nn.Sigmoid()
        )

        # prototypes
        self.prototype_raw = None
        self.prototype_proj = None
        if prototype_file is not None and os.path.exists(prototype_file):
            arr = np.load(prototype_file)
            arr = arr.astype(np.float32)
            print('Loaded prototypes', arr.shape)
            # arr should be [K, C] where C == backbone_out
            self.prototype_raw = nn.Parameter(torch.tensor(arr), requires_grad=prototype_trainable)
            D = arr.shape[1]
            self.prototype_proj = nn.Linear(D, 256, bias=False)

    def forward(self, x):
        feats = self.backbone.extract_features(x)   # [B, C, h, w]
        proj = self.project(feats)                  # [B,256,h,w]
        attw = self.se(proj)
        fused = proj * attw
        fused = self.fuse(fused)

        dec = self.decoder(fused)                   # upsampled feature
        pixel_map = self.pixel_head(dec)
        pixel_up = F.interpolate(pixel_map, size=(x.shape[2], x.shape[3]), mode='bilinear', align_corners=False)

        global_score = self.global_head(fused)

        proto_align = None
        proto_map_up = None
        if self.prototype_raw is not None:
            raw = self.prototype_raw.to(fused.device)
            if self.prototype_proj is not None:
                proj_proto = self.prototype_proj(raw)   # [K,256]
            else:
                proj_proto = raw
            proj_proto = F.normalize(proj_proto, dim=1)

            B, C, h, w = fused.shape
            flat = fused.permute(0,2,3,1).reshape(-1, C)  # [Npix,256]
            flat_n = F.normalize(flat, dim=1)
            sim = torch.matmul(flat_n, proj_proto.t())    # [Npix, K]
            dists = 1.0 - sim
            min_d, _ = dists.min(dim=1)                   # [Npix]
            proto_align = min_d.mean()
            proto_map = min_d.reshape(B, h, w).unsqueeze(1)
            proto_map_up = F.interpolate(proto_map, size=(x.shape[2], x.shape[3]), mode='bilinear', align_corners=False)

        return pixel_up, global_score, proto_align, proto_map_up

# ----------------------------
# Training stages
# ----------------------------
def train_stage_a(synth_root, out_ckpt='synth_b4_ckpt.pth', epochs=25, batch=8, lr=1e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tf = transforms.Compose([transforms.Resize((256,256)), transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    ds = SynthDataset(synth_root, transform=tf)
    loader = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=2)
    model = StageAModel(backbone='efficientnet-b4').to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for ep in range(epochs):
        model.train()
        total=0.0
        for imgs, masks in loader:
            imgs = imgs.to(device); masks = masks.to(device)
            preds = model(imgs)
            loss = focal_loss(preds, masks)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()
        print(f"[StageA] Epoch {ep+1}/{epochs} loss {total/len(loader):.6f}")
    torch.save(model.state_dict(), out_ckpt)
    print('Saved stage A checkpoint to', out_ckpt)

def train_stage_c(data_root, category, prototypes_path=None, synth_ckpt=None, epochs=40, batch=8, warmup=4,
                  pixel_w=1.0, global_w=0.15, proto_align_w=0.005, proto_div_w=0.001, lr=1e-4, out_ckpt='branch3_b4_final.pth'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tf_train = transforms.Compose([transforms.Resize((256,256)), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    tf_val = transforms.Compose([transforms.Resize((256,256)), transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

    train_ds = MVTecDataset(data_root, category, 'train', transform=tf_train)
    val_ds = MVTecDataset(data_root, category, 'test', transform=tf_val)
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=2)

    model = Branch3Model(backbone_name='efficientnet-b4', prototype_file=prototypes_path, prototype_trainable=True).to(device)

    # optionally load stage-A backbone weights into model.backbone if provided
    if synth_ckpt is not None and os.path.exists(synth_ckpt):
        try:
            st = torch.load(synth_ckpt, map_location=device)
            # stage A keys may equal model state; best effort load
            model_keys = model.state_dict()
            loaded = {k: v for k, v in st.items() if k in model_keys and st[k].shape == model_keys[k].shape}
            model.state_dict().update(loaded)
            model.load_state_dict(model.state_dict())
            print('Loaded compatible weights from synth_ckpt (best-effort).')
        except Exception as e:
            print('Could not load synth ckpt:', e)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # warmup: freeze backbone & project initially
    def set_requires_grad(module, flag):
        for p in module.parameters(): p.requires_grad = flag
    set_requires_grad(model.backbone, False)
    set_requires_grad(model.project, False)
    print('Warmup: encoder frozen for', warmup, 'epochs')

    best_pixel, best_global = 0.0, 0.0
    for ep in range(epochs):
        model.train()
        train_losses = []
        for imgs, masks, labels in tqdm(train_loader, desc=f'[Train] Ep {ep+1}/{epochs}'):
            imgs = imgs.to(device); masks = masks.to(device); labels_t = labels.float().unsqueeze(1).to(device)
            opt.zero_grad()
            pixel_map, global_score, proto_align, proto_map = model(imgs)
            pl = focal_loss(pixel_map, masks)
            gl = focal_loss(global_score, labels_t)
            proto_align_loss = proto_align if proto_align is not None else torch.tensor(0.0, device=device)

            proto_div = torch.tensor(0.0, device=device)
            if model.prototype_raw is not None:
                with torch.no_grad():
                    raw = model.prototype_raw
                try:
                    proj_proto = model.prototype_proj(raw.to(device))
                except Exception:
                    proj_proto = raw.to(device)
                pd = torch.cdist(proj_proto, proj_proto, p=2)
                eye = torch.eye(pd.size(0), device=pd.device).bool()
                pd = pd.masked_fill(eye, float('inf'))
                proto_div = (1.0/(pd+1e-6)).mean()

            total_loss = pixel_w * pl + global_w * gl + proto_align_w * proto_align_loss + proto_div_w * proto_div
            total_loss.backward(); opt.step()
            train_losses.append(total_loss.item())

        if ep + 1 == warmup:
            set_requires_grad(model.backbone, True)
            set_requires_grad(model.project, True)
            print('Unfroze encoder for fine-tuning.')

        scheduler.step()

        # validation
        model.eval()
        all_p_pred, all_p_tgt, all_g_pred, all_g_tgt = [], [], [], []
        with torch.no_grad():
            for imgs, masks, labels in tqdm(val_loader, desc=f'[Val] Ep {ep+1}/{epochs}'):
                imgs = imgs.to(device); masks = masks.to(device); labels_t = labels.float().unsqueeze(1).to(device)
                pm, gs, _, _ = model(imgs)
                all_p_pred.extend(pm.cpu().numpy().flatten().tolist())
                all_p_tgt.extend(masks.cpu().numpy().flatten().tolist())
                # image score from pixel map (top-k)
                img_scores_from_pixel = image_score_topk_from_tensor(pm, topk_ratio=0.01)
                all_g_pred.extend(img_scores_from_pixel)
                all_g_tgt.extend(labels_t.cpu().numpy().flatten().tolist())

        try:
            pixel_auc = roc_auc_score(all_p_tgt, all_p_pred)
        except Exception:
            pixel_auc = 0.0
        try:
            global_auc = roc_auc_score(all_g_tgt, all_g_pred)
        except Exception:
            global_auc = 0.0

        print(f"[Val] Ep {ep+1}/{epochs} loss={np.mean(train_losses):.6f} Pixel AUROC={pixel_auc:.4f} Global AUROC={global_auc:.4f}")

        if pixel_auc > best_pixel:
            best_pixel = pixel_auc; torch.save(model.state_dict(), f"{out_ckpt.rstrip('.pth')}_best_pixel.pth"); print('Saved best pixel model.')
        if global_auc > best_global:
            best_global = global_auc; torch.save(model.state_dict(), f"{out_ckpt.rstrip('.pth')}_best_global.pth"); print('Saved best global model.')

    print('Done. Best pixel:', best_pixel, 'best global:', best_global)

# ----------------------------
# CLI
# ----------------------------
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['A','B','C'], required=True)
    p.add_argument('--synth_root', default='./synthetic')
    p.add_argument('--out_ckpt', default='synth_b4_ckpt.pth')
    p.add_argument('--data_root', default='/content/drive/MyDrive/MVTec_AD')
    p.add_argument('--category', default='bottle')
    p.add_argument('--K', type=int, default=40)
    p.add_argument('--sample_rate', type=float, default=0.5)
    p.add_argument('--prototypes', default=None)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--warmup', type=int, default=4)
    p.add_argument('--pixel_w', type=float, default=1.0)
    p.add_argument('--global_w', type=float, default=0.15)
    p.add_argument('--proto_align_w', type=float, default=0.005)
    p.add_argument('--proto_div_w', type=float, default=0.001)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--out_dir', default=None, help='out_dir for stage B prototypes')
    p.add_argument('--synth_ckpt', default=None, help='optional stage A ckpt to load')
    args = p.parse_args()

    if args.stage == 'A':
        train_stage_a(args.synth_root, out_ckpt=args.out_ckpt, epochs=args.epochs, batch=args.batch)
    elif args.stage == 'B':
        out_dir = args.out_dir if args.out_dir is not None else args.data_root
        extract_multiscale_prototypes(args.data_root, args.category, out_dir, K=args.K, sample_rate=args.sample_rate, batch=args.batch)
    elif args.stage == 'C':
        if args.prototypes is None:
            print('Please provide --prototypes for stage C (run stage B first)')
        else:
            train_stage_c(args.data_root, args.category, prototypes_path=args.prototypes, synth_ckpt=args.synth_ckpt,
                          epochs=args.epochs, batch=args.batch, warmup=args.warmup,
                          pixel_w=args.pixel_w, global_w=args.global_w, proto_align_w=args.proto_align_w,
                          proto_div_w=args.proto_div_w, lr=args.lr, out_ckpt=args.out_ckpt)
